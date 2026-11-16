"""Does a test fail without this change? The harness asks it of every executable file a run wrote, by putting the file
back as it was and running the tests that could notice. Run ef572e63 closed green with a serializer line no test read:
its one new test injected the value through a fixture, and the plan called that coverage."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path

from agentic_os_harness import layout
from agentic_os_harness.tools import files, git, node, ruby
from agentic_os_harness.tools.format import node_bin

EXECUTABLE = (".rb", ".ts", ".tsx")
TS_EMIT = Path(__file__).resolve().parents[2] / "extract" / "ts_emit.cjs"


@dataclass
class Check:
    path: str
    red: bool
    said: str


def text_at(path: str, ref: str = "HEAD") -> str | None:
    """The file as `ref` holds it, or None when it does not exist there."""
    found = git.repo_for(path)
    if not found:
        return None
    shown = subprocess.run(["git", "-C", str(found[1]), "show", f"{ref}:{found[2]}"], capture_output=True, text=True)
    return shown.stdout if shown.returncode == 0 else None


def _emitted(path: str, text: str) -> str:
    """What TypeScript leaves of the file once its types are erased; the text itself when the compiler is not there."""
    typescript = files.frontend_root() / "node_modules" / "typescript"
    if not typescript.is_dir():
        return text
    done = subprocess.run([node_bin(), str(TS_EMIT), str(typescript), path], input=text, capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else text


def executable_change(path: str, before: str | None, after: str | None) -> bool:
    """Whether the change can make a test fail at all: a test, a type or a file no runner loads cannot."""
    if not path.endswith(EXECUTABLE) or layout.is_test(path) or after is None or before == after:
        return False
    if before is None or path.endswith(".rb"):
        return True
    return _emitted(path, before) != _emitted(path, after)


def _reverted(path: str, before: str | None, tests: list[str], run) -> Check:
    target = files.resolve(path)
    kept = target.read_bytes()
    try:
        if before is None:
            target.unlink()
        else:
            target.write_text(before)
        result = run(tests)
    finally:
        # Whatever ends the run here, the tree goes back: the file is never left as the revert wrote it.
        target.write_bytes(kept)
    # Red only when the suite ran and said so: a runner that did not start proves nothing.
    red = "SUMMARY" in result.content and result.error == "the suite is red"
    return Check(path, red, f"{', '.join(tests)} {'red' if red else 'green' if result.ok else result.error}")


def _side(paths: list[str], before: dict, tests: list[str], run) -> list[Check]:
    if not tests:
        return [Check(path, False, "no test written or red in this run can notice it") for path in paths]
    return [_reverted(path, before.get(path), tests, run) for path in paths]


def prove(written: list[str], before: dict[str, str | None], known_tests: tuple[str, ...] = ()) -> list[Check]:
    """One check per executable file written, the two code bases side by side. Only the tests this run wrote or saw red
    can tell: every other test was green before the change, so putting the code back cannot turn it red."""
    def current(path: str) -> str | None:
        target = files.resolve(path)
        return target.read_text(errors="replace") if target is not None and target.is_file() else None

    candidates = [path for path in written if executable_change(path, before.get(path), current(path))]
    tests = sorted({path for path in [*written, *known_tests] if layout.is_test(path) and files.resolve(path).is_file()})
    with ThreadPoolExecutor(2) as pool:
        sides = [pool.submit(copy_context().run, _side, [p for p in candidates if inside(p)], before,
                             [t for t in tests if inside(t)], run)
                 for inside, run in ((layout.in_api, ruby.run_tests), (layout.in_frontend, node.run_vitest))]
    return [check for side in sides for check in side.result()]
