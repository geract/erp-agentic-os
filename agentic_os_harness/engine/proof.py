"""Does a test fail without this change? The harness asks it of every executable file a run wrote, by putting the file
back as it was and running the tests that could notice. Run ef572e63 closed green with a serializer line no test read:
its one new test injected the value through a fixture, and the plan called that coverage."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass

from agentic_os_harness import layout
from agentic_os_harness.tools import files, git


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


def executable_change(path: str, before: str | None, after: str | None) -> bool:
    """Whether the change can make a test fail at all: a test, a file no runner loads, or what only a compiler reads
    (a type: the file's toolchain says, where it can tell) cannot."""
    if not path.endswith(layout.suffixes()) or layout.is_test(path) or after is None or before == after:
        return False
    executable = layout.hook(path, "executable")
    return True if before is None or executable is None else executable(path, before, after)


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
    """One check per executable file written, the components side by side, each against its own suite. Only the tests
    this run wrote or saw red can tell: every other test was green before the change, so putting the code back cannot
    turn it red."""
    def current(path: str) -> str | None:
        target = files.resolve(path)
        return target.read_text(errors="replace") if target is not None and target.is_file() else None

    def of(suite, paths) -> list[str]:
        return [p for p in paths if (found := layout.component_of(p)) is not None and found.name == suite.component]

    candidates = [path for path in written if executable_change(path, before.get(path), current(path))]
    tests = sorted({path for path in [*written, *known_tests] if layout.is_test(path) and files.resolve(path).is_file()})
    suites = layout.checks(role="test")
    with ThreadPoolExecutor(max(1, len(suites))) as pool:
        sides = [pool.submit(copy_context().run, _side, of(suite, candidates), before, of(suite, tests), suite.run)
                 for suite in suites]
    return [check for side in sides for check in side.result()]
