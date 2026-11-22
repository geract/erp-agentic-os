"""The frontend's gates: vitest, tsc and eslint, run from frontend/ on paths the model names from erp/."""
import os
import re
import subprocess
import time

from agentic_os_harness import layout
from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult, node_bin, run_command

# vitest's closing lines: " Tests  2 failed | 5 passed (7)", " Tests  7 passed (7)"; a file that does not
# even load prints " Test Files  1 failed (1)" and " Tests  no tests".
TESTS = re.compile(r"^\s*Tests\s+(?:(\d+) failed)?(?: \| )?(?:(\d+) passed)?.*\((\d+)\)", re.M)
FILES_FAILED = re.compile(r"^\s*Test Files\s+(\d+) failed", re.M)
TSC_ERROR = re.compile(r"^(\S+?)\(\d+,\d+\): error TS", re.M)
# Named, because the reproduce gate reads it: a suite that does not exist is not a runner that crashed.
NO_VITEST = f"vitest is not installed in {layout.FRONTEND_DIR}/; the frontend has no suite to run"


def _env() -> list[str]:
    # A shell without nvm's PATH has no npx, and npx itself runs `env node` (trace 9ecb9e07: exit 127):
    # the directory of the node the graph already runs on goes first.
    # CI and NO_COLOR: vitest and eslint then print plain text the regexes can read.
    return ["env", f"PATH={os.path.dirname(node_bin())}{os.pathsep}{os.environ.get('PATH', '')}",
            "CI=1", "NO_COLOR=1", "FORCE_COLOR=0"]


def _installed(tool: str) -> bool:
    return (files.frontend_root() / "node_modules" / ".bin" / tool).exists()


def _missing(tool: str) -> ToolResult:
    # npx fetches the latest release of what the project has not installed and runs that: run 4dd8ee02 (no node_modules)
    # got ESLint 10.15.0 for a project on ^9.17.0 ("env exited 2") and, for tsc, a red banner whose blank first line became
    # the report's Verify line. Said by name, the gates read it as a tool that never ran (gates.UNAVAILABLE).
    return ToolResult(False, error=f"{tool} is not installed in {layout.FRONTEND_DIR}/ (npm ci)")


def vitest_installed() -> bool:
    return _installed("vitest")


def tsc_installed() -> bool:
    return _installed("tsc")


def _inside(paths: list[str] | None) -> tuple[list[str], list[str]]:
    outside = [p for p in paths or [] if not layout.in_frontend(p) or files.resolve(p) is None]
    return [layout.frontend_relative(p) for p in paths or []], outside


def run_vitest(paths: list[str] | None = None) -> ToolResult:
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {layout.FRONTEND_DIR}/ in the repository: {', '.join(outside)}")
    if not vitest_installed():
        # npx would fetch the latest vitest and run it against a project pinned to another (frontend/package.json);
        # its red would say nothing about the code.
        return ToolResult(False, error=NO_VITEST)
    result = run_command([*_env(), "npx", "vitest", "run", *inside], cwd=str(files.frontend_root()), timeout=300)
    if result.timed_out:
        return result
    tests, files_failed = TESTS.search(result.content), FILES_FAILED.search(result.content)
    if tests:
        failed, passed, total = (int(g) if g else 0 for g in tests.groups())
        # The total in parentheses counts skipped tests; a file that failed to load, with no failed test
        # of its own, is an error like a Minitest one.
        total = failed + passed if failed or passed else total
        errors = int(files_failed.group(1)) if files_failed and not failed else 0
    elif files_failed:
        failed, total, errors = 0, 0, int(files_failed.group(1))
    else:
        result.ok = False
        result.error = result.error or "could not find the vitest summary line"
        return result
    result.content += f"\nSUMMARY runs={total} failures={failed} errors={errors}"
    result.ok = failed == 0 and errors == 0
    if not result.ok:
        result.error = "the suite is red"
    return result


def tsc_errors() -> list[str] | ToolResult:
    """Every `path(line,col): error TS…` line of a whole-project tsc, or the ToolResult that says why tsc did not run.
    The gates' baseline reads the whole list: run_tsc shows at most 60 and the project carries 236 (2026-11-06)."""
    if not tsc_installed():
        return _missing("tsc")
    started = time.monotonic()
    try:
        proc = subprocess.run([*_env(), "npx", "tsc", "--noEmit", "-p", "tsconfig.json"], cwd=str(files.frontend_root()),
                              capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return ToolResult(False, error="tsc timed out after 300s", duration=time.monotonic() - started, timed_out=True)
    errors = [line for line in proc.stdout.splitlines() if TSC_ERROR.match(line)]
    if proc.returncode != 0 and not errors:
        # A failed exit with no error line is tsc not running: npx off PATH exits 127 in silence, which read
        # as "0 type errors in the project" and passed the gate (trace 9ecb9e07's shell).
        return ToolResult(False, (proc.stderr or proc.stdout).strip()[:500], error="tsc could not run",
                          duration=time.monotonic() - started, size=len(proc.stdout))
    return errors


def run_tsc(paths: list[str] | None = None) -> ToolResult:
    """Type-check the whole frontend; ok when none of the errors sit in the given files. The project
    already fails tsc (frontend/CLAUDE.md), so an empty output is not the bar: no new errors is."""
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {layout.FRONTEND_DIR}/ in the repository: {', '.join(outside)}")
    started = time.monotonic()
    errors = tsc_errors()
    if isinstance(errors, ToolResult):
        return errors
    named = [line for line in errors if any(line.startswith(p + "(") for p in inside)]
    body = (f"{len(errors)} type errors in the project, {len(named)} in the given files" if inside
            else f"{len(errors)} type errors in the project") + "\n" + "\n".join(named if inside else errors[:60])
    ok = not named if inside else not errors
    return ToolResult(ok, body.strip(), error="" if ok else "type errors in the given files",
                      duration=time.monotonic() - started, size=sum(len(line) for line in errors))


def run_eslint(paths: list[str] | None = None) -> ToolResult:
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {layout.FRONTEND_DIR}/ in the repository: {', '.join(outside)}")
    if not inside:
        return ToolResult(False, error="name the files to lint")
    if not _installed("eslint"):
        return _missing("eslint")
    return run_command([*_env(), "npx", "eslint", *inside], cwd=str(files.frontend_root()), timeout=300)
