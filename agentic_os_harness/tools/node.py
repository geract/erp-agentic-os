"""The frontend's gates: vitest, tsc and eslint, run from frontend/ on paths the model names from erp/."""
import re
import subprocess
import time

from agentic_os_harness import layout
from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult, run_command

# vitest's closing lines: " Tests  2 failed | 5 passed (7)", " Tests  7 passed (7)"; a file that does not
# even load prints " Test Files  1 failed (1)" and " Tests  no tests".
TESTS = re.compile(r"^\s*Tests\s+(?:(\d+) failed)?(?: \| )?(?:(\d+) passed)?.*\((\d+)\)", re.M)
FILES_FAILED = re.compile(r"^\s*Test Files\s+(\d+) failed", re.M)
TSC_ERROR = re.compile(r"^(\S+?)\(\d+,\d+\): error TS", re.M)
# CI and NO_COLOR: vitest and eslint then print plain text the regexes can read.
ENV = ["env", "CI=1", "NO_COLOR=1", "FORCE_COLOR=0"]


def _inside(paths: list[str] | None) -> tuple[list[str], list[str]]:
    outside = [p for p in paths or [] if not layout.in_frontend(p) or files.resolve(p) is None]
    return [layout.frontend_relative(p) for p in paths or []], outside


def run_vitest(paths: list[str] | None = None) -> ToolResult:
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {layout.FRONTEND_DIR}/ in the repository: {', '.join(outside)}")
    result = run_command([*ENV, "npx", "vitest", "run", *inside], cwd=str(files.frontend_root()), timeout=300)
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


def run_tsc(paths: list[str] | None = None) -> ToolResult:
    """Type-check the whole frontend; ok when none of the errors sit in the given files. The project
    already fails tsc (frontend/CLAUDE.md), so an empty output is not the bar: no new errors is."""
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {layout.FRONTEND_DIR}/ in the repository: {', '.join(outside)}")
    started = time.monotonic()
    try:
        proc = subprocess.run([*ENV, "npx", "tsc", "--noEmit", "-p", "tsconfig.json"], cwd=str(files.frontend_root()),
                              capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return ToolResult(False, error="tsc timed out after 300s", duration=time.monotonic() - started, timed_out=True)
    lines = proc.stdout.splitlines()
    errors = [line for line in lines if TSC_ERROR.match(line)]
    named = [line for line in errors if any(line.startswith(p + "(") for p in inside)]
    body = (f"{len(errors)} type errors in the project, {len(named)} in the given files" if inside
            else f"{len(errors)} type errors in the project") + "\n" + "\n".join(named if inside else errors[:60])
    ok = not named if inside else not errors
    return ToolResult(ok, body.strip(), error="" if ok else "type errors in the given files",
                      duration=time.monotonic() - started, size=len(proc.stdout))


def run_eslint(paths: list[str] | None = None) -> ToolResult:
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {layout.FRONTEND_DIR}/ in the repository: {', '.join(outside)}")
    if not inside:
        return ToolResult(False, error="name the files to lint")
    return run_command([*ENV, "npx", "eslint", *inside], cwd=str(files.frontend_root()), timeout=300)
