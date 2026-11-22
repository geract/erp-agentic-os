import os
import re
import signal
import subprocess

from agentic_os_harness import layout
from agentic_os_harness.reflect.selfcheck import COULD_NOT_RUN, check_paths
from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult, run_command, ruby_bin, ruby_env

SUMMARY = re.compile(r"(\d+) runs, (\d+) assertions, (\d+) failures, (\d+) errors")


def reap_orphan_workers() -> list[str]:
    # A worker whose `rails test` parent died is reparented to init and never exits. One left at 12:51
    # on 2026-09-28 by a watchdog that killed only the parent held clifford_test_4 in a transaction,
    # and every later suite's worker 4 waited on its lock until run_tests timed out (6cb3c8f6, f78797e4).
    rows = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    reaped = []
    for row in rows.splitlines():
        fields = row.split(None, 2)
        if len(fields) == 3 and fields[1] == "1" and fields[2].startswith("Rails test worker"):
            try:
                os.kill(int(fields[0]), signal.SIGKILL)
            except ProcessLookupError:
                continue
            reaped.append(f"{fields[0]} ({fields[2].strip()})")
    return reaped


def run_tests(paths: list[str] | None = None) -> ToolResult:
    # The suite took 84 s on 2026-09-17 and hit a 120 s limit twice that day; 300 s matches the LLM turn timeout.
    # bin/rails runs `env ruby`: from a shell without rbenv that is the system 2.6 and the Gemfile
    # does not even parse (runs 3d0cebc9 and 7d2fbf97). ruby_bin picks the same interpreter files.py uses.
    # Named files run in 4.5 s against the whole suite's 26 s, and reproduce rarely needs the rest:
    # over ten runs its suite came back red once, on a flake unrelated to the task (1602aafd).
    # `rails test` loads what it is given, so a path outside the repository runs its Ruby: these
    # come from the model and go through the same guard every other path tool uses.
    outside = [path for path in (paths or []) if files.resolve(path) is None or not layout.in_api(path)]
    if outside:
        return ToolResult(False, error=f"not under {layout.API_DIR}/ in the repository: {', '.join(outside)}")
    reaped = reap_orphan_workers()
    # bin/rails takes paths relative to the Rails root; the model names them from erp/ (api/test/...).
    result = run_command([ruby_bin(), "bin/rails", "test", *(layout.api_relative(p) for p in paths or [])],
                         cwd=str(files.api_root()), timeout=300, env=ruby_env())
    if reaped:
        result.content = f"Killed orphaned test workers before this run: {'; '.join(reaped)}\n{result.content}"
    # A suite that printed its summary and then never exited still hangs, which verify must not call green.
    if result.timed_out:
        return result
    match = SUMMARY.search(result.content)
    if match is None:
        result.ok = False
        result.error = result.error or "could not find the test summary line"
        return result
    runs, _, failures, errors = (int(group) for group in match.groups())
    result.content += f"\nSUMMARY runs={runs} failures={failures} errors={errors}"
    result.ok = failures == 0 and errors == 0
    if not result.ok:
        result.error = "the suite is red"
    return result


RUNNER_TIMEOUT = 60
# The snippet arrives in the environment, so its quotes never meet a shell. Always rolled back: the test database is the
# suites', and a probe leaves it as it found it. An exception is printed, not raised: its message is the answer.
RUNNER = ("ActiveRecord::Base.transaction do\n"
          "  begin\n"
          "    eval(ENV.fetch('AGENT_RUNNER_CODE'), TOPLEVEL_BINDING)\n"
          "  rescue Exception => e\n"
          "    puts \"#{e.class}: #{e.message}\"\n"
          "  end\n"
          "  raise ActiveRecord::Rollback\n"
          "end\n")


def run_runner(code: str) -> ToolResult:
    """A few lines of Ruby inside the API's test environment: what a line returns, read off the code that runs. Run
    4dd8ee02 planned on "lo más probable es que unit_cost salga como un objeto Money" because nothing could run it."""
    if not code.strip():
        return ToolResult(False, error="name the Ruby to run")
    return run_command([ruby_bin(), "bin/rails", "runner", "-e", "test", RUNNER], cwd=str(files.api_root()),
                       timeout=RUNNER_TIMEOUT, env={**ruby_env(), "AGENT_RUNNER_CODE": code})


def run_rubocop(paths: list[str] | None = None, autocorrect: bool = False) -> ToolResult:
    return run_command([ruby_bin(), "bin/rubocop", *(["-a"] if autocorrect else []), *(layout.api_relative(p) for p in paths or [])],
                       cwd=str(files.api_root()), timeout=120, env=ruby_env())


def self_check(paths: list[str] | None = None) -> ToolResult:
    repo = files.api_root()
    findings = check_paths(paths or [f"{repo}/app", f"{repo}/lib"])
    if not findings:
        return ToolResult(True, "OK")
    broke = any(finding.startswith(COULD_NOT_RUN) for finding in findings)
    return ToolResult(False, "\n".join(findings),
                      error="self_check could not run" if broke else "repository rule violations")
