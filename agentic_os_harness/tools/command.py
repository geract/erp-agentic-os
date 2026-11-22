"""A toolchain the profile describes by itself: each check of a component is a command, read by its exit code, by the
regexes that count a suite's runs or by the one that finds a linter's findings. What lets a project in another language
in with no adapter written for it:

    [[component.check]]
    name = "run_pytest"                          # the tool the model calls and the gates read
    role = "test"                                # test | lint | typecheck | rules
    cmd = ["python", "-m", "pytest", "-q", "{paths}"]   # {paths}: the files named, from the component's directory
    passed = '(\\d+) passed'                       # with none of these three, the exit code is the suite's verdict
    failed = '(\\d+) failed'
    errors = '(\\d+) errors?'
    failing = '^FAILED (\\S+?)::'                  # the test files a red run names

    [[component.check]]
    name = "run_ruff"
    role = "lint"
    cmd = ["ruff", "check", "--output-format=concise", "{paths}"]
    finding = '^(?P<path>[^:\\s]+):(?P<pos>\\d+:\\d+): (?P<rule>\\S+) (?P<message>.*)$'

With `finding`, a linter is judged like rubocop and eslint are: by what is new in the files the run wrote. Without it
the gate has only red or green, and a project that already carries findings can never close it."""
import re

from agentic_os_harness import layout
from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult, run_command

PATHS = {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}}}
# The steps each kind of check is offered in, as the Rails and Node ones are: a suite from reproduce on, a linter once
# there is something written, the project's rules to the gates alone.
STEPS = {"test": {"reproduce", "fix", "gates"}, "lint": {"fix", "gates"}, "typecheck": {"fix", "gates"}, "rules": {"gates"}}


def _count(pattern: str | None, text: str) -> int:
    found = re.search(pattern, text, re.M) if pattern else None
    return int(found.group(1)) if found else 0


def _runner(component: layout.Component, said: dict):
    counted = any(said.get(key) for key in ("passed", "failed", "errors"))

    def run(paths: list[str] | None = None) -> ToolResult:
        # The paths come from the model and the command runs what it is given: the same guard every path tool uses.
        outside = [p for p in paths or [] if files.resolve(p) is None or not component.holds(p)]
        if outside:
            return ToolResult(False, error=f"not under {component.path or '.'}/ in the repository: {', '.join(outside)}")
        inside = [component.inside(p) for p in paths or []]
        cmd = [part for word in said["cmd"] for part in (inside if word == "{paths}" else [word])]
        result = run_command(cmd, cwd=str(files.root() / component.path), timeout=int(said.get("timeout", 300)))
        if said["role"] != "test" or result.timed_out:
            return result
        if counted:
            passed, failed, errors = (_count(said.get(key), result.content) for key in ("passed", "failed", "errors"))
            if not result.ok and not passed + failed + errors:
                return result  # it exited red and counted nothing: the runner never started, which is not a red suite
        else:
            passed, failed, errors = (1, 0, 0) if result.ok else (0, 1, 0)
        # The line the gates read of every suite (tracking.TEST_SUMMARY), whatever its runner prints.
        result.content += f"\nSUMMARY runs={passed + failed + errors} failures={failed} errors={errors}"
        result.ok = failed == 0 and errors == 0
        result.error = "" if result.ok else "the suite is red"
        return result
    return run


def _parser(component: layout.Component, said: dict):
    if not said.get("finding"):
        return None
    finding = re.compile(said["finding"], re.M)

    def parse(content: str) -> dict:
        """The findings per file, the path as the model names it: the command prints it from the component's directory."""
        found: dict = {}
        for m in finding.finditer(content):
            groups = m.groupdict()
            found.setdefault(component.under(groups["path"]), {})[(groups.get("rule") or "", groups.get("message") or "")] = \
                groups.get("pos") or ""
        return found
    return parse


def checks(component: layout.Component) -> list:
    found = []
    for said in component.options.get("check") or []:
        role = said["role"]
        found.append(layout.Check(
            said["name"], role, component.name, _runner(component, said),
            label=said.get("label") or said["name"].removeprefix("run_"), unit=said.get("unit") or "finding",
            suffixes=() if role == "test" else tuple(said.get("suffixes") or component.suffixes),
            parse=_parser(component, said), failed=re.compile(said["failing"], re.M) if said.get("failing") else None,
            baseline=(said.get("baseline_env") or "", str(said.get("baseline", "0"))), always=bool(said.get("always"))))
    return found


def specs(component: layout.Component) -> dict:
    """One tool per check, worded by its role; the check's own `description` in the profile says more."""
    where = f"{component.path}/" if component.path else "the repository"
    said = {raw["name"]: raw for raw in component.options.get("check") or []}
    worded = {
        "test": "Run {label} over {where} and report the summary. Without paths the whole suite runs; with paths only "
                "those files run. In fix, paths are required: the test file of the plan item you just wrote; the gates "
                "step runs the whole suite.",
        "lint": "Run {label} on the given files of {where}. The bar is no new {unit} in the files you wrote: one they "
                "carried before the run is not yours to fix. In fix, paths are required: the files you wrote.",
        "typecheck": "Run {label} on the given files of {where}. The bar is no new {unit} in the files you wrote: one they "
                     "carried before the run is not yours to fix. In fix, paths are required: the files you wrote.",
        "rules": "Check the project's own rules over {where} with {label}.",
    }
    return {check.name: {"fn": check.run,
                         "description": said[check.name].get("description")
                         or worded[check.role].format(label=check.label, where=where, unit=check.unit),
                         "parameters": PATHS,
                         "steps": set(said[check.name].get("steps") or STEPS[check.role])}
            for check in checks(component)}
