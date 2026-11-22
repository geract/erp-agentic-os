"""The Rails toolchain of a component: its Minitest suite, rubocop, a console in the test environment, the project's own
rules, and what the engine asks of Ruby code (does it parse, what does a test exercise, what does a change lean on)."""
import json
import os
import re
import signal
import subprocess
from pathlib import Path

from agentic_os_harness import layout
from agentic_os_harness.reflect.selfcheck import COULD_NOT_RUN, check_paths
from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult, run_command, ruby_bin, ruby_env

SUMMARY = re.compile(r"(\d+) runs, (\d+) assertions, (\d+) failures, (\d+) errors")
# The test files a red suite names: minitest's `[test/x_test.rb:13]` and `bin/rails test test/x_test.rb:10`.
FAILED = re.compile(r"(test/[\w/.-]+_test\.rb):\d+")
RUBOCOP_LINE = re.compile(r"^(\S+?):(\d+:\d+): \w: (?:\[Correctable\] )?(\S+): (.*)$")  # app/x.rb:51:21: C: [Correctable] Cop: y
RUBOCOP_TOTAL = re.compile(r"^\d+ files? inspected, .*$", re.M)
PARSE_CHECK = (
    'r = Prism.parse($stdin.read); '
    'if r.success? then exit 0 '
    'else r.errors.each { |e| puts "#{e.location.start_line}: #{e.message}" }; exit 1 end'
)
CONSTANT = re.compile(r"\b[A-Z]\w+")
RUBY_CONSTANT = re.compile(r"\b[A-Z]\w+(?:::[A-Z]\w+)*")
TEST_CLASS = re.compile(r"^class (\w+)Test\b", re.M)
DEF = re.compile(r"^(\s*)def (?:self\.)?(\w+[?!=]?)")


COMMENT = "#"  # how its code comments: the corpus reads the why off those blocks


def app() -> layout.Component:
    return layout.served("ruby")


def app_root() -> Path:
    return files.root() / app().path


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
    outside = [path for path in (paths or []) if files.resolve(path) is None or not app().holds(path)]
    if outside:
        return ToolResult(False, error=f"not under {app().path}/ in the repository: {', '.join(outside)}")
    reaped = reap_orphan_workers()
    # bin/rails takes paths relative to the Rails root; the model names them from the project's root (api/test/...).
    result = run_command([ruby_bin(), "bin/rails", "test", *(app().inside(p) for p in paths or [])],
                         cwd=str(app_root()), timeout=300, env=ruby_env())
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
    return run_command([ruby_bin(), "bin/rails", "runner", "-e", "test", RUNNER], cwd=str(app_root()),
                       timeout=RUNNER_TIMEOUT, env={**ruby_env(), "AGENT_RUNNER_CODE": code})


def run_rubocop(paths: list[str] | None = None, autocorrect: bool = False) -> ToolResult:
    return run_command([ruby_bin(), "bin/rubocop", *(["-a"] if autocorrect else []), *(app().inside(p) for p in paths or [])],
                       cwd=str(app_root()), timeout=120, env=ruby_env())


def rubocop_offences(content: str) -> dict:
    """Offences per file, the path as the model names it (api/app/x.rb): rubocop prints it relative to the Rails root."""
    found: dict = {}
    for m in filter(None, map(RUBOCOP_LINE.match, content.splitlines())):
        found.setdefault(app().under(m.group(1)), {})[(m.group(3), m.group(4))] = m.group(2)
    return found


def self_check(paths: list[str] | None = None) -> ToolResult:
    repo = app_root()
    findings = check_paths(paths or [f"{repo}/{d}" for d in app().source], script=layout.HARNESS / app().options["rules"])
    if not findings:
        return ToolResult(True, "OK")
    broke = any(finding.startswith(COULD_NOT_RUN) for finding in findings)
    return ToolResult(False, "\n".join(findings),
                      error="self_check could not run" if broke else "repository rule violations")


def _rubocop_line(result) -> str | None:
    total = RUBOCOP_TOTAL.search(result.content)
    return total.group(0).strip() if total else None


# What a class is by the base it inherits from; a profile's `bases` table adds its project's own (the ERP's
# Api::V1::BaseController, ApplicationCommand).
BASES = {"ApplicationRecord": "model", "ApplicationJob": "job", "ApplicationController": "controller",
         "ApplicationMailer": "mailer", "ApplicationPolicy": "policy"}


def dump(script: str, target: str, root: str) -> list[dict]:
    """Records of one Ruby extractor over target, with files prefixed the way the model names them (api/...)."""
    proc = subprocess.run([ruby_bin(), str(layout.HARNESS / "extract" / script), target], cwd=root,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{script} failed: {proc.stderr.strip()}")
    records = [json.loads(line) for line in proc.stdout.splitlines() if line]
    for r in records:
        if "file" in r:
            r["file"] = app().under(r["file"])
    return records


def extract(component: layout.Component, root: str, target: str) -> list[dict]:
    """The code graph's records of a file or a directory of the Rails app: classes, methods, DSL calls, calls."""
    return dump("prism_dump.rb", target, str(Path(root) / component.path))


def extract_extras(component: layout.Component, root: str) -> dict:
    """What a Rails app adds to the graph beside its code: the schema's tables and columns, the seeded permissions."""
    rails, said = str(Path(root) / component.path), component.options
    return {"tables": dump("schema_dump.rb", said["schema"], rails) if said.get("schema") else [],
            "permissions": dump("seeds_dump.rb", said["permissions"], rails) if said.get("permissions") else []}


def kind_of(record: dict) -> str:
    base = record.get("superclass") or ""
    bases = {**BASES, **(app().options.get("bases") or {})}
    if base in bases:
        return bases[base]
    if "/services/" in record["file"]:
        return "service"
    return "class"


def checks(component: layout.Component) -> list:
    found = [
        layout.Check("run_tests", "test", component.name, lambda paths=None: run_tests(paths), label="rails",
                     failed=FAILED, always=True, baseline=("AGENT_BASELINE_RUNS", "627"),
                     # The suite gate's words since 2026-09: evals/labels.py reads them off the recorded episodes.
                     says={"stale": "run the test suite after the last write", "last": "the last test run", "runs": "runs",
                           "whole": "; call run_tests without paths, verify needs the whole suite"}),
        layout.Check("run_rubocop", "lint", component.name, lambda paths=None: run_rubocop(paths), label="rubocop",
                     unit="offence", suffixes=(".rb",), parse=rubocop_offences, line=_rubocop_line),
    ]
    if component.options.get("rules"):
        # A green self_check prints "OK", which is the verdict already.
        found.append(layout.Check("self_check", "rules", component.name, lambda paths=None: self_check(paths),
                                  label="self_check", suffixes=(".rb",), line=lambda result: "ok" if result.ok else None))
    return found


PATHS = {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}}}


def specs(component: layout.Component) -> dict:
    """The tools this toolchain adds to the registry, worded for any Rails app: a profile's [tools.<name>] table says
    what only its project knows (where the tests live, which rules the script checks)."""
    from agentic_os_harness.graph import local as graph_tools
    where = f"{component.path}/"
    found = {
        "run_tests": {
            "fn": run_tests,
            "description": f"Run the Minitest suite of the Rails app in {where} and report the summary. Without paths the "
                           "whole suite runs; with paths only those files run. Pass paths that list_files or search_repo "
                           "showed, never guessed ones. In fix, paths are required: the test file of the plan item you "
                           "just wrote; the gates step runs the whole suite.",
            "parameters": PATHS,
            # In fix too, with paths: trace 3d14e304 iterated one red test through finish → verify → whole suite →
            # replan, twice per run, and stopped "verify red" three runs in a row.
            "steps": {"reproduce", "fix", "gates"},
        },
        "run_runner": {
            "fn": run_runner,
            "description": f"Run a few lines of Ruby inside the Rails app in {where} (test environment, rolled back "
                           "afterwards) and read what they print: what a method returns, the SQL of a scope. The test "
                           "database has no records: build them unsaved, or create them, they are rolled back. For a cause "
                           "the files suggest and only running shows: a cause you could run and did not is written in the "
                           "plan as unconfirmed.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            # Before the build only: what fix needs to run is a test, which stays in the tree.
            "steps": {"locate", "diagnose"},
        },
        "run_rubocop": {
            "fn": run_rubocop,
            "description": f"Run rubocop on {where}, optionally on specific files. The bar is no new offence in the files "
                           "you wrote: an offence they carried before the run is not yours to fix.",
            "parameters": PATHS,
            "steps": {"gates"},
        },
        "graph_schema": {
            "fn": graph_tools.graph_schema,
            "description": "Columns, types and foreign keys of a database table, the model backed by it, and the methods "
                           "that read, write or validate its columns.",
            "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]},
            "steps": {"locate", "diagnose", "impact"},
        },
        "remove_method": {
            "fn": files.remove_method,
            "description": "Remove one method (Owner#name or Owner.name) from a file. Refused when the graph shows callers.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "name": {"type": "string"}},
                           "required": ["path", "name"]},
            "steps": {"delete"},
        },
    }
    if component.options.get("permissions"):
        found["graph_permissions"] = {
            "fn": graph_tools.graph_permissions,
            "description": f"The permissions seeded in {component.under(component.options['permissions'])} as "
                           "subject_class:action:scope with their names. Pass subject to see one subject's permissions.",
            "parameters": {"type": "object", "properties": {"subject": {"type": "string"}}},
            "steps": {"locate", "diagnose", "impact"},
        }
    if component.options.get("rules"):
        found["self_check"] = {
            "fn": self_check,
            "description": f"Check the project's own rules over the code of {where} (the script the profile names).",
            "parameters": PATHS,
            "steps": {"gates"},
        }
    return found


def parses(path: str, content: str) -> ToolResult | None:
    """Why this Ruby must not be written, or None."""
    check = subprocess.run([ruby_bin(), "-rprism", "-e", PARSE_CHECK], input=content, capture_output=True, text=True)
    if check.returncode != 0:
        return ToolResult(False, error="edit rejected: the Ruby does not parse", content=check.stdout.strip())
    return None


def after_write(path: str, target: Path, size: int) -> ToolResult | None:
    """The project's rules over the file just written, when the profile names a script for them."""
    findings = check_paths([str(target)], script=layout.HARNESS / app().options["rules"]) if app().options.get("rules") else []
    if findings:
        return ToolResult(False, error="file written, but it violates repository rules - fix it",
                          content="\n".join(findings), size=size)
    return None


def tidy(paths: list[str]):
    """Style in a file the run created is the project's to settle, not a round's: run a10 spent two replans on the quotes
    of its new test. Only safe corrections (-a), only files nobody else wrote."""
    run_rubocop(paths, autocorrect=True)


def subject_of_test(test: str, text: str, graph) -> str | None:
    """The file a red test exercises: the class its name carries, else the first constant it names that the code graph
    defines."""
    if graph is None:
        return None
    for constant in TEST_CLASS.findall(text) + RUBY_CONSTANT.findall(text):
        data = graph.nodes.get(constant)
        if data and data.get("file") and not constant.endswith("Test"):
            return data["file"]
    return None


def called_methods(text: str, callers: str) -> str:
    """Of a Ruby file too long to send whole, the methods the written files call and the ones those call in turn. Run
    ad907ae9's serializer called warehouse_location.full_path; the model (6,102 characters) was dropped at
    WHOLE_FILE_LIMIT, so no reviewer saw that full_path walks parent once per row."""
    lines = text.splitlines()
    blocks: dict[str, str] = {}
    for i, line in enumerate(lines):
        found = DEF.match(line)
        if not found:
            continue
        indent, end = found.group(1), i
        for j in range(i + 1, len(lines)):
            if lines[j].rstrip() == indent + "end":
                end = j
                break
            if lines[j].startswith(indent + "def "):
                break  # an endless def: the next method starts before any `end` of this one
        blocks[found.group(2)] = "\n".join(lines[i:end + 1])
    wanted: list[str] = []
    while True:
        more = [name for name in blocks
                if name not in wanted and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", callers)]
        if not more:
            return "\n\n".join(blocks[name] for name in blocks if name in wanted)
        wanted += more
        callers = "\n".join(blocks[name] for name in more)


def neighbours(path: str, text: str, read: list[str], found: list[str]):
    """Among the files the run read, those a written Ruby file leans on: the policy behind a controller's
    policy_scope/authorize, the serializer or model it names."""
    constants = set(CONSTANT.findall(text))
    for other in read:
        if not other.endswith(".rb") or other in found:
            continue
        stem = other.rsplit("/", 1)[-1][:-3]
        constant = "".join(part.capitalize() for part in stem.split("_"))
        subject = constant.removesuffix("Policy").removesuffix("Serializer")
        if constant in constants or (stem.endswith("_policy") and
                                     (f"policy_scope({subject}" in text or f"authorize {subject}" in text)):
            found.append(other)


def test_map(component: layout.Component, root: Path, shortest) -> str:
    """Where this component's tests live and one to follow, read off the tree."""
    tests = root / component.path / "test"
    if not tests.is_dir():
        return ""
    listed = sorted(p.name for p in tests.iterdir() if p.is_dir())
    example = shortest(list(tests.glob("models/*_test.rb"))) or shortest(list(tests.rglob("*_test.rb")))
    return (f"{component.path}/: Minitest under {component.path}/test ({', '.join(listed)})"
            + (f", as {example.relative_to(root)}" if example else ""))
