"""The ERP's interface as it stood before the harness learned profiles (2026-11-22): the tools each step offers, the
prompts and the step templates. Moving the ERP's wording into profiles/erp.toml leaves every hash here as it was."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from agentic_os_harness import cli
from agentic_os_harness.engine import planner
from agentic_os_harness.tools import registry


def digest(value) -> str:
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def test_the_erp_is_offered_the_tools_it_was():
    steps = sorted({step for spec in registry.SPECS.values() for step in spec["steps"]})
    offered = {f"{step}|kept={kept}|one={one}|later={later}|bounded={bounded}":
               registry.tools_for_step(step, kept=kept, one_area=one, gates_later=later, bounded=bounded)
               for step in steps for kept in (0, 1) for one in (0, 1) for later in (0, 1) for bounded in (0, 1)}
    assert len(registry.SPECS) == 26 and len(offered) == 160
    assert digest(offered) == "0d7d4bfebcf2"


def test_the_erp_reads_the_prompts_it_did(monkeypatch):
    # seed_prompts loads .env as it is imported; here that would hand the machine's settings to every later test.
    monkeypatch.setattr(cli, "load_env", lambda: None)
    import seed_prompts
    assert len(seed_prompts.PROMPTS) == 21
    # 2026-12-02: the bug family's fix line lets a bug create the files its plan names and edit a test the fix makes untrue.
    assert digest(seed_prompts.PROMPTS) == "5feb954fec58"


def test_the_erp_plans_with_the_steps_it_did():
    # 2026-12-02: PLAN_REPORT keeps every ask, a step per symptom and the KNOWN_BROKEN list (the bench against jerabot).
    # 2026-12-02 later: an error the API answers is proven by a request test, not a mocked API (case 29).
    assert digest(planner.TEMPLATES) == "1891da3be0f2"


# A project the harness has no adapter for: its profile describes each check as a command.
OTHER = '''
[project]
name = "other"

[[component]]
name = "app"
path = "."
adapter = "command"
source = ["src"]
suffixes = [".py"]
tests = ["tests/*"]
comment = "#"

[[component.check]]
name = "run_suite"
role = "test"
label = "pytest"
cmd = ["sh", "-c", "echo '3 passed, 1 failed in 0.1s'; exit 1"]
passed = '(\\d+) passed'
failed = '(\\d+) failed'
failing = '^FAILED (\\S+?)::'

[[component.check]]
name = "run_lint"
role = "lint"
unit = "error"
cmd = ["sh", "-c", "echo 'src/a.py:3:1: E501 line too long'; exit 1", "lint", "{paths}"]
finding = '^(?P<path>[^:\\s]+):(?P<pos>\\d+:\\d+): (?P<rule>\\S+) (?P<message>.*)$'

[[component.check]]
name = "run_types"
role = "typecheck"
cmd = ["sh", "-c", "exit 0"]
'''


def other_profile(tmp_path):
    from agentic_os_harness import layout
    (tmp_path / "other.toml").write_text(OTHER)
    return layout.load(tmp_path / "other.toml")


def test_a_profile_describes_a_component_no_adapter_knows(tmp_path):
    profile = other_profile(tmp_path)
    app, = profile.components
    assert (profile.name, app.path, app.adapter) == ("other", "", "command"), "a component at the root carries no prefix"
    assert app.holds("src/a.py") and app.inside("src/a.py") == "src/a.py" and app.under("src") == "src"


def test_a_command_check_is_read_by_its_summary_its_findings_or_its_exit_code(tmp_path, monkeypatch):
    from agentic_os_harness.tools import command
    monkeypatch.setenv("ERP_ROOT", str(tmp_path))
    monkeypatch.delenv("AGENT_ROOT", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    app, = other_profile(tmp_path).components
    suite, lint, types = command.checks(app)
    assert [(c.name, c.role, c.label) for c in (suite, lint, types)] == [
        ("run_suite", "test", "pytest"), ("run_lint", "lint", "lint"), ("run_types", "typecheck", "types")]
    red = suite.run(None)
    # The line the gates read, the same one the Rails and vitest runners write.
    assert "SUMMARY runs=4 failures=1 errors=0" in red.content and not red.ok and red.error == "the suite is red"
    found = lint.run(["src/a.py"])
    assert not found.ok and lint.parse(found.content) == {"src/a.py": {("E501", "line too long"): "3:1"}}
    assert lint.unit == "error" and lint.suffixes == (".py",)
    assert types.parse is None and types.run(None).ok, "no regex: the exit code is all it says"
    assert not lint.run(["../outside.py"]).ok, "a path outside the component never reaches the command"
    tools = command.specs(app)
    assert sorted(tools) == ["run_lint", "run_suite", "run_types"]
    assert tools["run_suite"]["steps"] == {"reproduce", "fix", "gates"} and tools["run_lint"]["steps"] == {"fix", "gates"}


# The same project with commands that read the files they are given: the suite is green, the type check is green, and
# the linter reports one finding per line that says BAD, whatever else the file holds.
LIVE = '''
[project]
name = "other"
state = "{state}"

[[component]]
name = "app"
path = "."
adapter = "command"
source = ["src"]
suffixes = [".py"]
tests = ["tests/*"]

[[component.check]]
name = "run_suite"
role = "test"
cmd = ["sh", "-c", "echo '4 passed in 0.1s'"]
passed = '(\\d+) passed'

[[component.check]]
name = "run_lint"
role = "lint"
unit = "error"
cmd = [
  "sh", "-c",
  """for f in "$@"; do grep -n BAD "$f" | sed "s|^\\\\([0-9]*\\\\):.*# \\\\(.*\\\\)$|$f:\\\\1:1: X1 \\\\2|"; done; exit 1""",
  "lint", "{{paths}}",
]
finding = '^(?P<path>[^:\\s]+):(?P<pos>\\d+:\\d+): (?P<rule>\\S+) (?P<message>.*)$'

[[component.check]]
name = "run_types"
role = "typecheck"
cmd = ["sh", "-c", "exit 0"]
'''

# What the other process does: a file that carried one finding is rewritten twice, and the gates run after each write.
GATED = '''
import json
from agentic_os_harness import layout, prompts
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine
from agentic_os_harness.tools import registry

source = layout.root() / "src" / "a.py"
source.write_text("x = 1  # BAD one\\n")
engine = Engine.__new__(Engine)
engine.on_event = lambda kind, text: None
tracker = BudgetTracker()


def gates():
    runs = engine._stale_gates(tracker)
    for name, args in runs:
        engine._track(name, args, registry.dispatch(name, args, "gates"), tracker)
    return [name for name, _ in runs], engine._gate_verdict(tracker, "bug")


engine._keep_before("src/a.py", tracker)
source.write_text("x = 2  # BAD one\\n")
tracker.note_write("src/a.py")
first = gates()
source.write_text("x = 2  # BAD one\\ny = 3  # BAD two\\n")
tracker.note_write("src/a.py")
second = gates()
print(json.dumps({"tools": sorted(registry.SPECS), "first": first, "second": second, "lint": tracker.gates["run_lint"],
                  "prefix": prompts.PREFIX, "state": str(layout.state()), "search": list(layout.dirs("search"))}))
'''


def test_the_engine_gates_a_project_its_profile_alone_describes(tmp_path):
    """The whole path for a project with no adapter of its own, in a process of its own (a profile is chosen once per
    process): its tools reach the registry, a write makes its checks stale, and the linter is judged by what is new."""
    import subprocess
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (tmp_path / "other.toml").write_text(LIVE.format(state=tmp_path / "state"))
    env = {**os.environ, "AGENT_PROFILE": str(tmp_path / "other.toml"), "AGENT_ROOT": str(root), "OTEL_SDK_DISABLED": "true"}
    done = subprocess.run([sys.executable, "-c", GATED], env=env, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[1])
    assert done.returncode == 0, done.stderr[-3000:]
    said = json.loads(done.stdout.splitlines()[-1])
    assert {"run_suite", "run_lint", "run_types"} <= set(said["tools"])
    assert not {"run_tests", "run_vitest", "run_rubocop", "graph_schema", "self_check"} & set(said["tools"]), \
        "the ERP's stay home"
    assert (said["prefix"], said["state"], said["search"]) == ("other-", str(tmp_path / "state"), ["src"])
    # The finding the file carried before the run is not the run's: red tool, green gate.
    assert said["first"] == [["run_suite", "run_lint", "run_types"], True], said
    assert said["second"] == [["run_suite", "run_lint", "run_types"],
                              "gates failed: lint: 1 new error in the files this run wrote: src/a.py:2:1 BAD two (X1)"], said


def test_the_prompts_of_any_project_name_nothing_of_the_erp(monkeypatch):
    import re
    monkeypatch.setattr(cli, "load_env", lambda: None)
    import seed_prompts
    erp = re.compile(r"\b(?:api|frontend)/|\bRails\b|rubocop|vitest|eslint|\btsc\b|\bERP|Minitest|graph_schema|graph_permissions"
                     r"|run_runner|self_check|run_tests|run_vitest")
    assert {name: erp.findall(text) for name, text in seed_prompts.GENERIC.items() if erp.search(text)} == {}
    # Every variable a generic prompt names is one prompts.variables fills.
    from agentic_os_harness import prompts
    named = {var for text in seed_prompts.GENERIC.values() for var in re.findall(r"\{\{(\w+)\}\}", text)}
    monkeypatch.setenv("ERP_ROOT", "/somewhere")
    assert named <= set(prompts.variables()), named - set(prompts.variables())
    assert prompts.variables()["SOURCE_DIRS"] == "api/app, api/lib or frontend/src"
