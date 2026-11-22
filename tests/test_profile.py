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
    assert digest(seed_prompts.PROMPTS) == "d80216a32af5"


def test_the_erp_plans_with_the_steps_it_did():
    assert digest(planner.TEMPLATES) == "bb94b28ce28c"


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
