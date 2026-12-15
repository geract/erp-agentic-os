"""The skill engine (agentic_os_harness/engine/skill.py): the harness runs the jerabot skill itself, with the call the
2026-12-02 bench made for its jerabot arm (erp-bench-tuning/bench.sh), so both answer from the same model, tools and text.
A fake claude stands in for the binary: it records its arguments and prints the stream-json events the real one does."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from helpers import fake_root

from agentic_os_harness.engine import skill
from agentic_os_harness.memory import episodic

PLAN = "## Plan\n🎯 **Goal:** g\n↩️ **Rollback:** `git checkout -- api/x.rb`\n✅ **Verify:** test\n⚠️ **Unchecked:** none"
BUILT = "Evidence: hecho\n↩️ **Rollback:** `git checkout -- api/x.rb`\n⚠️ **Unchecked:** none"
DIAGNOSIS = "Evidence: verb=fix ok\nLa causa ya está corregida en api/x.rb:3.\n⚠️ **Unchecked:** none"


def fake_claude(turns: list[dict]) -> Path:
    """A claude binary that answers turn n with turns[n] ({"result", "write"}) and appends its argv to calls.jsonl."""
    home = Path(tempfile.mkdtemp())
    (home / "turns.json").write_text(json.dumps(turns))
    script = home / "claude"
    script.write_text(f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
home = Path(__file__).parent
calls = home / "calls.jsonl"
n = len(calls.read_text().splitlines()) if calls.exists() else 0
with calls.open("a") as out:
    out.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(), "env": sorted(os.environ)}}) + "\\n")
turn = json.loads((home / "turns.json").read_text())[n]
for path, text in turn.get("write", {{}}).items():
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)
print("not json: a login banner")
print(json.dumps({{"type": "system", "subtype": "init", "session_id": "sess-1"}}))
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "result": turn["result"],
                  "session_id": "sess-1", "num_turns": 7, "total_cost_usd": 1.5,
                  "usage": {{"input_tokens": 10, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 5000,
                            "output_tokens": 200}},
                  "modelUsage": {{"claude-opus-5-5": {{"costUSD": 1.5}}}}}}))
""")
    script.chmod(0o755)
    return script


def calls(script: Path) -> list[dict]:
    return [json.loads(line) for line in (script.parent / "calls.jsonl").read_text().splitlines()]


@pytest.fixture
def erp(monkeypatch):
    root = fake_root()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "api").mkdir()
    (root / "api/x.rb").write_text("class X\nend\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base"], cwd=root, check=True)
    monkeypatch.setattr(episodic, "EPISODES", Path(tempfile.mkdtemp()))
    monkeypatch.setenv("AGENT_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("AGENT_EFFORT", "high")
    return root


def engine(script, monkeypatch, events=None):
    monkeypatch.setenv("CLAUDE_BIN", str(script))
    return skill.SkillEngine(on_event=(lambda kind, text: events.append((kind, text))) if events is not None else None)


def test_the_first_turn_is_the_skill_with_the_benchs_model_flags_and_a_clean_environment(erp, monkeypatch):
    script = fake_claude([{"result": DIAGNOSIS}])
    monkeypatch.setenv("CLAUDECODE", "1")  # what a launching Claude session leaves in the environment
    engine(script, monkeypatch).run("Inventario — Stock no filtra")
    call = calls(script)[0]
    assert call["argv"][:2] == ["-p", "/jerabot Inventario — Stock no filtra"]
    for flag, value in (("--model", "claude-opus-5-5"), ("--effort", "high"), ("--output-format", "stream-json")):
        assert call["argv"][call["argv"].index(flag) + 1] == value, flag
    assert "--verbose" in call["argv"] and "--dangerously-skip-permissions" in call["argv"]
    assert "--resume" not in call["argv"]
    assert Path(call["cwd"]).resolve() == erp.resolve()
    assert "CLAUDECODE" not in call["env"] and "ERP_ROOT" not in call["env"]


def test_an_answer_that_is_not_a_plan_ends_the_run_in_one_turn_and_carries_the_bill(erp, monkeypatch):
    script = fake_claude([{"result": DIAGNOSIS}])
    episode = engine(script, monkeypatch).run("Compras — x", approval=lambda trace: pytest.fail("nothing to approve"))
    assert len(calls(script)) == 1
    assert episode["family"] == "skill" and episode["result"] == "success" and episode["stop_reason"] == "completed"
    assert episode["answer"] == DIAGNOSIS and episode["session_id"] == "sess-1" and episode["written"] == []
    assert (episode["tokens_in"], episode["tokens_cached"], episode["tokens_out"], episode["cost_usd"]) == (6010, 5000, 200, 1.5)
    assert episode["rounds"] == 7 and episode["duration"] >= 0
    assert episodic.load(episode["trace_id"][:8])["answer"] == DIAGNOSIS


def test_a_plan_that_wrote_nothing_waits_and_ok_resumes_the_same_session(erp, monkeypatch):
    script = fake_claude([{"result": PLAN}, {"result": BUILT, "write": {str(erp / "api/x.rb"): "class X\n  y\nend\n"}}])
    events, planned = [], []
    eng = engine(script, monkeypatch, events)
    episode = eng.run("Servicios — Generar factura falla", approve=False, approval=lambda trace: "ok",
                      on_planned=planned.append)
    assert [p["result"] for p in planned] == ["planned"] and planned[0]["answer"] == PLAN
    assert any(text.startswith("plan ready: waiting for approval of trace") for _, text in events)
    second = calls(script)[1]["argv"]
    assert second[:2] == ["-p", "OK"] and second[second.index("--resume") + 1] == "sess-1"
    assert episode["result"] == "success" and episode["answer"] == BUILT and episode["written"] == ["api/x.rb"]
    assert episode["rounds"] == 14 and episode["tokens_out"] == 400 and episode["cost_usd"] == 3.0


def test_new_words_on_a_plan_go_to_the_session_as_they_are(erp, monkeypatch):
    script = fake_claude([{"result": PLAN}, {"result": PLAN}])
    words = iter(["falta también el filtro", None])
    episode = engine(script, monkeypatch).run("x", approve=False, approval=lambda trace: next(words))
    assert calls(script)[1]["argv"][:2] == ["-p", "falta también el filtro"]
    assert episode["result"] == "planned" and episode["stop_reason"] == "awaiting approval"


def test_without_an_approval_callable_the_plan_ends_the_run_and_resume_continues_it(erp, monkeypatch):
    script = fake_claude([{"result": PLAN}, {"result": BUILT, "write": {str(erp / "api/new.rb"): "class New\nend\n"}}])
    eng = engine(script, monkeypatch)
    planned = eng.run("Contabilidad — x", approve=False)
    assert planned["result"] == "planned" and len(calls(script)) == 1
    assert [s["status"] for s in planned["steps"]] == ["pending"], "cli.main lets a planned episode be resumed"
    built = skill.SkillEngine().run("Contabilidad — x", resume=planned)
    second = calls(script)[1]["argv"]
    assert second[:2] == ["-p", "OK"] and second[second.index("--resume") + 1] == "sess-1"
    assert built["trace_id"] == planned["trace_id"] and built["created"] == ["api/new.rb"]
    assert built["cost_usd"] == 3.0 and built["rounds"] == 14, "the result line is the task's, plan and build together"


def test_a_failed_turn_is_recorded_as_an_llm_error(erp, monkeypatch):
    home = Path(tempfile.mkdtemp())
    script = home / "claude"
    script.write_text(f"#!{sys.executable}\nimport sys\nprint('boom', file=sys.stderr)\nsys.exit(3)\n")
    script.chmod(0o755)
    episode = engine(script, monkeypatch).run("x")
    assert episode["result"] == "stopped" and episode["stop_reason"] == "llm error" and "boom" in episode["error"]


def test_the_cli_prints_a_skill_answer_as_the_skill_wrote_it():
    from agentic_os_harness.render import render_answer
    episode = {"family": "skill", "answer": PLAN, "result": "planned", "steps": [{"name": "skill", "evidence": PLAN}],
               "written": [], "gates": {}, "trace": []}
    assert render_answer(episode) == PLAN


def test_the_engine_is_chosen_by_agent_engine_and_a_resume_keeps_the_episodes_engine(monkeypatch):
    from agentic_os_harness import cli
    from agentic_os_harness.engine import loop
    monkeypatch.delenv("AGENT_ENGINE", raising=False)
    assert cli.engine_class(None) is loop.Engine, "jerabot is the tuning's reference, not what a run uses unasked"
    assert cli.engine_class({"family": "skill"}) is skill.SkillEngine
    monkeypatch.setenv("AGENT_ENGINE", "skill")
    assert cli.engine_class(None) is skill.SkillEngine
    assert cli.engine_class({"family": "bug"}) is loop.Engine


def test_a_plan_is_told_apart_from_an_answer():
    assert skill.is_plan(PLAN, written=[])
    assert not skill.is_plan(PLAN, written=["api/x.rb"]), "it wrote: that turn built"
    assert not skill.is_plan(DIAGNOSIS, written=[])


def test_the_environment_the_skill_gets_is_the_benchs():
    env = skill.clean_env()
    assert set(env) <= {"HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "TMPDIR", "PATH"}
    assert env["PATH"].split(":")[0] == "/opt/homebrew/bin" and env["SHELL"] == "/bin/zsh"
    assert os.environ.get("HOME") == env["HOME"]
