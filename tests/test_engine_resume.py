"""Runs that continue a recorded episode (--resume) or wait for the user's word on a plan."""
import json
import os
import tempfile
from pathlib import Path

from helpers import (fake_root, resumable_engine, PLAN_3D14E304, _engine_for, _Patched, _init_repo)
from agentic_os_harness.tools import registry
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.loop import Engine


def test_resume_starts_at_the_first_pending_step_without_classifying():
    from agentic_os_harness import prompts
    from agentic_os_harness.memory import episodic, semantic
    seen = []

    class Fake:
        tokens_in = tokens_out = 0
        one_shots = 0

        def chat(self, messages, tools):
            if tools is None:
                Fake.one_shots += 1
                return {"role": "assistant", "content": '{"family": "add"}'}, {}
            seen.append(messages[2]["content"])
            raise KeyboardInterrupt

    fake_root()
    episodes = Path(tempfile.mkdtemp())
    previous = {"trace_id": "878d3cd9deadbeef", "instruction": "add the contract", "family": "add",
                "steps": [{"name": "locate", "goal": "g", "status": "done", "evidence": "MARKER app/x.rb:1"},
                          {"name": "fix", "goal": "g", "status": "failed", "evidence": ""},
                          {"name": "verify", "goal": "g", "status": "pending", "evidence": ""}]}
    (episodes / "episodes.jsonl").write_text(json.dumps(previous) + "\n")
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    eng.session = "test-session"
    real = (prompts.get, semantic.recall, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    semantic.recall = lambda instruction: []
    semantic.remember = lambda lessons, source, instruction: 0
    episodic.EPISODES = episodes
    try:
        loaded = episodic.load("878d3cd9")
        eng.run(loaded["instruction"], resume=loaded)
        raise AssertionError("the interrupt must reach the caller")
    except KeyboardInterrupt:
        pass
    finally:
        prompts.get, semantic.recall, semantic.remember, episodic.EPISODES = real
    assert Fake.one_shots == 0, "a resumed run does not classify again"
    assert "[done] locate" in seen[0] and "Current step: fix" in seen[0] and "MARKER" in seen[0], seen[0]


def test_resume_with_a_new_instruction_continues_from_the_old_evidence():
    # Trace 2be4e835: --resume on a completed question re-printed its evidence after 0 rounds, and
    # the new instruction typed after the trace id was ignored (cli.py ran previous["instruction"]).
    previous = {"trace_id": "cd25c683448606ae38368230de07dbd8", "instruction": "Question: where is the price?",
                "family": "question", "steps": [{"name": "locate", "goal": "g", "status": "done",
                                                 "evidence": "the variant owns it (api/app/models/product_variant.rb:8)"}]}
    eng, restore = resumable_engine()
    try:
        same = eng.run(previous["instruction"], resume=previous)
        new = eng.run("Question: and in purchase orders?", resume=previous)
    finally:
        restore()
    assert same["rounds"] == 0 and same["steps"][0]["status"] == "done"
    assert new["steps"][0]["status"] != "done" and new["stop_reason"] == "llm error", new["stop_reason"]
    first = new["trace"][0]["content"]
    assert first.startswith("Question: and in purchase orders?") and "cd25c683" in first \
        and "api/app/models/product_variant.rb:8" in first, first
    assert new["instruction"] == "Question: and in purchase orders?"


def test_resume_of_the_same_instruction_continues_the_recorded_trace_and_bill():
    # Run 4dff51e8 planned and run 6f26f9ac built: the user read two trace ids and two result lines for one
    # task. The approval continues the recorded episode: its trace, and a bill that adds the plan's.
    previous = {"trace_id": "4dff51e8a8df849c7a10833e81e8f013", "span_id": "a1b2c3d4e5f60718",
                "instruction": "fix the price", "family": "bug", "rounds": 10, "duration": 64.1,
                "tokens_in": 336705, "tokens_cached": 281258, "tokens_out": 6259, "cost_usd": 0.31,
                "files_read": ["api/app/models/a.rb"], "graph_calls": 5, "written": [], "created": [],
                "steps": [{"name": "reproduce", "goal": "g", "status": "done", "evidence": "SUMMARY runs=3"},
                          {"name": "diagnose", "goal": "g", "status": "done", "evidence": "**Goal:** p"},
                          {"name": "fix", "goal": "g", "status": "pending", "evidence": ""},
                          {"name": "verify", "goal": "g", "status": "pending", "evidence": ""}]}
    eng, restore = resumable_engine()
    try:
        same = eng.run(previous["instruction"], resume=previous)
        new = eng.run("Question: and the cost?", resume=previous)
    finally:
        restore()
    assert same["trace_id"] == previous["trace_id"], same["trace_id"]
    assert same["span_id"], "the next --resume parents its span on this one"
    assert (same["rounds"], same["graph_calls"], same["cost_usd"]) == (11, 5, 0.31), "the plan's 10 rounds plus this one"
    assert same["duration"] >= 64.1 and same["files_read"] == ["api/app/models/a.rb"]
    assert (same["tokens_in"], same["tokens_cached"], same["tokens_out"]) == (336705, 281258, 6259)
    # A new instruction on an old trace is another task: its own trace and its own bill.
    assert new["trace_id"] != previous["trace_id"] and new["rounds"] < 10 and new["cost_usd"] is None


def test_a_budget_spent_in_fix_pauses_and_the_resume_continues_at_the_pending_item():
    from agentic_os_harness.engine import budget
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/test/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    plan_text = ("**Goal:** two tests\\n**Prior art:** none\\n**Risks:** none\\n"
                 "1. api/test/models/a_test.rb (nuevo) — covers api/app/models/a.rb:1; gate run_tests\\n"
                 "2. api/test/models/b_test.rb (nuevo) — covers api/app/models/a.rb:1; gate run_tests\\nDiscarded: none")

    class Fake:
        model = "fake"
        tokens_in = tokens_out = 0

        def __init__(self):
            self.replies = ['<function=read_file{"path": "api/app/models/a.rb"}></function>',
                            f'<function=finish_step{{"evidence": "{plan_text}"}}></function>',
                            '<function=write_file{"path": "api/test/models/a_test.rb", '
                            '"content": "class ATest\\nend\\n"}></function>',
                            '<function=read_file{"path": "api/app/models/a.rb"}></function>']

        def chat(self, messages, tools):
            if tools is None:
                return {"role": "assistant", "content": '{"family": "add"}'}, {}
            return {"role": "assistant", "content": self.replies.pop(0)}, {}

    os.environ.pop("AGENT_MAX_ROUNDS", None)
    real = (budget.BASE_ROUNDS, budget.ROUNDS_PER_ITEM)
    budget.BASE_ROUNDS, budget.ROUNDS_PER_ITEM = 0, 1
    try:
        with _Patched():
            eng = _engine_for(Fake())
            episode = eng._run("add two tests")
    finally:
        budget.BASE_ROUNDS, budget.ROUNDS_PER_ITEM = real
    assert episode["result"] == "paused" and episode["stop_reason"].startswith("paused (round budget spent (4); done 1/2"), \
        episode["stop_reason"]
    assert [i["status"] for i in episode["items"]] == ["done", "pending"]
    assert {s["name"]: s["status"] for s in episode["steps"]} == {"locate": "done", "fix": "pending", "gates": "pending",
                                                                    "report": "pending"}
    assert any("plan items: done 0/2 · pending: 1, 2; budget 2 more rounds" in e for e in eng.events), eng.events
    assert any("paused: done 1/2 · pending: 2; continue with --resume" in e for e in eng.events), eng.events

    class Resumed:
        tokens_in = tokens_out = 0
        seen = []

        def chat(self, messages, tools):
            Resumed.seen.append(messages)
            raise KeyboardInterrupt

    budget.BASE_ROUNDS, budget.ROUNDS_PER_ITEM = 0, 1
    try:
        with _Patched():
            eng = _engine_for(Resumed())
            try:
                eng._run("add two tests", resume=episode)
                raise AssertionError("the interrupt must reach the caller")
            except KeyboardInterrupt:
                pass
    finally:
        budget.BASE_ROUNDS, budget.ROUNDS_PER_ITEM = real
    assert any("[step] -> fix" in e for e in eng.events) and not any("-> locate" in e for e in eng.events), eng.events
    state = "\n".join(m["content"] for m in Resumed.seen[0] if m["role"] == "system")
    assert "Plan items: done 1/2 · pending: 2" in state and "Current item 2 (0 rounds so far)" in state, state
    assert "Round 1 of 1." in state, "sized for the one pending item (BASE 0, 1 a round here)"


def test_new_words_on_a_planned_episode_revise_its_plan_on_the_same_trace():
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    old = {"instruction": "add tests", "result": "planned", "stop_reason": "awaiting approval", "family": "add",
           "trace_id": "ab" * 16, "span_id": "cd" * 8, "files_read": ["api/app/models/a.rb"], "written": [],
           "understood": {"verb": "add", "must_not": [], "scope": ["models", "controllers"], "all": True, "assumes": []},
           "items": [], "rounds": 9, "duration": 10.0,
           "steps": [{"name": "locate", "status": "done", "evidence": "**Goal:** old\\n1. api/app/models/a.rb:1 — a test",
                      "notes": "", "no_change": "", "auto": False, "goal": "g"}]
           + [{"name": name, "status": "pending", "evidence": "", "notes": "", "no_change": "", "auto": False, "goal": "g"}
              for name in ("fix", "verify")]}
    revised = ("**Goal:** revised\\n**Prior art:** none\\n**Risks:** none\\n1. api/app/models/a.rb:1 — the model test\\n"
               "2. api/test/requests/a_request_test.rb (nuevo) — the controllers\\nDiscarded: none")

    class Fake:
        tokens_in = tokens_out = 0
        one_shots = 0
        seen = []

        def chat(self, messages, tools):
            if tools is None:
                Fake.one_shots += 1
                return {"role": "assistant", "content": "{}"}, {}
            Fake.seen.append(messages)
            return {"role": "assistant", "content": f'<function=finish_step{{"evidence": "{revised}"}}></function>'}, {}

    with _Patched():
        eng = _engine_for(Fake())
        episode = eng._run("add tests. faltan los controllers", resume=old, approve=False)
    assert Fake.one_shots == 0, "the family and the reading of the instruction come from the planned episode"
    assert episode["result"] == "planned" and episode["trace_id"] == old["trace_id"], (episode["result"], episode["trace_id"])
    first = Fake.seen[0][-1]["content"]
    assert first.startswith("add tests. faltan los controllers") and "Revise it for the instruction above" in first, first
    assert "**Goal:** old" in first, "the earlier plan travels with the new words"
    assert [i["n"] for i in episode["items"]] == [1, 2], "the revised plan's items, not the old plan's"
    assert "api/app/models/a.rb" in episode["files_read"], "read by the earlier run, not owed again"
    assert episode["rounds"] == 10, "one round on top of the plan's nine"


def test_an_episode_recorded_before_items_existed_gets_them_from_its_plan_on_resume():
    fake_root()
    old = {"instruction": "add tests", "result": "stopped", "stop_reason": "verify red", "family": "add",
           "trace_id": "ab" * 16, "span_id": "cd" * 8, "files_read": [], "rounds": 89, "duration": 1.0,
           "written": ["api/test/test_helper.rb", "api/test/factories/branches.rb", "api/test/models/role_test.rb"],
           "steps": [{"name": name, "status": status, "evidence": evidence, "notes": "", "no_change": "", "auto": False,
                      "goal": "g"}
                     for name, status, evidence in (("locate", "done", PLAN_3D14E304), ("fix", "done", "wrote"),
                                                    ("verify", "failed", ""))]}

    class Fake:
        tokens_in = tokens_out = 0
        seen = []

        def chat(self, messages, tools):
            Fake.seen.append(messages)
            raise KeyboardInterrupt

    with _Patched():
        eng = _engine_for(Fake())
        try:
            eng._run("add tests", resume=old)
            raise AssertionError("the interrupt must reach the caller")
        except KeyboardInterrupt:
            pass
    assert any("[step] -> fix" in e for e in eng.events) and not any("-> verify" in e for e in eng.events), eng.events
    assert any("plan items: done 2/5 · pending: 3, 6, 11; budget 24 more rounds" in e for e in eng.events), eng.events
    state = "\n".join(m["content"] for m in Fake.seen[0] if m["role"] == "system")
    assert "Current item 3 (0 rounds so far)" in state, state


def test_pr_or_commits_typed_after_a_build_record_only_what_it_wrote():
    root = fake_root().resolve()
    _init_repo(root)
    from agentic_os_harness.tools import git
    (root / "frontend/src/views").mkdir(parents=True)
    (root / "frontend/src/views/ProductForm.tsx").write_text("export const a = 0\n")
    assert git.git_commit("init", ["frontend/src/views/ProductForm.tsx"]).ok, "the branch step needs a commit to start from"
    (root / "frontend/src/views/ProductForm.tsx").write_text("export const a = 1\n")
    (root / "frontend/src/views/Mine.tsx").write_text("export const mine = 1\n")  # the user's own change, not the build's
    report = "**Goal:** done\n1. frontend/src/views/ProductForm.tsx:1 — x — tsc ok\nDiscarded: none"
    built = {"instruction": "arregla el formulario de productos", "result": "success", "stop_reason": "completed",
             "family": "bug", "trace_id": "ab" * 16, "span_id": "cd" * 8, "rounds": 12, "duration": 60.0, "graph_calls": 1,
             "written": ["frontend/src/views/ProductForm.tsx"], "created": [],
             "files_read": ["frontend/src/views/ProductForm.tsx"], "items": [],
             "steps": [{"name": n, "status": "done", "evidence": e, "notes": "", "no_change": "", "auto": False, "goal": "g"}
                       for n, e in (("reproduce", "SUMMARY"), ("diagnose", "**Goal:** plan"), ("fix", "wrote"),
                                    ("verify", report))]}
    assert planner.follows_build("pr", built) is True and planner.follows_build("Commits.", built) is False
    assert planner.follows_build("pr", {**built, "result": "planned"}) is None
    assert planner.follows_build("algo más", built) is None
    assert planner.family_for(None, "pr", built) == "commit" and planner.family_for(None, "commits", built) == "commit"
    assert planner.wants_pr("PR: abre el cambio", None) and not planner.wants_pr("commits", built)
    assert planner.branch_name("Arregla el formulario: campos vacíos!", "abcdef0123456789") == \
        "agent/arregla-el-formulario-campos-vac-os-abcdef01"
    assert [s.name for s in planner.build_plan("commit").steps] == ["review", "commit"]
    assert [s.name for s in planner.build_plan("commit", pr=True).steps] == ["review", "branch", "commit", "publish"]

    class Fake:
        tokens_in = tokens_out = 0
        seen = []

        def chat(self, messages, tools):
            Fake.seen.append(list(messages))
            if tools is None:  # the grouping call of the harness's commit step
                return {"role": "assistant", "content": '{"groups": [{"message": "Fix the product form", '
                                                        '"paths": ["frontend/src/views/ProductForm.tsx"]}]}'}, {}
            raise KeyboardInterrupt  # publish is the model's: the test stops there

    with _Patched():
        eng = _engine_for(Fake())
        try:
            eng._run("pr", resume=built)
            raise AssertionError(f"the interrupt must reach the caller: {eng.events}")
        except KeyboardInterrupt:
            pass
    plans = [e for e in eng.events if e.startswith("[plan] ")]
    assert [p.split(":")[0] for p in plans] == ["[plan] review", "[plan] branch", "[plan] commit", "[plan] publish"], plans
    tools = [e for e in eng.events if e.startswith("[tool] ")]
    assert any(e.startswith("[tool] git_status") for e in tools) and \
        any(e.startswith("[tool] git_diff frontend/src/views/ProductForm.tsx") for e in tools), tools
    assert not any("Mine.tsx" in e for e in tools), "the user's own change is not in scope"
    assert any(e.startswith("[tool] git_commit ['frontend/src/views/ProductForm.tsx'] ok=True") for e in tools), tools
    assert "[step] <- commit done" in eng.events, eng.events
    grouping = next(m["content"] for m in Fake.seen[0] if m["role"] == "user")
    assert grouping.startswith("Files to commit, each in exactly one group:\nfrontend/src/views/ProductForm.tsx\n"), grouping
    assert "pr\n\nThe build this run records (trace abababab) answered the instruction:\narregla el formulario" in grouping
    assert report not in grouping and "## diff frontend/src/views/ProductForm.tsx" in grouping, grouping
    assert "Mine.tsx" not in grouping


def test_the_build_reads_the_approved_plans_files_before_its_first_round():
    # b7162acf's build re-read 48k of the 54k characters its plan had read (17 read_file rounds).
    from agentic_os_harness.engine.loop import LLMError
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/test/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    (root / "api/test/models/b_test.rb").write_text("class BTest\nend\n")
    plan_text = ("**Goal:** a scope\n**Risks:** none\n**Prior art:** none\n"
                 "1. api/app/models/a.rb:1 — add the scope. Gate: run_tests\n"
                 "2. api/test/models/a_test.rb (nuevo, patrón de api/test/models/b_test.rb:1) — its test\nDiscarded: none")
    resume = {"trace_id": "b" * 32, "span_id": "c" * 16, "instruction": "add a scope", "family": "add", "result": "planned",
              "stop_reason": "awaiting approval", "rounds": 3, "duration": 10.0, "written": [], "created": [],
              "files_read": ["api/app/models/a.rb", "api/test/models/b_test.rb"], "understood": None, "items": None,
              "steps": [{"name": "locate", "status": "done", "evidence": plan_text, "notes": "", "no_change": "", "auto": False},
                        {"name": "fix", "status": "pending", "evidence": "", "notes": "", "no_change": "", "auto": False},
                        {"name": "gates", "status": "pending", "evidence": "", "notes": "", "no_change": "", "auto": True},
                        {"name": "verify", "status": "pending", "evidence": "", "notes": "", "no_change": "", "auto": False}]}

    class Fake:
        model = "fake"
        tokens_in = tokens_cached = tokens_out = 0
        cost_usd = 0.0

        def __init__(self):
            self.seen = []

        def chat(self, messages, tools):
            self.seen.append(messages)
            raise LLMError("stop here")
    fake = Fake()
    with _Patched():
        eng = _engine_for(fake)
        episode = eng._run("add a scope", resume=resume)
    assert episode["stop_reason"] == "llm error"
    first = fake.seen[0]
    reads = [m for m in first if m.get("role") == "tool" and m.get("name") == "read_file"]
    assert [m["subject"] for m in reads] == ["api/app/models/a.rb", "api/test/models/b_test.rb"], reads
    assert "class A" in reads[0]["content"], "the content is in the transcript, not a summary"
    assert any("because the approved plan names them" in m["content"] for m in first if m["role"] == "system")
    assert any("read_file api/app/models/a.rb ok=True (named by the approved plan)" in e for e in eng.events), eng.events


def test_the_approved_plan_builds_on_in_the_same_run_and_session():
    # Run 80f36044: the build, a second process, re-read 10 of the plan's 29 files over 7 rounds before its first edit.
    from agentic_os_harness.memory import episodic
    from agentic_os_harness.reflect import review
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/test/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    plan_text = ("**Goal:** one test\\n**Prior art:** none\\n**Risks:** none\\n"
                 "1. api/test/models/a_test.rb (nuevo) — covers api/app/models/a.rb:1; gate run_tests\\nDiscarded: nothing")

    class Fake:
        model = "fake"
        tokens_in = tokens_out = 0

        def __init__(self):
            self.replies = ['<function=read_file{"path": "api/app/models/a.rb"}></function>',
                            f'<function=finish_step{{"evidence": "{plan_text}"}}></function>',
                            '<function=write_file{"path": "api/test/models/a_test.rb", "content": "class ATest\\nend\\n"}>'
                            '</function>',
                            '<function=finish_step{"evidence": "1. api/test/models/a_test.rb:1 - the test of A"}></function>']

        def chat(self, messages, tools):
            if tools is None:
                return {"role": "assistant", "content": '{"family": "add", "verb": "add", "scope": [], "assumes": []}'}, {}
            return {"role": "assistant", "content": self.replies.pop(0)}, {}

    canned = {"run_tests": ToolResult(True, "SUMMARY runs=628 failures=0 errors=0"),
              "run_rubocop": ToolResult(True, "1 file inspected, no offenses detected"), "self_check": ToolResult(True, "OK")}
    recorded, approvals = [], []
    real_dispatch, real_findings = registry.dispatch, review.findings
    registry.dispatch = lambda name, args, step, llm=None: canned.get(name) or real_dispatch(name, args, step, llm)
    review.findings = lambda llm, family, bundle, why=None: []
    os.environ["AGENT_BASELINE_RUNS"] = "627"
    os.environ.pop("AGENT_MAX_ROUNDS", None)
    try:
        with _Patched():
            episodic.record = lambda episode: recorded.append(dict(episode))
            eng = _engine_for(Fake())
            shown = []
            episode = eng._run("add a test for A", approve=False, approval=lambda trace: approvals.append(trace) or "ok",
                               on_planned=shown.append)
    finally:
        registry.dispatch, review.findings = real_dispatch, real_findings
        os.environ.pop("AGENT_BASELINE_RUNS", None)
    assert len(approvals) == 1 and shown and shown[0]["result"] == "planned", (approvals, shown)
    assert [e["result"] for e in recorded] == ["planned", "success"] and recorded[0]["trace_id"] == recorded[1]["trace_id"]
    assert episode["result"] == "success" and [s["status"] for s in episode["steps"]] == ["done"] * 4, episode["steps"]
    assert "approved: building on in the same session" in "\n".join(eng.events)
    assert not any("named by the approved plan" in e for e in eng.events), "nothing re-read: the session holds the plan's reads"
    # The write closes the item and its new test runs green: the harness closes fix, no round to restate the plan.
    assert episode["rounds"] == 3 and (root / "api/test/models/a_test.rb").exists()
    report = episode["steps"][-1]["evidence"]
    # Since 2026-12-02 a done item is fix's own line, and the plan's Discarded stays in the plan (Delta 1).
    assert report.startswith("**Goal:** one test") and "1. api/test/models/a_test.rb - written" in report, report
    assert "Review: 0 finding(s) sent back to fix; last pass 0 finding(s)" in report and "Discarded" not in report

    class Declines(Fake):
        pass
    recorded.clear()
    (root / "api/test/models/a_test.rb").unlink()
    try:
        with _Patched():
            episodic.record = lambda episode: recorded.append(dict(episode))
            eng = _engine_for(Declines())
            episode = eng._run("add a test for A", approve=False, approval=lambda trace: None, on_planned=lambda e: None)
    finally:
        registry.dispatch = real_dispatch
    assert episode["result"] == "planned" and len(recorded) == 1, "recorded once while waiting, not again at the end"
    assert "no approval: the run ends as planned" in "\n".join(eng.events)


def test_a_frontend_plan_without_tooling_ends_planned_before_the_approval_is_awaited():
    root = fake_root()
    (root / "frontend/src").mkdir(parents=True)
    (root / "frontend/package.json").write_text("{}")
    (root / "frontend/src/a.ts").write_text("export const a = 1\n")
    plan_text = ("**Goal:** g\\n**Prior art:** none\\n**Risks:** none\\n"
                 "1. frontend/src/a.ts:1 - the fix; gate run_tsc\\nDiscarded: none")

    class Fake:
        model = "fake"
        tokens_in = tokens_out = 0

        def __init__(self):
            self.replies = ['<function=read_file{"path": "frontend/src/a.ts"}></function>',
                            f'<function=finish_step{{"evidence": "{plan_text}"}}></function>']

        def chat(self, messages, tools):
            if tools is None:
                return {"role": "assistant", "content": '{"family": "add"}'}, {}
            return {"role": "assistant", "content": self.replies.pop(0)}, {}
    waited = []
    with _Patched():
        eng = _engine_for(Fake())
        episode = eng._run("add a", approve=False, approval=lambda trace_id: waited.append(trace_id) or "ok")
    assert episode["result"] == "planned" and waited == [], (episode["result"], episode["stop_reason"], waited)
    from agentic_os_harness import cli
    assert "npm ci" in episode["blocked"] and any("npm ci" in line for line in cli.footer_lines(episode)), episode["blocked"]
    assert any("plan ready, not built" in e for e in eng.events), eng.events
