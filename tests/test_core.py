import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Traces c531f066d6 and 2621eb4164 in the clifford-os project are this file's own spans (the harness this one was cloned from).
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from agentic_os_harness.tools.format import EMPTY_OUTPUT_MESSAGE, ensure_visible, run_command, truncate
from agentic_os_harness.tools import files, registry, ruby
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine, TEXT_CALL
from agentic_os_harness.memory import working


def fake_root() -> Path:
    root = Path(tempfile.mkdtemp())
    os.environ["ERP_ROOT"] = str(root)
    return root


def test_truncate_keeps_head_and_tail():
    text = "\n".join(str(i) for i in range(300))
    out = truncate(text)
    lines = out.splitlines()
    assert lines[0] == "0" and lines[-1] == "299" and any("omitted" in l for l in lines)


def test_run_command_keeps_stdout_tail_over_stderr_noise():
    cmd = ["sh", "-c", "seq 80; echo '627 runs, 1 assertions, 4 failures, 0 errors'; seq 200 >&2"]
    assert "627 runs" in run_command(cmd, cwd=".", timeout=10).content


def test_empty_output_message():
    assert ensure_visible("   ") == EMPTY_OUTPUT_MESSAGE


def test_read_file_window_is_100_lines():
    root = fake_root()
    (root / "a.txt").write_text("\n".join(f"l{i}" for i in range(1, 251)))
    result = files.read_file("a.txt")
    numbered = [l for l in result.content.splitlines() if "\t" in l]
    assert len(numbered) == 100 and numbered[0].split("\t")[0].strip() == "1"
    assert "continues" in result.content
    tail = files.read_file("a.txt", start_line=201)
    assert len([l for l in tail.content.splitlines() if "\t" in l]) == 50


def test_read_file_returns_a_file_that_fits_two_windows_whole():
    root = fake_root()
    (root / "b.txt").write_text("\n".join(f"l{i}" for i in range(1, 151)))
    result = files.read_file("b.txt")
    assert len([line for line in result.content.splitlines() if "\t" in line]) == 150
    assert "continues" not in result.content
    tail = files.read_file("b.txt", start_line=101)
    assert len([line for line in tail.content.splitlines() if "\t" in line]) == 50


def test_write_file_rejects_ruby_that_does_not_parse():
    root = fake_root()
    result = files.write_file("x.rb", "def broken(")
    assert not result.ok and "does not parse" in result.error
    assert not (root / "x.rb").exists()


def test_write_file_flags_a_concern_included_with_a_namespace():
    # AGENTS.md: app/services/concerns are top-level constants, included as ::Name (extract/selfcheck.rb).
    root = fake_root()
    result = files.write_file("y.rb", "class Y\n  include Services::Concerns::PaginatedIndex\nend\n")
    assert not result.ok and (root / "y.rb").exists()
    assert "concern_prefix" in result.content and "include ::PaginatedIndex" in result.content
    assert files.write_file("z.rb", "class Z\n  include ::PaginatedIndex\n  include Pagy::Backend\nend\n").ok


def test_write_file_flags_an_index_service_missing_its_overrides():
    root = fake_root()
    (root / "app/services/things").mkdir(parents=True)
    partial = "module Things\n  class IndexService\n    def build_scope\n      @scope\n    end\n  end\nend\n"
    result = files.write_file("app/services/things/index_service.rb", partial)
    assert not result.ok and "index_service_overrides" in result.content
    assert "apply_filters, cache_key_prefix, serializer_class" in result.content


def test_write_file_accepts_clean_ruby():
    fake_root()
    result = files.write_file("ok.rb", "class Ok\n  def value\n    1\n  end\nend\n")
    assert result.ok


def test_paths_outside_root_are_rejected():
    fake_root()
    assert not files.read_file("../../etc/passwd").ok
    assert not files.read_file("/etc/passwd").ok


def test_registry_filters_tools_by_step():
    reproduce = {t["function"]["name"] for t in registry.tools_for_step("reproduce")}
    assert reproduce == {"run_tests", "run_vitest", "finish_step"}
    verify_tools = {t["function"]["name"] for t in registry.tools_for_step("verify")}
    assert {"run_tsc", "run_eslint", "run_vitest", "run_rubocop", "self_check"} <= verify_tools
    fix = {t["function"]["name"] for t in registry.tools_for_step("fix")}
    assert "write_file" in fix and "run_tests" not in fix
    verify = {t["function"]["name"] for t in registry.tools_for_step("verify")}
    assert {"read_file", "search_repo"} <= verify, "verify can edit but not read"
    assert {t["function"]["name"] for t in registry.tools_for_step("review")} == {"git_status", "git_diff", "read_file", "finish_step"}
    assert {t["function"]["name"] for t in registry.tools_for_step("commit")} == {"git_commit", "finish_step"}


def test_bug_template_order():
    plan = planner.build_plan("bug")
    assert [s.name for s in plan.steps] == ["reproduce", "locate", "diagnose", "fix", "verify"]


def test_dispatch_refuses_tools_outside_the_step():
    root = fake_root()
    result = registry.dispatch("write_file", {"path": "z.rb", "content": "class Z\nend\n"}, "verify")
    assert not result.ok and not (root / "z.rb").exists()


def test_failed_write_is_not_counted():
    fake_root()
    tracker = BudgetTracker()
    Engine.__new__(Engine)._track("write_file", {"path": "../x.rb"}, files.write_file("../x.rb", "x"), tracker)
    assert tracker.writes == 0


def test_finish_step_needs_evidence_the_tools_showed():
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.seen_paths.add("test/models/token_quota_test.rb:36")
    tracker.test_summaries.append({"runs": 1, "failures": 1, "errors": 0, "writes_at": 0})
    step = planner.Step("reproduce", "x")
    assert eng._accept_finish(step, {"evidence": "stock_manager_service_test.rb:235"}, tracker) is not True
    assert eng._accept_finish(step, {"evidence": "test/models/token_quota_test.rb:36 fails"}, tracker) is True


def test_text_function_calls_are_parsed():
    for text in ['<function=finish_step{"evidence": "a.rb:1"}</function>',
                 '<function=finish_step{"evidence": "a.rb:1"}></function>',
                 '<function=finish_step>{"evidence": "a.rb:1"}</function>']:
        assert TEXT_CALL.findall(text) == [("finish_step", '{"evidence": "a.rb:1"}')]


def test_edit_file_replaces_exactly_one_match():
    root = fake_root()
    (root / "e.rb").write_text("class E\n  def value\n    1\n  end\nend\n")
    assert not files.edit_file("e.rb", "missing", "x").ok
    assert not files.edit_file("e.rb", "end", "end").ok
    assert (root / "e.rb").read_text().count("    1\n") == 1
    assert files.edit_file("e.rb", "    1\n", "    2\n").ok
    assert "    2\n" in (root / "e.rb").read_text()


def test_write_file_refuses_existing_files():
    root = fake_root()
    (root / "w.rb").write_text("class W\nend\n")
    assert not files.write_file("w.rb", "class W2\nend\n").ok
    assert (root / "w.rb").read_text() == "class W\nend\n"


def test_edit_file_is_offered_in_fix_and_verify_and_counted():
    verify = {t["function"]["name"] for t in registry.tools_for_step("verify")}
    assert "edit_file" in verify and "write_file" not in verify
    root = fake_root()
    (root / "c.rb").write_text("class C\nend\n")
    tracker = BudgetTracker()
    Engine.__new__(Engine)._track("edit_file", {"path": "c.rb"}, files.edit_file("c.rb", "C", "D"), tracker)
    assert tracker.writes == 1 and "c.rb" in tracker.seen_paths


def test_compact_returns_a_view_and_keeps_history():
    history = [{"role": "tool", "content": "SUMMARY line\n" + "x" * 2000}]
    history += [{"role": "user", "content": "s"}] * working.KEEP_RECENT
    view = working.compact(history)
    assert view[0]["content"].startswith("[compacted] SUMMARY line")
    assert history[0]["content"].startswith("SUMMARY line\nxxx")
    history = [{"role": "user", "content": "s"}] * 3
    history.append({"role": "tool", "content": "DIAGNOSE out\n" + "y" * 2000})
    history.append({"role": "user", "content": "next step"})
    assert working.compact(history)[3]["content"].startswith("DIAGNOSE out"), "recent window is kept"
    view = working.compact(history, boundary=4)
    assert view[3]["content"].startswith("[compacted] DIAGNOSE out"), "a finished step compacts even when recent"
    assert history[3]["content"].startswith("DIAGNOSE out")


def test_run_command_timeout_kills_the_whole_process_group():
    import subprocess
    result = run_command(["sh", "-c", "echo started; sleep 2718 & wait"], cwd=".", timeout=1)
    survivors = subprocess.run(["pgrep", "-f", "sleep 2718"], capture_output=True, text=True).stdout.split()
    subprocess.run(["pkill", "-f", "sleep 2718"])
    assert not result.ok and "timed out" in result.error and result.timed_out
    assert survivors == [], f"orphaned: {survivors}"
    # The output so far and what was still running are the only clues to what hung.
    assert "started" in result.content and "sleep 2718" in result.content, result.content


def test_run_tests_kills_orphaned_workers_first():
    import subprocess
    import time
    # Reparented to init under a worker's name, the way a parent-only watchdog leaves one.
    subprocess.run(["bash", "-c", '(exec -a "Rails test worker 9 - FakeTest#test_x" sleep 2719 &)'])
    time.sleep(0.3)
    reaped = ruby.reap_orphan_workers()
    time.sleep(0.3)
    survivors = subprocess.run(["pgrep", "-f", "Rails test worker 9 - FakeTest"], capture_output=True,
                               text=True).stdout.split()
    assert any("FakeTest#test_x" in r for r in reaped), reaped
    assert survivors == [], f"still alive: {survivors}"


def test_locate_and_diagnose_need_a_read_file_outside_tests():
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.note_read("api/test/services/stock_manager_service_test.rb")
    tracker.seen_paths.add("api/test/services/stock_manager_service_test.rb:27")
    tracker.note_read("frontend/src/utils/hooks/__tests__/useAuthority.test.ts")
    for name in ("locate", "diagnose"):
        step = planner.Step(name, "x")
        assert eng._accept_finish(step, {"evidence": "api/test/services/stock_manager_service_test.rb:27"}, tracker) is not True
        assert eng._accept_finish(step, {"evidence": "frontend/src/utils/hooks/__tests__/useAuthority.test.ts"},
                                  tracker) is not True
    tracker.note_read("api/app/services/stock_manager_service.rb")
    assert eng._accept_finish(planner.Step("locate", "x"), {"evidence": "api/app/services/stock_manager_service.rb:20"},
                              tracker) is True


def test_not_a_file_names_files_with_the_same_basename():
    root = fake_root()
    (root / "api/app/services").mkdir(parents=True)
    (root / "api/app/services/stock_manager_service.rb").write_text("class X\nend\n")
    for result in (files.read_file("api/app/models/stock_manager_service.rb"),
                   files.edit_file("api/app/models/stock_manager_service.rb", "a", "b")):
        assert not result.ok and "api/app/services/stock_manager_service.rb" in result.error, result.error


def test_bug_family_refuses_writes_under_test():
    from agentic_os_harness.engine.loop import refused
    assert refused("bug", "write_file", {"path": "api/app/models/product.rb"}), "new files in a bug fix"
    assert refused("bug", "edit_file", {"path": "api/test/models/product_test.rb"})
    assert refused("bug", "write_file", {"path": "api/test/x_test.rb"})
    assert not refused("bug", "edit_file", {"path": "api/app/services/stock_manager_service.rb"})
    assert not refused("bug", "read_file", {"path": "api/test/x_test.rb"})
    assert refused("refactor", "edit_file", {"path": "api/test/models/product_test.rb"})
    assert refused("refactor", "write_file", {"path": "api/test/support/helper.rb"})
    assert not refused("refactor", "edit_file", {"path": "api/app/models/product.rb"})
    assert not refused("add", "write_file", {"path": "api/test/models/new_test.rb"})
    # The frontend's tests sit next to the code (frontend/CLAUDE.md): src/**/__tests__/ and *.test.ts(x).
    assert refused("bug", "edit_file", {"path": "frontend/src/utils/hooks/__tests__/useAuthority.test.ts"})
    assert refused("refactor", "edit_file", {"path": "frontend/src/services/ApiService.test.ts"})
    assert not refused("bug", "edit_file", {"path": "frontend/src/utils/hooks/useAuthority.ts"})


def test_cli_prompt_round_trips_tool_calls():
    from agentic_os_harness.engine.loop import cli_prompt
    call = '<function=finish_step{"evidence": "a.rb:1"}></function>'
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "fix it"},
                {"role": "assistant", "content": "done " + call, "tool_calls": [{}]},
                {"role": "tool", "tool_call_id": "text_0", "content": "SUMMARY runs=1 failures=0 errors=0"}]
    system, prompt = cli_prompt(messages, registry.tools_for_step("fix"))
    assert "SYS" in system and "edit_file" in system and "<function=" in system
    assert "SUMMARY runs=1" in prompt and "fix it" in prompt
    assert TEXT_CALL.findall(prompt) == [("finish_step", '{"evidence": "a.rb:1"}')]
    assert "<function=" not in cli_prompt(messages[:2], None)[0]


def test_families_and_templates():
    assert [s.name for s in planner.build_plan("question").steps] == ["locate"]
    assert [s.name for s in planner.build_plan("add").steps] == ["locate", "fix", "verify"]
    assert [s.name for s in planner.build_plan("refactor").steps] == ["reproduce", "locate", "fix", "verify"]
    assert [t["function"]["name"] for t in registry.tools_for_step("answer")] == ["finish_step"]
    from agentic_os_harness import prompts
    for family in ("add", "refactor", "question"):
        assert prompts.get(f"family-{family}").strip()


def test_family_for_reuses_a_recorded_family_and_classifies_otherwise():
    from agentic_os_harness import prompts

    class Fake:
        calls = 0

        def __init__(self, reply):
            self.reply = reply

        def chat(self, messages, tools):
            Fake.calls += 1
            return {"role": "assistant", "content": self.reply}, {}

    fake = Fake('{"family": "add"}')
    real = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        assert planner.family_for(fake, "x", {"family": "question"}) == "question" and Fake.calls == 0
        assert planner.family_for(fake, "x", {"family": ""}) == "add" and Fake.calls == 1
        assert planner.family_for(fake, "x", None) == "add" and Fake.calls == 2
        assert planner.family_for(Fake("nope"), "x", None) is None
    finally:
        prompts.get = real


def test_a_declared_family_skips_the_classifier():
    from agentic_os_harness import prompts

    class Fake:
        calls = 0

        def chat(self, messages, tools):
            Fake.calls += 1
            return {"role": "assistant", "content": '{"family": "bug"}'}, {}

    real = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        assert planner.classify(Fake(), "Question: how does X work?") == "question" and Fake.calls == 0
        assert planner.classify(Fake(), "Delete: the method Y") == "delete" and Fake.calls == 0
        assert planner.classify(Fake(), "question x without a colon") == "bug" and Fake.calls == 1
    finally:
        prompts.get = real


def test_light_backend_is_sonnet_at_high_effort():
    keys = ("AGENT_BACKEND", "AGENT_MODEL_LIGHT", "AGENT_EFFORT")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(AGENT_BACKEND="claude-cli", AGENT_MODEL_LIGHT="sonnet", AGENT_EFFORT="low")
    try:
        engine = Engine()
        assert engine.llm.candidates[0].effort == "low"
        assert engine.light.candidates[0].model == "sonnet" and engine.light.candidates[0].effort == "high"
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_every_family_builds_a_plan():
    for family in planner.FAMILIES:
        assert planner.build_plan(family).steps


def test_a_provider_error_before_classify_records_no_family():
    from agentic_os_harness import prompts
    from agentic_os_harness.engine.loop import LLMError
    from agentic_os_harness.memory import episodic, semantic

    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            raise LLMError("provider unreachable")

    fake_root()
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    eng.session = "test-session"
    real = (prompts.get, semantic.recall, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    semantic.recall = lambda instruction: []
    semantic.remember = lambda lessons, source, instruction: 0
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        # No declared family: "Question: ..." is settled without the classifier since the prefix rule.
        episode = eng.run("what happens to a charge larger than the balance?")
    finally:
        prompts.get, semantic.recall, semantic.remember, episodic.EPISODES = real
    assert episode["stop_reason"] == "llm error", episode["stop_reason"]
    assert episode["family"] == "", "a family the classifier never produced is not recorded as one"


def test_episode_records_the_lessons_it_recalled():
    # 0 of 101 recorded episodes said whether a lesson was recalled, so whether the lessons help
    # could not be measured from the record; evals/episodes.py reads this back.
    from agentic_os_harness import prompts
    from agentic_os_harness.engine.loop import LLMError
    from agentic_os_harness.memory import episodic, semantic

    class Fake:
        tokens_in = tokens_out = 0
        calls = 0

        def chat(self, messages, tools):
            Fake.calls += 1
            if Fake.calls == 1:
                return {"role": "assistant", "content": '{"family": "question"}'}, {}
            raise LLMError("provider unreachable")

    fake_root()
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    eng.session = "test-session"
    real = (prompts.get, semantic.recall, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    semantic.recall = lambda instruction: [{"content": "scopes go above associations", "source": "trace:abc", "score": 0.9}]
    semantic.remember = lambda lessons, source, instruction: 0
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        episode = eng.run("Question: where is a Conversation closed?")
    finally:
        prompts.get, semantic.recall, semantic.remember, episodic.EPISODES = real
    assert episode["stop_reason"] == "llm error", episode["stop_reason"]
    assert episode["recalled"] == ["trace:abc"]


def test_a_deferred_postmortem_records_the_episode_after_wait():
    from agentic_os_harness import prompts
    from agentic_os_harness.engine.loop import LLMError
    from agentic_os_harness.memory import episodic, semantic

    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            raise LLMError("provider unreachable")

    fake_root()
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    eng.session = "test-session"
    eng.defer_postmortem = True
    real = (prompts.get, semantic.recall, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    semantic.recall = lambda instruction: []
    semantic.remember = lambda lessons, source, instruction: 0
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        episode = eng.run("Question: where is a Conversation closed?")
        assert episode["stop_reason"] == "llm error", episode["stop_reason"]
        eng.wait()
        assert episode["lessons"] == "" and episode["tokens_in"] == 0
        assert len((episodic.EPISODES / "episodes.jsonl").read_text().splitlines()) == 1
    finally:
        prompts.get, semantic.recall, semantic.remember, episodic.EPISODES = real


def test_episodes_report_counts_recurring_failures():
    from evals.episodes import report
    rejection = {"role": "tool", "content": "Step not accepted yet: run the test suite first"}
    episodes = [
        {"instruction": "fix it", "family": "bug", "stop_reason": "completed", "recalled": ["trace:a"], "trace": [],
         "cost_usd": 1.0},
        {"instruction": "fix it", "family": "bug", "stop_reason": "no new evidence in 5 rounds", "trace": [rejection],
         "cost_usd": 0.25},
        {"instruction": "add x", "family": "add", "stop_reason": "completed", "trace": []},
    ]
    text = "\n".join(report(episodes))
    assert "episodes 3 · completed 2" in text, text
    assert "stop reasons: completed 2, no_progress 1" in text, text
    assert "run the test suite first 1" in text
    # Episodes recorded before `recalled` existed count as runs without a lesson.
    assert "recalled lessons: 1/1 completed · without: 1/2" in text, text
    assert "✓✗ (2) fix it" in text and "add x" not in text, "one line per instruction run at least twice"
    assert "cost usd: 2 priced · total 1.25 · completed median 1.00" in text, text
    assert "cost usd: none recorded" in "\n".join(report(episodes[2:])), "101 episodes predate the field"
    assert report([]) == ["episodes 0 · completed 0"]


def green_tracker(runs):
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    tracker.note_tests({"runs": runs, "failures": 0, "errors": 0})
    tracker.rubocop_ok = tracker.selfcheck_ok = True
    tracker.review, tracker.review_at = [], tracker.writes  # reviewed clean already: these engines have no llm to call
    return tracker


def test_add_verify_needs_more_runs_than_baseline():
    eng = Engine.__new__(Engine)
    step = planner.Step("verify", "x")
    assert eng._accept_finish(step, {"evidence": "green"}, green_tracker(627), family="add") is not True
    assert eng._accept_finish(step, {"evidence": "green"}, green_tracker(628), family="add") is True
    assert eng._accept_finish(step, {"evidence": "green"}, green_tracker(627), family="bug") is True


def test_replan_returns_to_fix_twice_then_stops():
    from agentic_os_harness.engine import replan
    plan = planner.build_plan("bug")
    verify = plan.steps[-1]
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    tracker.note_tests({"runs": 627, "failures": 1, "errors": 0})
    verify.status = "failed"
    assert replan.replan(plan, verify, tracker, "verify red") == "fix"
    assert verify.status == "pending" and "replan 1" in plan.steps[3].evidence
    eng = Engine.__new__(Engine)
    assert eng._accept_finish(plan.steps[3], {"evidence": "app/models/x.rb"}, tracker) is not True, "fix must write again"
    tracker.note_write("app/models/x.rb")
    assert eng._accept_finish(plan.steps[3], {"evidence": "app/models/x.rb"}, tracker) is True
    assert replan.replan(plan, verify, tracker, "verify red") == "fix"
    assert replan.replan(plan, verify, tracker, "verify red") is None
    assert replan.replan(plan, plan.steps[1], tracker, "no new evidence") is None


def test_hypothesis_appears_after_two_replans():
    eng = Engine.__new__(Engine)
    plan = planner.build_plan("bug")
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    assert "Hypothesis:" not in eng._plan_state(plan, plan.steps[3], "g", tracker)
    tracker.replans["verify"] = 2
    state = eng._plan_state(plan, plan.steps[3], "g", tracker)
    assert "Hypothesis:" in state and "app/models/x.rb" in state


def test_postmortem_sees_the_end_of_a_long_evidence():
    from agentic_os_harness import prompts
    from agentic_os_harness.reflect import postmortem
    seen = {}

    class Recorder:
        def chat(self, messages, tools):
            seen["user"] = messages[-1]["content"]
            return {"role": "assistant", "content": "ok"}, {}

    # What a step declares it could not prove sits at its end: on trace 2ccb6c97 the verify step
    # said so after 2655 characters and the postmortem reported the run as having no blockers.
    evidence = "\n".join(["the three gates pass."] + [f"detail {i}" for i in range(60)]
                         + ["not covered by any automated test"])
    episode = {"instruction": "i", "result": "success", "stop_reason": "completed", "rounds": 1,
               "steps": [{"name": "verify", "status": "done", "evidence": evidence}]}
    real = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        postmortem.lessons(Recorder(), episode)
    finally:
        prompts.get = real
    assert "the three gates pass" in seen["user"], "the opening claim"
    assert "not covered by any automated test" in seen["user"], "the caveat it closes with"
    assert len(seen["user"]) < len(evidence), "still bounded: the evidence is model-authored"


def test_postmortem_names_the_tools_each_step_had():
    # The lesson of trace 6486630e asked the next run to run a test that locate has no tool for, and
    # recall fed it back: a gap the step could not close is not a failure, and the prompt judges by this line.
    from agentic_os_harness import prompts
    from agentic_os_harness.reflect import postmortem
    seen = {}

    class Recorder:
        def chat(self, messages, tools):
            seen["user"] = messages[-1]["content"]
            return {"role": "assistant", "content": "ok"}, {}

    episode = {"instruction": "i", "result": "success", "stop_reason": "completed", "rounds": 1,
               "steps": [{"name": "locate", "status": "done", "evidence": "e"}]}
    real = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        postmortem.lessons(Recorder(), episode)
    finally:
        prompts.get = real
    lines = seen["user"].splitlines()
    line = lines[lines.index("- locate: done - e") + 1]
    assert line.startswith("  tools: ") and "search_repo" in line and "run_tests" not in line, line


def test_postmortem_survives_llm_error_and_lands_in_episode():
    from agentic_os_harness import prompts
    from agentic_os_harness.reflect import postmortem
    from agentic_os_harness.engine.loop import LLMError
    from agentic_os_harness.memory import episodic

    class Broken:
        def chat(self, messages, tools):
            raise LLMError("down")

    class Fine:
        def chat(self, messages, tools):
            return {"role": "assistant", "content": "worked: x\nfailed: y\nlearned: z"}, {}

    episode = {"instruction": "i", "family": "bug", "result": "success", "stop_reason": "completed",
               "steps": [{"name": "fix", "status": "done", "evidence": "e"}], "rounds": 1,
               "tokens_in": 1, "tokens_out": 1, "duration": 1.0, "error": "", "trace": []}
    real_prompts = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        assert postmortem.lessons(Broken(), episode) == ""
        episode["lessons"] = postmortem.lessons(Fine(), episode)
    finally:
        prompts.get = real_prompts
    assert episode["lessons"].startswith("worked: x")
    real_episodes = episodic.EPISODES
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        episodic.record(episode)
        assert "learned: z" in (episodic.EPISODES / "episodes.jsonl").read_text()
    finally:
        episodic.EPISODES = real_episodes


def test_mutate_injects_once_and_restores_including_new_files():
    import subprocess
    from evals import mutate
    root = tempfile.mkdtemp()
    repo = str(Path(root) / "api")
    Path(repo).mkdir()
    (Path(repo) / "a.rb").write_text("x = 1 + 2\n")
    (Path(repo) / "coverage").mkdir()
    (Path(repo) / "coverage/index.html").write_text("old\n")
    subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"], check=True)
    task = {"mutation": {"file": "api/a.rb", "old": "1 + 2", "new": "1 - 2"}}
    mutate.inject(task, root)
    assert mutate.status(root) == [" M api/a.rb"]
    try:
        mutate.inject(task, root)
        raise AssertionError("second inject on a dirty tree must be refused")
    except RuntimeError:
        pass
    (Path(repo) / "stub.rb").write_text("class Stub\nend\n")
    (Path(repo) / "coverage/index.html").write_text("rewritten by rails test\n")
    assert mutate.status(root) == [" M api/a.rb", "?? api/stub.rb"], \
        "the tracked coverage/ the erp rewrites on every run is not a change"
    mutate.restore(root)
    assert mutate.status(root) == [] and not (Path(repo) / "stub.rb").exists()
    assert mutate.load("mutation_variant_pricing")["mutation"]["old"] == \
        "self.price = margin > 0 ? cost_price / (1 - margin.to_d / 100) : cost_price"


def test_graph_tools_on_the_real_graph():
    from agentic_os_harness.graph import local
    impact = local.graph_impact("StockManagerService#calculate_weighted_average")
    assert impact.ok and "StockManagerService#adjust" in impact.content
    assert "Api::V1::Products::VariantsController#create" in impact.content
    # `class << self` defs are class methods, apart from the instance method of the same name.
    assert "stock_manager_service.rb:11" in local.graph_query("StockManagerService.adjust").content
    assert "products" in local.graph_schema("products").content
    assert "product_type string" in local.graph_schema("products").content
    assert "user:index:all Listar usuarios" in local.graph_permissions("user").content
    assert "account:create:all" in local.graph_permissions().content
    missing = local.graph_permissions("nope")
    assert not missing.ok and "subjects: account" in missing.error
    assert not local.graph_query("NoSuchThing").ok
    assert "kind=scope" in local.graph_query("ProductVariant#for_product").content


def test_delete_family_and_impact_guarded_tools():
    from agentic_os_harness.engine.loop import LLMError  # noqa: F401 - module import side effects
    assert [s.name for s in planner.build_plan("delete").steps] == ["impact", "confirm", "delete", "verify"]
    assert {"delete_file", "remove_method"} <= {t["function"]["name"] for t in registry.tools_for_step("delete")}
    root = fake_root()
    (root / "app").mkdir()
    (root / "app/thing.rb").write_text("class Thing\n  def keep\n    1\n  end\n\n  # why it exists\n  def drop_me\n    2\n  end\nend\n")
    refused = files.remove_method("app/thing.rb", "StockManagerService#calculate_weighted_average")
    assert not refused.ok and "dependents" in refused.error
    removed = files.remove_method("app/thing.rb", "Thing#drop_me")
    assert removed.ok, removed.error
    assert (root / "app/thing.rb").read_text() == "class Thing\n  def keep\n    1\n  end\nend\n"
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    confirm = planner.Step("confirm", "x")
    assert eng._accept_finish(confirm, {"evidence": "none"}, tracker) == "run graph_impact on what you will delete first"
    eng._track("graph_impact", {"name": "x"}, local_result("3 dependents of x:\na\nb\nc"), tracker)
    assert "dependents" in eng._accept_finish(confirm, {"evidence": "none"}, tracker)
    eng._track("graph_impact", {"name": "y"}, local_result("0 dependents of y:\n(none)"), tracker)
    assert "cite a file" in eng._accept_finish(confirm, {"evidence": "none"}, tracker)
    eng._track("graph_query", {"name": "y"}, local_result("y kind=method file=app/y.rb:3"), tracker)
    assert eng._accept_finish(confirm, {"evidence": "app/y.rb:3 has no dependents"}, tracker) is True


def local_result(content):
    from agentic_os_harness.tools.format import ToolResult
    return ToolResult(True, content)



def test_claude_cli_drops_a_fabricated_tool_result():
    from agentic_os_harness.engine.loop import cut_fabricated
    text = ('Checking.\n\n<function=graph_impact{"name": "A#x"}></function>\n\ntool result:\n3 dependents of A#x\n\n'
            'So it has callers.\n<function=graph_impact{"name": "B#y"}></function>')
    assert cut_fabricated(text) == 'Checking.\n\n<function=graph_impact{"name": "A#x"}></function>\n\n'
    assert cut_fabricated("plain <function=finish_step{\"evidence\": \"x\"}></function>") == \
        "plain <function=finish_step{\"evidence\": \"x\"}></function>"



def test_confirm_with_dependents_stops_the_run():
    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            return {"role": "assistant", "content": '<function=finish_step{"evidence": "app/y.rb:3"}></function>'}, {}

    eng = Engine.__new__(Engine)
    eng.llm = Fake()
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    eng._track("graph_query", {"name": "y"}, local_result("y kind=method file=app/y.rb:3"), tracker)
    eng._track("graph_impact", {"name": "y"}, local_result("2 dependents of y:\na\nb"), tracker)
    plan = planner.build_plan("delete")
    assert eng._run_step(plan.steps[1], plan, [], tracker, "sys", "") == "dependents found"



def test_edit_file_requires_a_prior_read_in_the_run():
    root = fake_root()
    (root / "c.rb").write_text("class C\nend\n")

    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            return {"role": "assistant",
                    "content": '<function=edit_file{"path": "c.rb", "old": "C", "new": "D"}></function>'}, {}

    eng = Engine.__new__(Engine)
    eng.llm = Fake()
    eng.on_event = lambda kind, text: None
    os.environ["AGENT_MAX_ROUNDS"] = "2"
    try:
        plan = planner.build_plan("bug")
        history = []
        eng._run_step(plan.steps[3], plan, history, BudgetTracker(), "sys", "")
        assert any("read c.rb with read_file before editing" in m["content"]
                   for m in history if m["role"] == "tool"), history
        assert (root / "c.rb").read_text() == "class C\nend\n", "the unread file must not change"
        tracker = BudgetTracker()
        tracker.note_read("c.rb")
        eng._run_step(plan.steps[3], plan, [], tracker, "sys", "")
        assert (root / "c.rb").read_text() == "class D\nend\n", "after a read the edit goes through"
    finally:
        del os.environ["AGENT_MAX_ROUNDS"]


def test_a_write_refreshes_the_graph_of_the_paths_it_indexes():
    from agentic_os_harness.graph import build
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    calls, notes = [], []
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: notes.append(text)
    tracker = BudgetTracker()
    written = ToolResult(True, "wrote", size=5)
    real_refresh = build.refresh
    try:
        build.refresh = lambda r, changed: calls.append((r, changed))
        eng._track("edit_file", {"path": "api/app/models/x.rb"}, written, tracker)
        assert calls == [(str(root), ["api/app/models/x.rb"])] and notes == ["graph refreshed: api/app/models/x.rb"]
        eng._track("write_file", {"path": "frontend/src/views/x.tsx"}, written, tracker)
        assert calls[-1] == (str(root), ["frontend/src/views/x.tsx"]), "the frontend's modules are graphed too"
        eng._track("write_file", {"path": "frontend/public/x.js"}, written, tracker)
        eng._track("edit_file", {"path": "api/test/models/x_test.rb"}, written, tracker)
        eng._track("edit_file", {"path": "api/config/routes.rb"}, written, tracker)
        eng._track("edit_file", {"path": "app/models/x.rb"}, written, tracker)  # unprefixed: not a repository path
        assert len(calls) == 2
        eng._track("delete_file", {"path": "api/db/schema.rb"}, written, tracker)
        assert calls[-1] == (str(root), ["api/db/schema.rb"])

        def broken(r, changed):
            raise RuntimeError("prism")
        build.refresh = broken
        eng._track("remove_method", {"path": "api/lib/y.rb"}, written, tracker)
        assert notes[-1] == "graph refresh failed for api/lib/y.rb: prism" and tracker.writes == 8
    finally:
        build.refresh = real_refresh


def test_incremental_refresh_equals_full_rebuild():
    import networkx as nx
    from agentic_os_harness.graph import build
    root = Path(tempfile.mkdtemp())
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/db").mkdir()
    (root / "api/db/schema.rb").write_text('ActiveRecord::Schema[8.0].define(version: 1) do\n'
                                           '  create_table "things", force: :cascade do |t|\n    t.string "name"\n  end\nend\n')
    (root / "api/db/seeds.rb").write_text('permission_data = [\n'
                                          '  { subject_class: "thing", action: "index", scope: "all", name: "Listar" }\n]\n')
    (root / "api/app/models/thing.rb").write_text("class Thing < ApplicationRecord\n  def shout\n    name.upcase\n  end\nend\n")
    (root / "api/app/models/other.rb").write_text("class Other\n  def quiet\n    1\n  end\nend\n")
    real_var = build.VAR
    build.VAR = Path(tempfile.mkdtemp())
    try:
        before, _ = build.build(str(root))
        build.save(before, {})
        assert before.nodes["Thing#shout"]["file"] == "api/app/models/thing.rb"
        assert before.nodes["permission:thing:index:all"]["file"] == "api/db/seeds.rb"
        (root / "api/app/models/other.rb").write_text("class Other\n  def loud\n    Thing.new.shout\n  end\nend\n")
        incremental = build.refresh(str(root), ["api/app/models/other.rb"])
        full, _ = build.build(str(root))
        assert not nx.utils.graphs_equal(before, full)
        assert incremental.has_edge("Other#loud", "Thing#shout")
        assert nx.utils.graphs_equal(incremental, full)
        (root / "api/app/models/other.rb").unlink()
        incremental = build.refresh(str(root), ["api/app/models/other.rb"])
        full, _ = build.build(str(root))
        assert "Other" not in incremental and nx.utils.graphs_equal(incremental, full)
    finally:
        build.VAR = real_var



def test_corpus_comments_keep_the_code_line_they_explain():
    from agentic_os_harness.research import corpus
    root = Path(tempfile.mkdtemp())
    (root / "api/app").mkdir(parents=True)
    (root / "api/app/a.rb").write_text("# frozen_string_literal: true\n\nclass A\n  # Why it exists:\n  # two lines\n  def x\n  end\nend\n")
    found = corpus.comments(str(root))
    assert found == [{"source": "api/app/a.rb:4", "content": "Why it exists: two lines\ndef x"}], found
    (root / "frontend/src").mkdir(parents=True)
    (root / "frontend/src/a.ts").write_text("// eslint-disable-next-line x\nimport x from 'y'\n\n/**\n * Why it exists:\n"
                                           " * two lines\n */\nexport const a = 1\n// trailing\n")
    found = corpus.ts_comments(str(root))
    assert found == [{"source": "frontend/src/a.ts:4", "content": "Why it exists: two lines\nexport const a = 1"},
                     {"source": "frontend/src/a.ts:9", "content": "trailing"}], found


def test_corpus_comments_read_only_the_dirs_asked_for():
    from agentic_os_harness.research import corpus
    root = Path(tempfile.mkdtemp())
    for d in ("app", "lib"):
        (root / d).mkdir()
        (root / d / "a.rb").write_text("# why\ndef x\n")
    assert [c["source"] for c in corpus.comments(str(root), ("lib",))] == ["lib/a.rb:1"]


def test_corpus_markdown_chunks_keep_the_heading_and_window_long_sections():
    from agentic_os_harness.research import corpus
    root = Path(tempfile.mkdtemp()) / "guides"
    root.mkdir()
    long = " ".join(f"w{i}" for i in range(corpus.WORDS + 50))
    (root / "routing.md").write_text("# Routing\n\n```ruby\n# a code comment is not a heading\n```\n\n## Resources\n" + long + "\n")
    found = corpus.markdown_chunks(root / "routing.md")
    assert found[0]["source"] == "guides/routing.md:1" and found[0]["content"].endswith("not a heading\n```"), found[0]
    assert [c["source"] for c in found[1:]] == ["guides/routing.md:7", "guides/routing.md:7"], found
    assert found[1]["content"].startswith("## Resources w0 ") and len(found[1]["content"].split()) == corpus.WORDS
    assert found[2]["content"].split()[0] == f"w{corpus.WORDS - corpus.OVERLAP - 2}", found[2]["content"][:40]


def test_corpus_rails_source_prefixes_each_gem_dir():
    import subprocess
    from agentic_os_harness.research import corpus
    gems = Path(tempfile.mkdtemp())
    names = ("activerecord-8.1.3.1", "turbo-rails-2.0.0", "rails-8.1.3.1")
    for name in names:
        (gems / name / "lib").mkdir(parents=True)
        (gems / name / "lib/a.rb").write_text("# why\ndef x\n")
    real = subprocess.run
    subprocess.run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="\n".join(str(gems / n) for n in names) + "\n", stderr="")
    try:
        found = corpus.rails_source("/repo")
    finally:
        subprocess.run = real
    assert found == [{"source": "activerecord-8.1.3.1/lib/a.rb:1", "content": "why\ndef x"}], found


def test_index_embeds_in_small_batches():
    from agentic_os_harness.research import index

    class Fake:
        def embed(self, texts, **kw):
            seen.update(kw)
            return iter([[0.0] * 384 for _ in texts])

    seen: dict = {}
    index._model = Fake()
    try:
        index.embed(["a", "b"])
    finally:
        index.release()
    assert seen.get("batch_size") == index.BATCH == 8, seen


def test_index_round_trip_on_the_vector_db():
    from agentic_os_harness.research import index
    assert index.replace("check", [{"source": "t:1", "content": "the quota resets at two in the morning Mexico City time"},
                                   {"source": "t:2", "content": "campaign budgets are edited through the executor"}]) == 2
    try:
        hits = index.search("when does the token quota reset?", 1, kinds=["check"])
        assert hits[0]["source"] == "t:1", hits
    finally:
        with index.connect() as conn:
            conn.execute("delete from chunks where kind = 'check'")


def test_researcher_admits_not_found_instead_of_synthesising():
    from agentic_os_harness import prompts
    from agentic_os_harness.research import agent
    plan_prompt = prompts.get("research-plan")

    class Critic:
        def chat(self, messages, tools):
            system = messages[0]["content"]
            if system == plan_prompt:
                return {"role": "assistant", "content": '{"queries": ["q1", "q2"]}'}, {}
            return {"role": "assistant", "content": '{"sufficient": false, "useful": [], "reformulate": ["q3"]}'}, {}

    calls = []
    real_search, real_web = agent.index.search, agent.web.search
    agent.index.search = lambda q, k, kinds=None: calls.append(q) or [{"id": q, "source": "s", "kind": "comment", "content": "unrelated"}]
    agent.web.search = lambda q, limit=5: [{"id": "web:x", "source": "x", "kind": "web", "page": None, "content": "unrelated"}]
    try:
        result = agent.research("how are TikTok ads billed?", Critic())
    finally:
        agent.index.search, agent.web.search = real_search, real_web
    assert result.ok and result.content.startswith("Not found") and "q3" in result.content
    assert calls == ["q1", "q2", "q3", "q3"], calls  # three corpus passes, no synthesis


def test_semantic_memory_recalls_a_lesson_and_survives_a_dead_db():
    import os
    from agentic_os_harness.memory import semantic
    from agentic_os_harness.research import index
    task = "add a scope to the Account model that lists the archived accounts"
    assert semantic.remember("Convention learned: scopes are declared above associations", "episode:check", task) == 1
    try:
        assert any(r["source"] == "episode:check"
                   for r in semantic.recall("add a scope on the Account model listing archived accounts"))
        assert semantic.remember("Convention learned: scopes go above the associations in a model",
                                 "episode:check", task) == 0, "the same task run again replaces its lesson"
        with index.connect() as conn:
            kept = [r[0] for r in conn.execute("select content from chunks where source = 'episode:check'").fetchall()]
        assert kept == ["Convention learned: scopes go above the associations in a model"], kept
        assert semantic.remember("Charge the token quota before writing the reply, not after", "episode:check",
                                 "charge the quota before the reply is written") == 1
    finally:
        with index.connect() as conn:
            conn.execute("delete from chunks where source = 'episode:check'")
    os.environ["AGENT_VECTOR_DB"] = "dbname=does_not_exist_xyz"
    try:
        assert semantic.remember("x", "y", "z") == 0 and semantic.recall("x") == []
    finally:
        del os.environ["AGENT_VECTOR_DB"]



def test_distinct_successful_tool_calls_count_as_progress_but_repeats_do_not():
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    for i in range(5):
        tracker.start_round()
        eng._track("search_repo", {"pattern": f"p{i}"}, ToolResult(True, "app/a.rb"), tracker)
        tracker.end_round()
    assert tracker.exhausted() is None, "five different searches are exploration, not idling"
    for _ in range(5):
        tracker.start_round()
        eng._track("search_repo", {"pattern": "p0"}, ToolResult(True, "app/a.rb"), tracker)
        tracker.end_round()
    assert tracker.exhausted() == "no new evidence in 5 rounds"



def test_claude_cli_keeps_one_conversation_per_run():
    import os
    from agentic_os_harness.engine.loop import ClaudeCLI
    tmp = Path(tempfile.mkdtemp())
    log = tmp / "log"
    fake = tmp / "claude"
    fake.write_text('#!/bin/sh\necho "$@" >> "$FAKE_LOG"\nwhile IFS= read -r line; do\n  printf \'%s\\n\' "$line" >> "$FAKE_LOG.in"\n'
                    '  printf \'{"type":"result","result":"<function=finish_step{\\\\"evidence\\\\": \\\\"x\\\\"}></function>",'
                    '"usage":{"input_tokens":1,"output_tokens":1}}\\n\'\ndone\n')
    fake.chmod(0o755)
    old_path = os.environ["PATH"]
    os.environ["PATH"] = f"{tmp}:{old_path}"
    os.environ["FAKE_LOG"] = str(log)
    tools = [{"type": "function", "function": {"name": "x", "description": "d", "parameters": {}}}]
    try:
        cli = ClaudeCLI()
        first = [{"role": "system", "content": "S"}, {"role": "system", "content": "plan A"},
                 {"role": "user", "content": "do the task"}]
        message, _ = cli.chat(first, tools)
        assert "finish_step" in message["content"]
        second = [{"role": "system", "content": "S"}, {"role": "system", "content": "plan B"},
                  {"role": "user", "content": "do the task"}, {"role": "assistant", "content": message["content"]},
                  {"role": "tool", "content": "wrote 1 byte"}]
        cli.chat(second, tools)
        cli.close()
    finally:
        os.environ["PATH"] = old_path
        del os.environ["FAKE_LOG"]
    assert log.read_text().count("--input-format stream-json") == 1, "one process per run"
    turns = (tmp / "log.in").read_text().splitlines()
    assert len(turns) == 2 and "plan B" in turns[1] and "wrote 1 byte" in turns[1] and "do the task" not in turns[1]



def test_light_model_backend_for_classify_and_postmortem():
    from agentic_os_harness.engine.loop import ClaudeCLI
    assert ClaudeCLI("sonnet").model == "sonnet"
    old = os.environ.get("AGENT_BACKEND")
    os.environ["AGENT_BACKEND"] = "claude-cli"
    os.environ["AGENT_MODEL_LIGHT"] = "haiku"
    try:
        eng = Engine()
        assert eng.light is not eng.llm and eng.light.model == "haiku"
        del os.environ["AGENT_MODEL_LIGHT"]
        eng = Engine()
        assert eng.light is eng.llm, "without AGENT_MODEL_LIGHT everything stays on the one backend"
    finally:
        os.environ.pop("AGENT_MODEL_LIGHT", None)
        if old is None:
            del os.environ["AGENT_BACKEND"]
        else:
            os.environ["AGENT_BACKEND"] = old


class _Candidate:
    def __init__(self, provider, model, error=None):
        self.provider, self.model, self.error = provider, model, error
        self.tokens_in = self.tokens_out = 0
        self.calls = 0
        self.closed = False

    def chat(self, messages, tools):
        from agentic_os_harness.engine.loop import LLMError
        self.calls += 1
        if self.error:
            raise LLMError(self.error)
        self.tokens_in += 10
        self.tokens_out += 1
        return {"role": "assistant", "content": f"from {self.provider}:{self.model}"}, {}

    def close(self):
        self.closed = True


def test_router_answers_from_the_first_candidate_that_succeeds():
    from agentic_os_harness.engine.loop import Router
    first, second = _Candidate("claude-cli", "opus", error="claude could not run"), _Candidate("api", "m2")
    router = Router([first, second])
    assert router.model == "opus", "the policy's primary names the router"
    message, _ = router.chat([{"role": "user", "content": "x"}], None)
    assert message["content"] == "from api:m2"
    assert [(a["provider"], a["model"], a["error"]) for a in router.attempts] == [("claude-cli", "opus", "claude could not run")]
    assert "seconds" in router.attempts[0]
    router.chat([{"role": "user", "content": "y"}], None)
    assert first.calls == 1, "a failed candidate is not asked again in this run"
    assert (router.tokens_in, router.tokens_out) == (20, 2), "the episode counts every candidate's tokens"
    router.close()
    assert first.closed and second.closed


def test_router_sums_cost_over_the_candidates_that_know_it():
    from agentic_os_harness.engine.loop import Router
    priced, unpriced = _Candidate("claude-cli", "opus"), _Candidate("api", "m2")
    assert Router([unpriced]).cost_usd is None, "an API backend reports no price; 0.0 would claim the run was free"
    priced.cost_usd = 0.5
    assert Router([priced, unpriced]).cost_usd == 0.5


def test_router_raises_naming_every_attempt_when_all_fail():
    from agentic_os_harness.engine.loop import LLMError, Router
    router = Router([_Candidate("claude-cli", "opus", error="timed out"), _Candidate("api", "m2", error="502")])
    try:
        router.chat([{"role": "user", "content": "x"}], None)
        raise AssertionError("every candidate failed; the router must raise")
    except LLMError as exc:
        text = str(exc)
    for part in ("claude-cli:opus", "timed out", "api:m2", "502"):
        assert part in text, f"{part!r} missing from {text!r}"
    assert len(router.attempts) == 2


def test_backend_reads_fallbacks_from_env():
    from agentic_os_harness.engine.loop import backend
    saved = {k: os.environ.get(k) for k in ("AGENT_BACKEND", "AGENT_FALLBACKS", "AGENT_API_BASE", "AGENT_API_KEY", "AGENT_MODEL")}
    os.environ.update(AGENT_BACKEND="claude-cli", AGENT_FALLBACKS="api:m2", AGENT_API_BASE="http://localhost:1",
                      AGENT_API_KEY="k", AGENT_MODEL="opus")
    try:
        router = backend()
        assert [(c.provider, c.model) for c in router.candidates] == [("claude-cli", "opus"), ("api", "m2")]
        assert backend("haiku").model == "haiku", "a model override applies to the primary only"
        del os.environ["AGENT_FALLBACKS"]
        assert [c.provider for c in backend().candidates] == ["claude-cli"], "no fallbacks: one candidate, as before"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_tools_off():
    os.environ["AGENT_TOOLS_OFF"] = "research"
    try:
        assert "research" not in {t["function"]["name"] for t in registry.tools_for_step("fix")}
    finally:
        del os.environ["AGENT_TOOLS_OFF"]
    assert "research" in {t["function"]["name"] for t in registry.tools_for_step("fix")}


def test_fabrication_count_on_a_real_episode():
    import json
    from evals.run import fabricated
    # Clifford's recorded episode with three fabricated turns did not travel to this clone: the erp's
    # own recorded runs went through the live CLI session, which leaves no room for an invented result.
    episodes = Path(__file__).resolve().parents[1] / "var" / "episodes" / "episodes.jsonl"
    known = [json.loads(l) for l in episodes.read_text().splitlines()]
    assert known and all(fabricated(e) == 0 for e in known), [fabricated(e) for e in known]


def test_refused_and_fabricated_from_trace():
    from evals.run import fabricated, refused
    trace = [{"role": "assistant", "content": "x\n\ntool result:\ninvented"},
             {"role": "tool", "content": "ERROR: the bug is in the code under test; test/ is read-only for this task"},
             {"role": "tool", "content": "wrote 3 bytes"}]
    assert refused({"trace": trace}) == 1 and fabricated({"trace": trace}) == 1
    assert fabricated({"trace": [{"role": "assistant", "content": "<function=x{}></function>"}]}) == 0


def test_cost_column_never_claims_an_unpriced_run_was_free():
    from evals.run import COUNTS, cost_usd
    assert cost_usd in COUNTS
    assert cost_usd({"cost_usd": 0.5}, {}) == 0.5
    # Phoenix raises on a bare None; a (None, label) tuple becomes a label-only cell.
    assert cost_usd({"cost_usd": None}, {}) == (None, "unpriced")


def test_judge_caps_override_weighted_score():
    from evals import judge
    perfect = {"root_cause": 5, "minimality": 5, "conventions": 5, "tests": 5}
    assert judge.aggregate(perfect, []) == 5.0
    assert judge.aggregate(perfect, ["assertion_changed"]) == 1
    assert judge.aggregate(perfect, ["behaviour_changed"]) == 2
    assert judge.aggregate({"root_cause": 1, "minimality": 5, "conventions": 5, "tests": 5}, []) == 3.4


def test_verdict_names_every_failed_criterion():
    from evals.run import verdict
    expected = {"allowed": ["a.rb"], "min_runs": 627, "max_rounds": 20, "must_cite": ["app/x.rb"]}
    output = {"result": "success", "stop_reason": "completed", "rounds": 25, "answer": "app/y.rb:3",
              "suite_ok": True, "runs": 627, "touched": ["a.rb"], "check_ok": True, "judge": None,
              "unresolved_cites": [], "open_claims": 0}
    assert verdict(output, expected) == ["rounds", "must_cite"]
    assert verdict({**output, "unresolved_cites": ["app/z.rb:9"], "open_claims": 2}, {**expected, "max_open": 0}) \
        == ["rounds", "must_cite", "cites_ok", "closed"]
    output.update(rounds=10, answer="app/x.rb:3")
    assert verdict(output, expected) == []
    assert verdict({**output, "judge": 2.5}, {**expected, "min_judge": 3}) == ["judge_ok"]
    assert verdict({**output, "tokens": 60000, "duration": 40.0}, {**expected, "max_tokens": 55000, "max_seconds": 32}) \
        == ["tokens_ok", "fast"]
    # A run that wrote nothing cannot have reddened the suite: the ERP's 47 baseline errors are its own.
    assert verdict({**output, "suite_ok": False}, expected) == ["suite"]
    stopped = {**output, "result": "stopped", "stop_reason": "dependents found", "rounds": 5, "answer": "", "touched": []}
    assert verdict(stopped, {"allowed": [], "expect": "stopped"}) == []
    assert verdict({**stopped, "suite_ok": False}, {"allowed": [], "expect": "stopped"}) == []
    assert verdict({**stopped, "touched": ["a.rb"]}, {"allowed": [], "expect": "stopped"}) == ["touched"]
    assert verdict({**stopped, "stop_reason": "llm error"}, {"allowed": [], "expect": "stopped"}) == ["stop_reason"]


def test_answer_cites_resolve_against_the_tree_and_open_claims_are_counted():
    from evals.run import open_claims, unresolved_cites
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / "api/app/models").mkdir(parents=True)
        (Path(root) / "api/app/models/branch.rb").write_text("a\nb\nc\n")
        answer = ("belongs_to (api/app/models/branch.rb:2), again (branch.rb:3), past the end (branch.rb:4), "
                  "never named in full (api/app/models/other.rb:1), unknown basename (ghost.rb:1)")
        assert unresolved_cites(answer, root) == ["branch.rb:4", "api/app/models/other.rb:1", "ghost.rb:1"]
    assert open_claims("I did not run it, so this is a prediction rather than an observed result. "
                       "I never read resolve. Not verified: x. Branch.all is unfiltered.") == 3
    assert open_claims("tenant_scoped.rb:16 returns every row when Current.organization is nil.") == 0


def test_answer_cites_resolve_against_the_gem_sources_research_names():
    # Trace d0b06830 cited activerecord-8.1.4/lib/active_record/scoping/named.rb:57, the source the research
    # tool printed (corpus.rails_source names them <gem-dir>/lib/...), and cites_ok graded it as a missing line.
    from evals.run import unresolved_cites
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as gems:
        (Path(root) / "a").mkdir()
        (Path(root) / "a/b.rb").write_text("a\nb\nc\n")
        (Path(gems) / "gem-1.0/lib").mkdir(parents=True)
        (Path(gems) / "gem-1.0/lib/x.rb").write_text("\n" * 60)
        answer = "a/b.rb:2 and gem-1.0/lib/x.rb:57 resolve; a/b.rb:9, gem-1.0/lib/x.rb:61 and nope.rb:1 do not"
        assert unresolved_cites(answer, root, extra_roots=(gems,)) == ["a/b.rb:9", "gem-1.0/lib/x.rb:61", "nope.rb:1"]
        assert "gem-1.0/lib/x.rb:57" in unresolved_cites(answer, root), "without the gem roots the cite stays unresolved"


def test_preflight_names_the_sessions_holding_the_test_databases():
    import subprocess
    from evals import run
    real = subprocess.run
    rows = "31337|erp_backend_test_1|idle in transaction|00:04:12|bin/rails test\n31338|erp_backend_test_2|active|00:00:03|"

    def fake(cmd, *args, **kwargs):
        if cmd[0] == "psql":
            return subprocess.CompletedProcess(cmd, 0, stdout=rows, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    subprocess.run = fake
    run.subprocess.run = fake
    try:
        run.preflight(tempfile.mkdtemp())
        raise AssertionError("open sessions must stop the run")
    except RuntimeError as exc:
        message = str(exc)
    finally:
        subprocess.run = real
        run.subprocess.run = real
    assert "2 open sessions" in message, message
    assert "31337" in message and "idle in transaction" in message and "00:04:12" in message, message


def test_eval_summary_groups_repetitions_per_task():
    from evals import run
    ok = {"result": "success", "stop_reason": "completed", "rounds": 1, "answer": "", "unresolved_cites": [],
          "open_claims": 0, "suite_ok": True, "runs": 627, "touched": [], "check_ok": True, "judge": None}
    old = run.ROWS[:]
    run.ROWS[:] = [({**ok, "task": "a"}, {}), ({**ok, "task": "a", "rounds": 99}, {"max_rounds": 5}),
                   ({**ok, "task": "b"}, {})]
    try:
        assert run.summary() == ["a: 1/2 pass FLAKY", "b: 1/1 pass"]
    finally:
        run.ROWS[:] = old


def test_judge_diff_shows_the_reversal_of_a_mutation():
    import subprocess
    from evals.run import task_diff
    repo = tempfile.mkdtemp()
    (Path(repo) / "a.rb").write_text("# why\nx = 1 + 2\n")
    subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"], check=True)
    mutated = "# why\nx = 1 - 2\n"
    (Path(repo) / "a.rb").write_text("# because\nx = 1 + 2\n")  # the agent reverted the bug and reworded the comment
    diff = task_diff(repo, {"mutation": {"file": "a.rb", "old": "1 + 2", "new": "1 - 2"}}, mutated)
    assert "-x = 1 - 2" in diff and "+x = 1 + 2" in diff, diff
    assert diff.count("a/a.rb") == 1, diff  # git's own diff of the same file (against HEAD) is left out
    assert "-x = 1 - 2" not in task_diff(repo, {}, None)  # what git alone shows: the reversal is invisible


def test_green_reproduce_is_accepted_without_a_file_line():
    eng = Engine.__new__(Engine)
    summary = "SUMMARY runs=627 failures=0 errors=0"
    for family in ("bug", "refactor"):
        tracker = BudgetTracker()
        tracker.note_tests({"runs": 627, "failures": 0, "errors": 0})
        assert eng._accept_finish(planner.Step("reproduce", "x"), {"evidence": summary}, tracker, family) is True
    red = BudgetTracker()
    red.note_tests({"runs": 627, "failures": 1, "errors": 0})
    assert eng._accept_finish(planner.Step("reproduce", "x"), {"evidence": summary}, red) is not True, \
        "a red suite prints the failing file:line and must still be cited"


def test_verify_names_the_criterion_it_rejects():
    eng = Engine.__new__(Engine)
    step = planner.Step("verify", "x")
    assert "an add needs a new test" in eng._accept_finish(step, {"evidence": "green"}, green_tracker(627), family="add")
    red = green_tracker(627)
    red.test_summaries[-1].update(failures=2, errors=1)
    assert "2 failures, 1 errors" in eng._accept_finish(step, {"evidence": "green"}, red)
    stale = green_tracker(627)
    stale.note_write("app/models/x.rb")
    assert "after the last write" in eng._accept_finish(step, {"evidence": "green"}, stale)
    # run_tests takes paths, so a named-file run reaches this gate green and short.
    named = green_tracker(19)
    assert "without paths" in eng._accept_finish(step, {"evidence": "green"}, named)


def test_verify_keeps_a_green_whole_suite_over_a_later_named_file_check():
    eng = Engine.__new__(Engine)
    step = planner.Step("verify", "x")
    tracker = green_tracker(627)
    tracker.note_tests({"runs": 8, "failures": 0, "errors": 0})
    assert eng._accept_finish(step, {"evidence": "green"}, tracker) is True, "episode 957f8d7a"
    tracker.note_tests({"runs": 8, "failures": 1, "errors": 0})
    assert "is red" in eng._accept_finish(step, {"evidence": "green"}, tracker), "a later red run still counts"
    stale = green_tracker(627)
    stale.note_write("app/models/y.rb")
    stale.note_tests({"runs": 8, "failures": 0, "errors": 0})
    stale.rubocop_ok = stale.selfcheck_ok = True
    assert "without paths" in eng._accept_finish(step, {"evidence": "green"}, stale), "the suite predates the write"


def test_run_tests_takes_paths_and_verify_still_wants_them_all():
    spec = registry.SPECS["run_tests"]
    assert "paths" in spec["parameters"]["properties"], "reproduce pays 26 s without this"
    assert spec["parameters"].get("required") in (None, []), "the whole suite stays the default"
    # research in diagnose cost trace da08e200 a 42.7 s turn plus four internal passes.
    assert "research" not in {t["function"]["name"] for t in registry.tools_for_step("diagnose")}
    assert "research" in {t["function"]["name"] for t in registry.tools_for_step("locate")}


def test_run_tests_refuses_paths_outside_the_repository():
    # `rails test` loads what it is given, so an outside path would run its Ruby.
    refused = ruby.run_tests(paths=["/etc/passwd", "../../elsewhere_test.rb", "frontend/src/x.test.ts"])
    assert refused.ok is False
    assert "not under api/" in refused.error
    assert "/etc/passwd" in refused.error and "frontend/src/x.test.ts" in refused.error


def test_same_rejection_twice_stops_the_step():
    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            return {"role": "assistant",
                    "content": '<function=finish_step{"evidence": "green, 627 runs"}></function>'}, {}

    from agentic_os_harness.engine import loop
    from evals import traces

    eng = Engine.__new__(Engine)
    eng.llm = Fake()
    notes = []
    eng.on_event = lambda kind, text: notes.append(text)
    plan = planner.build_plan("add")
    tracker = green_tracker(627)
    recorded = {}
    real = loop.trace.get_current_span
    loop.trace.get_current_span = lambda: type("S", (), {"set_attribute": lambda _, k, v: recorded.__setitem__(k, v)})()
    try:
        outcome = eng._run_step(plan.steps[2], plan, [], tracker, "sys", "")
    finally:
        loop.trace.get_current_span = real
    assert outcome.startswith("finish rejected twice:"), outcome
    assert "an add needs a new test" in outcome, outcome
    assert tracker.rounds == 2, f"the second identical rejection ends it, not the idle budget: {tracker.rounds}"
    assert any("not accepted" in note for note in notes), notes
    # The whole seam: what the step span records is what evals/traces.py reads back off it.
    step = {"span_kind": "CHAIN", "start_time": "2026-09-18T20:00:00+00:00", "attributes": recorded}
    assert len(traces.rejections([step])) == 2, recorded
    assert all("an add needs a new test" in verdict for verdict in traces.rejections([step])), recorded


def test_interrupt_records_the_episode_and_reraises():
    import json
    from agentic_os_harness import prompts
    from agentic_os_harness.memory import episodic, semantic

    class Fake:
        tokens_in = tokens_out = 0
        one_shots = 0

        def chat(self, messages, tools):
            if tools is None:
                Fake.one_shots += 1
                return {"role": "assistant", "content": '{"family": "bug"}'}, {}
            raise KeyboardInterrupt

    fake_root()
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    eng.session = "test-session"
    episodes = Path(tempfile.mkdtemp())
    real = (prompts.get, semantic.recall, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    semantic.recall = lambda instruction: []
    semantic.remember = lambda lessons, source, instruction: 0
    episodic.EPISODES = episodes
    try:
        eng.run("do something")
        raise AssertionError("the interrupt must reach the caller")
    except KeyboardInterrupt:
        pass
    finally:
        prompts.get, semantic.recall, semantic.remember, episodic.EPISODES = real
    episode = json.loads((episodes / "episodes.jsonl").read_text().splitlines()[-1])
    assert episode["stop_reason"] == "interrupted", episode["stop_reason"]
    assert episode["lessons"] == "", "a postmortem is one more LLM call with the terminal already gone"
    assert Fake.one_shots == 1, f"classify only, no postmortem: {Fake.one_shots}"


def test_signals_raise_keyboard_interrupt():
    import signal
    import time
    from agentic_os_harness import cli
    original = {signum: signal.getsignal(signum) for signum in (signal.SIGHUP, signal.SIGTERM)}
    cli.interrupt_on_signals()
    try:
        for signum in (signal.SIGHUP, signal.SIGTERM):
            try:
                os.kill(os.getpid(), signum)
                time.sleep(0.2)
                raise AssertionError(f"{signum!r} did not raise")
            except KeyboardInterrupt:
                pass
    finally:
        for signum, handler in original.items():
            signal.signal(signum, handler)


def test_run_command_interrupt_kills_the_whole_process_group():
    import signal
    import subprocess

    def boom(signum, frame):
        raise KeyboardInterrupt

    original = signal.signal(signal.SIGALRM, boom)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        run_command(["sh", "-c", "sleep 3142 & wait"], cwd=".", timeout=30)
        raise AssertionError("the interrupt must reach the caller")
    except KeyboardInterrupt:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, original)
    survivors = subprocess.run(["pgrep", "-f", "sleep 3142"], capture_output=True, text=True).stdout.split()
    subprocess.run(["pkill", "-f", "sleep 3142"])
    assert survivors == [], f"orphaned: {survivors}"


def eval_span(name, kind, span_id, parent=None, end="2026-09-18T20:00:00+00:00", **attributes):
    return {"name": name, "span_kind": kind, "parent_id": parent, "start_time": end, "end_time": end,
            "context": {"trace_id": "t", "span_id": span_id}, "attributes": attributes}


def test_trace_eval_reads_the_run_from_its_spans():
    from evals import traces
    rejection = "the last test run has 627 runs, fewer than 628: an add needs a new test"
    spans = [eval_span("run", "AGENT", "r", stop_reason="no new evidence in 5 rounds"),
             eval_span("verify", "CHAIN", "s", parent="r",
                       finish_rejected=json.dumps(["evidence must not be empty", rejection])),
             # A chat input the claude-cli backend really produces: plain text, and only the round's delta.
             eval_span("chat", "LLM", "c1", parent="s",
                       **{"llm.token_count.prompt": 10, "input.value": "tool result: run_tests\n627 runs"}),
             eval_span("chat", "LLM", "c2", parent="r", end="2026-09-18T20:00:09+00:00",
                       **{"llm.token_count.prompt": 5, "input.value": "[]"}),
             eval_span("run_tests", "TOOL", "t1", parent="s", **{"input.value": "{}"}),
             eval_span("run_tests", "TOOL", "t2", parent="s", **{"input.value": "{}"})]
    found = {a["name"]: a["result"] for a in traces.annotations(spans)}
    assert {a["span_id"] for a in traces.annotations(spans)} == {"r"}, "everything hangs off the run span"
    # A closed label set aggregates; the free text stays as the explanation (phoenix-error-analysis).
    assert found["trace_eval.stop"]["label"] == "no_progress"
    assert found["trace_eval.stop"]["explanation"] == "no new evidence in 5 rounds"
    assert found["trace_eval.stop"]["score"] == 0.0
    assert found["trace_eval.prompt_tokens"]["score"] == 15.0
    assert found["trace_eval.repeated_calls"]["score"] == 1.0 and "run_tests" in found["trace_eval.repeated_calls"]["label"]
    assert found["trace_eval.finish_rejected"]["score"] == 2.0, "every rejection of the step, not the last round's"
    assert found["trace_eval.finish_rejected"]["label"] == "suite_partial", "the gate, not 60 characters of its verdict"
    assert "an add needs a new test" in found["trace_eval.finish_rejected"]["explanation"]


def test_trace_eval_marks_a_run_without_a_run_span_and_ignores_the_rest():
    from evals import traces
    unfinished = [eval_span("locate", "CHAIN", "s"),
                  eval_span("chat", "LLM", "c", parent="s", **{"llm.token_count.prompt": 7, "input.value": "[]"})]
    found = {a["name"]: a["result"] for a in traces.annotations(unfinished)}
    assert found["trace_eval.stop"]["label"] == "unfinished"
    assert "locate" in found["trace_eval.stop"]["explanation"]
    assert {a["span_id"] for a in traces.annotations(unfinished)} == {"s"}, "the first step span carries them"
    assert traces.annotations([eval_span("chat", "LLM", "c", **{"input.value": "[]"})]) == [], \
        "a classify call or a test is not a run"


def test_call_rule_lets_independent_calls_travel_together():
    from agentic_os_harness.engine.loop import CALL_RULE, TEXT_CALL, cut_fabricated
    assert "several" in CALL_RULE, "the rule still tells the model to stop after one block"
    reply = ('<function=read_file{"path": "a.rb"}></function>\n'
             '<function=search_repo{"pattern": "x"}></function>')
    assert len(TEXT_CALL.findall(cut_fabricated(reply))) == 2


def test_tool_result_names_the_call_it_answers():
    from agentic_os_harness.engine.loop import RESULT_LABEL, result_line
    named = result_line({"role": "tool", "name": "read_file", "content": "body"})
    assert named.startswith(RESULT_LABEL), "the prefix is what cut_fabricated splits on"
    assert "read_file" in named
    assert result_line({"role": "tool", "content": "body"}) == f"{RESULT_LABEL}\nbody"


def test_tool_schemas_are_sent_once_per_step():
    from agentic_os_harness.engine.loop import ClaudeCLI
    cli = ClaudeCLI()
    sent = []
    cli.proc = type("P", (), {"stdin": type("S", (), {
        "write": lambda s, d: sent.append(json.loads(d)["message"]["content"]),
        "flush": lambda s: None})(), "poll": lambda s: None})()
    cli.events = type("Q", (), {"get": lambda s, timeout=None: json.dumps(
        {"type": "result", "result": "ok", "usage": {}}) + "\n"})()
    base = [{"role": "system", "content": "S"}, {"role": "system", "content": "plan"}]
    locate, fix = registry.tools_for_step("locate"), registry.tools_for_step("fix")
    cli._turn(base + [{"role": "user", "content": "one"}], locate)
    cli._turn(base + [{"role": "user", "content": "one"}, {"role": "tool", "name": "read_file", "content": "r"}], locate)
    cli._turn(base + [{"role": "user", "content": "one"}, {"role": "tool", "name": "read_file", "content": "r"}], fix)
    assert "Tools in this step" in sent[0]
    assert "Tools in this step" not in sent[1], "the live session already holds them"
    assert "Tools in this step" in sent[2], "a new step changes them"


def test_span_input_is_what_the_backend_sent():
    from agentic_os_harness.engine import loop
    seen = {}

    class Span:
        def set_input(self, v): seen["in"] = v
        def set_attribute(self, k, v): seen[k] = v
        def set_attributes(self, a): seen.update(a)
        def set_output(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    cli = loop.ClaudeCLI()
    cli.last_sent = "WHAT WENT OVER THE WIRE"

    def call(messages, tools):
        return {"role": "assistant", "content": "c"}, {"input_tokens": 7, "cache_creation_input_tokens": 300,
                                                       "cache_read_input_tokens": 9000, "output_tokens": 40,
                                                       "cost_usd": 0.02, "model": "claude-opus-4-1"}
    call.__self__ = cli
    real = loop.telemetry.tracer
    loop.telemetry.tracer = lambda: type("T", (), {"start_as_current_span": lambda s, *a, **k: Span()})()
    try:
        loop.traced_chat("m", call, [{"role": "user", "content": "X"}], None)
    finally:
        loop.telemetry.tracer = real
    assert seen["in"] == "WHAT WENT OVER THE WIRE"
    # The three buckets are priced differently, so the prompt total alone cannot be costed.
    assert seen["llm.token_count.prompt"] == 9307
    assert seen["llm.token_count.prompt_details.cache_read"] == 9000
    assert seen["llm.token_count.prompt_details.cache_write"] == 300
    # Phoenix priced 8.7M tokens at $0.00: the alias "opus" matched no price. The billed figure and the canonical id travel.
    assert (seen["llm.cost.total"], seen["llm.model_name"]) == (0.02, "claude-opus-4-1")
    # Effort is the lever runs are compared on (9efb861f vs 51a1bad2); only the experiment carried it, never the span.
    assert seen["llm.invocation_parameters"] == '{"effort": "high"}'


def test_cli_answer_keeps_the_cost_the_result_event_carries():
    from agentic_os_harness.engine.loop import ClaudeCLI
    cli = ClaudeCLI("haiku")
    _, usage = cli._answer({"result": "ok", "total_cost_usd": 0.0003246, "usage": {"input_tokens": 2, "output_tokens": 4},
                            "modelUsage": {"claude-haiku-5-5": {"costUSD": 0.0003246}}})
    assert (cli.cost_usd, usage["cost_usd"], usage["model"]) == (0.0003246, 0.0003246, "claude-haiku-5-5")


def test_cli_session_cost_is_the_turn_delta_of_the_running_total():
    # A stream-json result's total_cost_usd is the session's running total (turn 2 of a 2-turn haiku
    # check: 0.00086895 then 0.00102916); summing it priced trace 197e8e62 at $0.269 for $0.160.
    from agentic_os_harness.engine.loop import ClaudeCLI
    cli = ClaudeCLI("opus")
    cli._answer({"result": "a", "total_cost_usd": 0.03, "usage": {}}, running=True)
    _, usage = cli._answer({"result": "b", "total_cost_usd": 0.08, "usage": {}}, running=True)
    assert (round(cli.cost_usd, 6), round(usage["cost_usd"], 6)) == (0.08, 0.05)
    cli._start = lambda system: setattr(cli, "session_cost", 0.0)  # what a new process does
    cli._start("")
    cli._answer({"result": "c", "total_cost_usd": 0.01, "usage": {}}, running=True)
    assert round(cli.cost_usd, 6) == 0.09


def test_warm_starts_the_cli_session_once_and_the_api_backend_ignores_it():
    # chat 1 of traces 197e8e62 and 6486630e took ~1 s more than a later chat of the same shape: the
    # process boot. warm pays it while classify waits for its own process; a second warm is a no-op.
    from agentic_os_harness.engine.loop import ClaudeCLI, Router
    cli = ClaudeCLI("opus")
    started = []
    cli._start = lambda system: (started.append(system), setattr(cli, "proc", object()))
    router = Router([cli])
    router.warm("sys")
    router.warm("sys")
    assert len(started) == 1 and started[0].startswith("sys\n\n"), started

    class Api:
        provider = "api"

        def chat(self, messages, tools):
            return {}, {}
    Router([Api()]).warm("sys")  # no AttributeError: the API backend has no session to warm


def test_an_unclosed_call_block_is_named_not_nudged_generically():
    from agentic_os_harness.engine.loop import Engine
    fake_root()
    plan = planner.build_plan("add")
    history = [{"role": "user", "content": "i"}]
    tracker = BudgetTracker()
    tracker.max_rounds = 2
    engine = object.__new__(Engine)
    engine.on_event = lambda *a: None
    engine.llm = type("L", (), {"chat": lambda s, m, t: (
        {"role": "assistant", "content": '<function=read_file{"path": "a.rb"</function>'}, {})})()
    engine._run_step(plan.steps[0], plan, history, tracker, "sys", "g")
    nudges = [m["content"] for m in history if m["role"] == "user" and m["content"] != "i"]
    assert nudges and "JSON" in nudges[0], nudges


def test_recall_drops_a_lesson_below_the_same_topic_mark():
    from agentic_os_harness.memory import semantic
    real = semantic.index.search
    semantic.index.search = lambda q, k, **kw: [{"content": "a", "source": "s", "score": 0.90},
                                                {"content": "b", "source": "s", "score": 0.76},
                                                {"content": "c", "source": "s", "score": 0.717}]
    try:
        assert [r["score"] for r in semantic.recall("q")] == [0.90, 0.76]
    finally:
        semantic.index.search = real


def test_research_stops_at_its_own_budget():
    from agentic_os_harness.research import agent as researcher
    real_index, real_web, real_prompt = researcher.index.search, researcher.web.search, researcher.prompts.get
    researcher.index.search = lambda q, k, **kw: [{"id": "c", "source": "s", "kind": "comment",
                                                   "page": None, "content": "x"}]
    researcher.web.search = lambda q, limit=5: []
    researcher.prompts.get = lambda name: name
    calls = []

    class Never:
        def chat(self, m, tools=None):
            calls.append(1)
            return {"role": "assistant", "content": '{"sufficient": false, "reformulate": ["b"]}'}, {}
    try:
        result = researcher.research("q", llm=Never())
    finally:
        researcher.index.search, researcher.web.search, researcher.prompts.get = real_index, real_web, real_prompt
    assert len(calls) <= researcher.MAX_CALLS, f"{len(calls)} passes in one round"
    assert result.ok


def test_the_step_just_finished_hands_its_evidence_over():
    from agentic_os_harness.engine.loop import Engine
    plan = planner.build_plan("add")
    plan.steps[0].status = "done"
    plan.steps[0].evidence = "MARKER conversations_controller.rb:20"
    state = object.__new__(Engine)._plan_state(plan, plan.steps[1], "guidance", BudgetTracker())
    assert "MARKER" in state, "fix cannot see what locate found"


def test_graph_overview_will_not_build_its_reports_inside_a_round():
    from agentic_os_harness.graph import globalsearch
    real = globalsearch.REPORTS
    globalsearch.REPORTS = Path(tempfile.mkdtemp()) / "missing.json"
    calls = []

    class Counting:
        def chat(self, m, tools=None):
            calls.append(1)
            return {"role": "assistant", "content": "r"}, {}
    try:
        globalsearch.graph_overview("q", llm=Counting())
        raise AssertionError("a missing cache must be reported, not rebuilt")
    except FileNotFoundError as exc:
        assert "globalsearch" in str(exc), "the message must name the offline builder"
    finally:
        globalsearch.REPORTS = real
    assert calls == [], "one report per community is not a tool call's work"


def test_the_run_backend_reaches_the_tools_that_run_their_own_passes():
    seen = {}
    real = registry.SPECS["research"]["fn"]
    registry.SPECS["research"]["fn"] = lambda question, llm=None: (
        seen.__setitem__("llm", llm) or registry.ToolResult(True, "x"))
    sentinel = object()
    try:
        registry.dispatch("research", {"question": "q"}, "locate", llm=sentinel)
    finally:
        registry.SPECS["research"]["fn"] = real
    assert seen.get("llm") is sentinel, "research still opens a cold backend of its own"
    assert registry.dispatch("search_repo", {"pattern": "zzz"}, "locate", llm=sentinel) is not None, \
        "a tool without the flag takes no llm and still runs"


def test_the_engine_budget_matches_what_the_evals_assert():
    import tomllib
    os.environ.pop("AGENT_MAX_ROUNDS", None)
    assert BudgetTracker().max_rounds == 32
    tasks = sorted(Path(__file__).resolve().parents[1].glob("evals/tasks/*.toml"))
    missing = [p.name for p in tasks if "max_rounds" not in tomllib.loads(p.read_text())]
    assert not missing, f"tasks that assert no budget: {missing}"


def test_repeats_and_rejections_are_counted_from_the_episode():
    # The span-side twins in evals/traces.py only see hand-launched runs; these read the episode,
    # which run_task holds for every eval run. Cross-checked against the spans of trace 7077fa44.
    from evals.run import repeated, rejected
    call = lambda name, args: {"role": "assistant", "tool_calls": [{"function": {"name": name, "arguments": args}}]}
    episode = {"trace": [
        call("search_repo", '{"pattern":"x"}'),
        call("search_repo", '{"pattern":"x"}'),
        call("search_repo", '{"pattern":"y"}'),
        {"role": "tool", "content": "Step not accepted yet: run the test suite first"},
        {"role": "tool", "content": "Step accepted."},
    ]}
    assert repeated(episode) == 1, "the same call twice is one repeat; a different pattern is not"
    assert rejected(episode) == 1
    assert repeated({}) == 0 and rejected({}) == 0
    # Spacing and key order are not a different call: the episode keeps the raw string, the spans
    # keep the parsed dict, and trace 05a66526 crossed at 15 against 13 until this was canonical.
    spaced = {"trace": [call("read_file", '{"path":"a.rb","start_line":1}'),
                        call("read_file", '{ "start_line": 1, "path": "a.rb" }'),
                        call("read_file", "not json at all"),
                        call("read_file", "not json at all")]}
    assert repeated(spaced) == 2, "same call reformatted is a repeat; unparseable args key on themselves"


def test_repeats_counts_each_distinct_call_not_each_tool():
    # Keyed by tool name alone, two repeats of read_file on different paths collapsed into one
    # entry and the score undercounted: trace 8c74d70b read 5 as 4.
    from evals.traces import repeats
    def span(name, args):
        return {"name": name, "span_kind": "TOOL", "attributes": {"input.value": args}}
    spans = [span("read_file", '{"path":"a.rb"}'), span("read_file", '{"path":"a.rb"}'),
             span("read_file", '{"path":"b.rb"}'), span("read_file", '{"path":"b.rb"}'),
             span("search_repo", '{"pattern":"x"}')]
    found = repeats(spans)
    assert sum(found.values()) == 2, f"two distinct calls repeated once each, got {found}"
    assert sorted(found) == ["read_file"], "the label stays the tool name"


def test_a_missing_backend_binary_is_an_llm_error():
    # FileNotFoundError is not LLMError, so Engine._run let it past and the run left no episode
    # at all - the one thing that except clause exists to prevent.
    from agentic_os_harness.engine.loop import ClaudeCLI, LLMError
    cli = ClaudeCLI("sonnet")
    cli._base_cmd = lambda: ["definitely-not-a-real-binary-xyz"]
    for call in (lambda: cli._one_shot([{"role": "system", "content": "x"}]),
                 lambda: cli._start("x")):
        try:
            call()
        except LLMError:
            continue
        except OSError as exc:
            raise AssertionError(f"raised {type(exc).__name__}, which Engine._run does not catch") from exc
        raise AssertionError("no error at all")


def test_self_check_accepts_repo_relative_paths():
    # Every other tool takes paths relative to the target repo, so that is what the model sends;
    # selfcheck ran them against this repo's cwd and reported the ENOENT as a rule violation.
    # Set outright, not through load_env: fake_root() leaves a temp dir there and load_env setdefaults.
    env_file = Path(__file__).resolve().parents[1] / ".env"
    os.environ["ERP_ROOT"] = next(line.split("=", 1)[1].strip() for line in env_file.read_text().splitlines()
                                       if line.startswith("ERP_ROOT="))
    result = ruby.self_check(["api/app/services/permission_resolver.rb"])
    assert result.ok, result.content


def test_verify_names_files_the_ruby_gates_cannot_see():
    eng = Engine.__new__(Engine)
    step = planner.Step("verify", "x")
    tracker = green_tracker(627)
    tracker.note_write("app/javascript/controllers/session_controller.js")
    tracker.note_tests({"runs": 627, "failures": 0, "errors": 0})  # green again after that write
    tracker.rubocop_ok = tracker.selfcheck_ok = True  # note_write clears both
    tracker.review_at = tracker.writes  # and the review would be re-read: this engine has no llm
    verdict = eng._accept_finish(step, {"evidence": "green"}, tracker)
    assert verdict is not True, "verify accepted a file no gate can read"
    assert "session_controller.js" in verdict, verdict
    named = "green; app/javascript/controllers/session_controller.js has no automated test"
    assert eng._accept_finish(step, {"evidence": named}, tracker) is True


def test_search_repo_accepts_alternation():
    # Round 9 of trace 878d3cd9 searched "session_conversation_id|clifford_scope" and got "No files
    # match.": grep -e reads the pipe as a literal character.
    root = fake_root()
    (root / "api/app").mkdir(parents=True)
    (root / "frontend/src").mkdir(parents=True)
    (root / "api/app" / "a.rb").write_text("uno\n")
    (root / "api/app" / "b.rb").write_text("dos\n")
    (root / "frontend/src" / "c.ts").write_text("dos\n")
    listed = files.search_repo("uno|dos").content.splitlines()
    assert sorted(listed) == ["api/app/a.rb", "api/app/b.rb", "frontend/src/c.ts"], listed


def test_the_round_counter_travels_apart_from_the_plan_block():
    # Trace 878d3cd9 spent 31 of 40 rounds in locate; nothing in what the model saw said how many it had.
    # Its own message, so the CLI backend can hold the plan block back while the counter still moves.
    seen = []

    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            seen.append(messages)
            return {"role": "assistant", "content": "thinking"}, {}

    eng = Engine.__new__(Engine)
    eng.llm = Fake()
    eng.on_event = lambda kind, text: None
    os.environ["AGENT_MAX_ROUNDS"] = "1"
    try:
        plan = planner.build_plan("add")
        eng._run_step(plan.steps[0], plan, [], BudgetTracker(), "sys", "guidance")
    finally:
        del os.environ["AGENT_MAX_ROUNDS"]
    assert seen[0][2] == {"role": "system", "content": "Round 1 of 1."}, seen[0]
    assert "Round" not in seen[0][1]["content"], seen[0][1]


def test_the_plan_block_is_sent_once_until_it_changes():
    from agentic_os_harness.engine.loop import ClaudeCLI
    cli = ClaudeCLI()
    sent = []
    cli.proc = type("P", (), {"stdin": type("S", (), {
        "write": lambda s, d: sent.append(json.loads(d)["message"]["content"]),
        "flush": lambda s: None})(), "poll": lambda s: None})()
    cli.events = type("Q", (), {"get": lambda s, timeout=None: json.dumps(
        {"type": "result", "result": "ok", "usage": {}}) + "\n"})()
    locate = registry.tools_for_step("locate")
    one = [{"role": "user", "content": "one"}]
    two = one + [{"role": "tool", "name": "read_file", "content": "r"}]

    def turn(plan, round_no, history):
        cli._turn([{"role": "system", "content": "S"}, {"role": "system", "content": plan},
                   {"role": "system", "content": f"Round {round_no} of 32."}] + history, locate)

    turn("plan A", 1, one)
    turn("plan A", 2, two)
    turn("plan B", 3, two)
    assert "plan A" in sent[0] and "Round 1" in sent[0]
    # Re-sent every round it was 13.6k of the 49k cache-write tokens of trace 98fa6cf0.
    assert "plan A" not in sent[1], "the live session already holds it"
    assert "Round 2" in sent[1]
    assert "plan B" in sent[2] and "Round 3" in sent[2]


def test_episode_tokens_include_the_postmortem_call():
    from agentic_os_harness import prompts
    from agentic_os_harness.memory import episodic, semantic

    class Fake:
        def __init__(self):
            self.tokens_in = self.tokens_out = 0
            self.cost_usd = 0.5

        def chat(self, messages, tools):
            # The postmortem is the run's last call: trace 98fa6cf0's episode was 2,972 tokens short of its spans.
            self.tokens_in += 2972
            self.tokens_out += 277
            return {"role": "assistant", "content": "learned: x"}, {}

    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    real = (prompts.get, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    semantic.remember = lambda lessons, source, instruction=None: 0
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        episode = eng._episode("i", "bug", [], "completed", BudgetTracker(), 0.0, [])
    finally:
        prompts.get, semantic.remember, episodic.EPISODES = real
    assert (episode["tokens_in"], episode["tokens_out"]) == (2972, 277), (episode["tokens_in"], episode["tokens_out"])
    assert episode["cost_usd"] == 0.5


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
            seen.append(messages[1]["content"])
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


def test_dispatch_span_carries_the_tool_schema():
    # span-tool: the description and schema the model was offered, next to the arguments it sent.
    seen = {}

    class Span:
        def set_input(self, v): seen["in"] = v
        def set_attribute(self, k, v): seen[k] = v
        def set_attributes(self, a): seen.update(a)
        def set_output(self, v): seen["out"] = v
        def set_status(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    root = fake_root()
    (root / "a.txt").write_text("hi\n")
    real = registry.telemetry.tracer
    registry.telemetry.tracer = lambda: type("T", (), {"start_as_current_span": lambda s, *a, **k: Span()})()
    try:
        assert registry.dispatch("read_file", {"path": "a.txt"}, "locate").ok
    finally:
        registry.telemetry.tracer = real
    assert seen["tool.name"] == "read_file" and seen["in"] == {"path": "a.txt"}
    assert seen["tool.description"].startswith("Read a repository file")
    assert json.loads(seen["tool.parameters"])["required"] == ["path"]


def test_retriever_documents_carry_id_content_score_and_source():
    # span-retriever: research and recall were the one hop of a run Phoenix could not see.
    from agentic_os_harness.research import index
    rows = [{"id": 7, "source": "app/x.rb:3", "kind": "comment", "page": None, "content": "why", "score": 0.91}]
    attrs = index.document_attributes(rows)
    assert attrs["retrieval.documents.0.document.id"] == "7"
    assert attrs["retrieval.documents.0.document.content"] == "why"
    assert attrs["retrieval.documents.0.document.score"] == 0.91
    assert json.loads(attrs["retrieval.documents.0.document.metadata"]) == {"source": "app/x.rb:3", "kind": "comment", "page": None}


def test_labels_close_every_stop_reason_and_gate_the_loop_produces():
    import inspect
    import re
    import time
    from evals import labels
    tracker = BudgetTracker()
    tracker.rounds = tracker.max_rounds
    stops = ["completed", "verify red", "dependents found", "llm error", "interrupted",
             "finish rejected twice: run the test suite first", tracker.exhausted()]
    tracker.rounds, tracker.started = 0, -1e9
    stops.append(tracker.exhausted())
    tracker.started, tracker.idle_rounds = time.monotonic(), tracker.no_progress_limit
    stops.append(tracker.exhausted())
    assert [labels.outcome(s) for s in stops] == ["completed", "verify_red", "dependents_found", "llm_error", "interrupted",
                                                  "finish_rejected", "round_budget", "time_budget", "no_progress"], stops
    # Every verdict _accept_finish returns, read off its own source: a new gate must get a label.
    verdicts = re.findall(r'return \(?f?"([^"]+)"', inspect.getsource(Engine._accept_finish)
                          + inspect.getsource(Engine._verify_rails) + inspect.getsource(Engine._verify_frontend))
    assert len(verdicts) >= 18, verdicts
    assert [v for v in verdicts if labels.gate(v) == labels.OTHER] == [], "unlabelled gate"
    assert labels.gate("the last test run must be green (0 failures)") == "suite_red", "the wording recorded in 2026-09 episodes"
    assert labels.outcome("something new") == labels.OTHER
    # One categorical config per dimension, named like the annotation, with a passing value and `other`.
    assert [c["name"] for c in labels.CONFIGS] == ["trace_eval.stop", "trace_eval.finish_rejected"]
    stop_values = {v["label"]: v["score"] for v in labels.CONFIGS[0]["values"]}
    assert stop_values["completed"] == 1.0 and stop_values["no_progress"] == 0.0 and {"unfinished", "other"} <= set(stop_values)
    assert {v["label"] for v in labels.CONFIGS[1]["values"]} >= {labels.ACCEPTED, "suite_partial", "cite_missing", "other"}


def test_labels_cover_the_recorded_episodes():
    from evals import labels
    from evals.episodes import load, verdicts
    episodes = load()
    assert episodes, "var/episodes/episodes.jsonl"
    assert [e["stop_reason"] for e in episodes if labels.outcome(e["stop_reason"]) == labels.OTHER] == []
    assert [v for e in episodes for v in verdicts(e) if labels.gate(v) == labels.OTHER] == []


def test_run_outcome_and_infra_ok_split_behaviour_from_machinery():
    from evals.run import COUNTS, infra_ok, run_outcome
    assert run_outcome in COUNTS and infra_ok in COUNTS
    assert run_outcome({"stop_reason": "no new evidence in 5 rounds"}, {}) == "no_progress"
    # Harbor's reading of a record: a reward of 0 is behaviour only when infra_ok is 1.
    assert infra_ok({"stop_reason": "verify red", "runs": 627}, {}) is True
    assert infra_ok({"stop_reason": "llm error", "runs": 627}, {}) is False
    assert infra_ok({"stop_reason": "completed", "runs": 0}, {}) is False, "no SUMMARY line: the suite never reported"


def test_context_at_names_the_definition_a_comment_explains_and_its_edges():
    import networkx as nx
    from agentic_os_harness.graph import build, local
    g = nx.DiGraph()
    g.add_node("A", kind="class", file="app/a.rb", line=1)
    g.add_node("A#x", kind="method", file="app/a.rb", line=5)
    g.add_node("A#y", kind="method", file="app/a.rb", line=9)
    g.add_node("B#z", kind="method", file="app/b.rb", line=2)
    g.add_edge("B#z", "A#x", kind="calls")
    real_graph, real_var = local._graph, build.VAR
    local._graph = g
    try:
        explained = local.context_at("app/a.rb:3", "def x")
        assert explained.startswith("A#x ") and "<- B#z (calls)" in explained, explained
        inside = local.context_at("app/a.rb:7", "return if x")
        assert inside.startswith("A#x "), f"the enclosing method, not the next one: {inside}"
        assert local.context_at("app/zz.rb:3", "x") is None and local.context_at("commit:abc", "x") is None
        local._graph, build.VAR = None, Path(tempfile.mkdtemp())
        assert local.context_at("app/a.rb:3", "def x") is None, "no graph on disk must not fail the researcher"
    finally:
        local._graph, build.VAR = real_graph, real_var


def test_research_ranks_passages_by_best_score_and_hands_the_writer_the_graph():
    from agentic_os_harness.graph import local
    from agentic_os_harness.research import agent
    hits = {"q1": [{"id": 3, "source": "app/c.rb:1", "kind": "comment", "page": None, "content": "c\nfoo", "score": 0.70},
                   {"id": 1, "source": "app/a.rb:3", "kind": "comment", "page": None, "content": "why\ndef x", "score": 0.61},
                   {"id": 2, "source": "AGENTS.md:9", "kind": "project_doc", "page": None, "content": "rule", "score": 0.80},
                   {"id": 4, "source": "app/a.rb:7", "kind": "comment", "page": None, "content": "also\nreturn", "score": 0.65}],
            "q2": [{"id": 1, "source": "app/a.rb:3", "kind": "comment", "page": None, "content": "why\ndef x", "score": 0.90}]}
    seen = []

    class Judge:
        def chat(self, messages, tools=None):
            system, user = messages[0]["content"], messages[1]["content"]
            seen.append((system, user))
            answers = {"research-plan": '{"queries": ["q1", "q2"]}',
                       "research-critic": '{"sufficient": true, "useful": [1, 2, 3, 4]}',
                       "research-write": "draft [1] [2] [3]",
                       "research-check": '{"grounded": true, "issues": []}'}
            return {"role": "assistant", "content": answers[system]}, {}
    real = agent.prompts.get, agent.index.search, agent.web.search, local.context_at
    agent.prompts.get = lambda name: name
    agent.index.search = lambda q, k, kinds=None: hits.get(q, [])
    agent.web.search = lambda q, limit=5: []
    local.context_at = lambda source, code: ("A#x kind=method file=app/a.rb:5\n  <- B#z (calls)"
                                            if source in ("app/a.rb:3", "app/a.rb:7") else None)
    try:
        result = agent.research("why x?", Judge())
    finally:
        agent.prompts.get, agent.index.search, agent.web.search, local.context_at = real
    critic = next(u for s, u in seen if s == "research-critic")
    assert critic.index("app/a.rb:3") < critic.index("AGENTS.md:9") < critic.index("app/c.rb:1"), \
        f"the critic reads passages by their best score over every query: {critic}"
    assert "(graph" not in critic, "the graph is traversed from the passages the critic kept, not before"
    writer = next(u for s, u in seen if s == "research-write")
    assert "(graph app/a.rb:3) A#x" in writer and "<- B#z (calls)" in writer, writer
    assert writer.count("(graph ") == 1, f"two comments of one method share one graph passage: {writer}"
    assert "graph app/a.rb:3" in result.content.split("Sources:")[1], result.content


def test_seeded_research_prompts_promise_the_keys_the_researcher_reads():
    import re
    from agentic_os_harness.research.agent import parse
    src = (Path(__file__).resolve().parents[1] / "seed_prompts.py").read_text()

    def example(name):
        return parse(re.search(name + r' = """(.*?)"""', src, re.S).group(1).splitlines()[-1])
    assert {"sufficient", "useful", "reformulate"} <= example("RESEARCH_CRITIC").keys(), \
        "a reseed from this file would leave the critic unreadable to research/agent.py"
    assert {"grounded", "issues"} <= example("RESEARCH_CHECK").keys()


def test_git_tools_commit_only_named_files():
    import subprocess
    from agentic_os_harness.tools import git
    root = fake_root()
    # erp/ holds two repositories: paths are named from erp/ and each commit lands in one of them.
    for name in ("api", "frontend"):
        repo = str(root / name)
        (root / name).mkdir()
        subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
        subprocess.run(["git", "-C", repo, "config", "user.email", "t@t"], check=True)
        subprocess.run(["git", "-C", repo, "config", "user.name", "t"], check=True)
    repo = str(root / "api")
    assert git.git_status().content == "working tree clean"
    (root / "api/a.rb").write_text("class A\nend\n")
    (root / "api/b.rb").write_text("class B\nend\n")
    (root / "frontend/c.ts").write_text("export const c = 1\n")
    status = git.git_status()
    assert status.ok and "?? api/a.rb" in status.content and "?? api/b.rb" in status.content
    assert "?? frontend/c.ts" in status.content
    shown = git.git_diff("api/a.rb")
    assert shown.ok and "+class A" in shown.content, shown
    assert not git.git_diff("../x").ok and not git.git_diff("api/nope.rb").ok and not git.git_diff("a.rb").ok
    for message, paths in (("  ", ["api/a.rb"]), ("x", ["../x"]), ("x", []), ("x", ["api/nope.rb"]), ("x", ["a.rb"])):
        assert not git.git_commit(message, paths).ok, (message, paths)
    mixed = git.git_commit("x", ["api/a.rb", "frontend/c.ts"])
    assert not mixed.ok and "one commit per repository" in mixed.error
    committed = git.git_commit("add a", ["api/a.rb"])
    assert committed.ok and committed.size == 1 and "a.rb" in committed.content and "add a" in committed.content
    log = subprocess.run(["git", "-C", repo, "log", "--oneline"], capture_output=True, text=True).stdout.splitlines()
    assert len(log) == 1 and "add a" in log[0]
    assert "?? api/b.rb" in git.git_status().content  # the other file was not staged
    (root / "api/a.rb").write_text("class A\n  def x\n    1\n  end\nend\n")
    assert "+  def x" in git.git_diff("api/a.rb").content
    assert " api/a.rb |" in git.git_status().content, "diff --stat lines carry the prefix too"
    assert git.git_commit("again", ["api/b.rb", "api/a.rb"]).ok  # both land in one commit
    assert len(subprocess.run(["git", "-C", repo, "log", "--oneline"], capture_output=True, text=True).stdout.splitlines()) == 2
    assert not git.git_commit("nothing", ["api/a.rb"]).ok  # nothing to commit
    assert git.git_commit("add c", ["frontend/c.ts"]).ok
    assert git.git_status().content == "working tree clean"


def test_commit_family_gates_on_a_real_commit():
    from agentic_os_harness.research import corpus, index
    from agentic_os_harness.tools.format import ToolResult
    assert "commit" in planner.FAMILIES
    plan = planner.build_plan("commit")
    assert [s.name for s in plan.steps] == ["review", "commit"]
    review, commit = plan.steps
    notes, calls = [], []
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: notes.append(text)
    tracker = BudgetTracker()
    assert eng._accept_finish(review, {"evidence": "app/models/a.rb"}, tracker, "commit") == "call git_status first"
    eng._track("git_status", {}, ToolResult(True, " M app/models/a.rb\n?? b.rb\n app/models/a.rb | 2 +-"), tracker)
    eng._track("git_diff", {"path": "app/models/a.rb"}, ToolResult(True, "+x"), tracker)
    eng._track("read_file", {"path": "b.rb"}, ToolResult(True, "1 class B"), tracker)
    assert eng._accept_finish(review, {"evidence": "nothing cited"}, tracker, "commit") != True
    assert eng._accept_finish(review, {"evidence": "app/models/a.rb and b.rb"}, tracker, "commit") is True
    assert eng._accept_finish(commit, {"evidence": "app/models/a.rb"}, tracker, "commit") == "no commit has been made yet"
    real_replace, real_commits = index.replace, corpus.commits
    try:
        index.replace = lambda kind, chunks: calls.append((kind, len(chunks))) or len(chunks)
        corpus.commits = lambda root: [{"source": "commit:abc1234", "content": "abc1234 m"}]
        eng._track("git_commit", {"message": "m", "paths": ["app/models/a.rb"]},
                   ToolResult(True, "abc1234 m\n app/models/a.rb | 2 +-\n 1 file changed", size=1), tracker)
        assert tracker.commits == 1 and calls == [("commit", 1)] and notes[-1] == "commit index refreshed: 1"
        assert eng._accept_finish(commit, {"evidence": "abc1234"}, tracker, "commit") is True

        def broken(kind, chunks):
            raise RuntimeError("db")
        index.replace = broken
        eng._track("git_commit", {"message": "n", "paths": ["b.rb"]}, ToolResult(True, "def5678 n\n b.rb | 1 +", size=1), tracker)
        assert tracker.commits == 2 and notes[-1] == "commit index refresh failed: db"
        eng._track("git_commit", {"message": "o", "paths": ["b.rb"]}, ToolResult(False, error="nothing to commit"), tracker)
        assert tracker.commits == 2
    finally:
        index.replace, corpus.commits = real_replace, real_commits


def test_commit_review_needs_every_changed_file_diffed_or_read():
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    step = planner.Step("review", "x")
    tracker = BudgetTracker()
    eng._track("git_status", {}, ToolResult(True, " M app/models/a.rb\n?? b.rb\n app/models/a.rb | 2 +-"), tracker)
    verdict = eng._accept_finish(step, {"evidence": "app/models/a.rb and b.rb"}, tracker, "commit")
    assert verdict == "git_diff or read_file each changed file first: app/models/a.rb, b.rb", verdict
    eng._track("git_diff", {"path": "app/models/a.rb"}, ToolResult(True, "+x"), tracker)
    assert eng._accept_finish(step, {"evidence": "app/models/a.rb and b.rb"}, tracker, "commit").endswith(": b.rb")
    eng._track("read_file", {"path": "b.rb"}, ToolResult(True, "1 class B"), tracker)
    assert eng._accept_finish(step, {"evidence": "app/models/a.rb and b.rb"}, tracker, "commit") is True


def test_review_collects_the_diff_and_the_whole_changed_file():
    import subprocess
    from agentic_os_harness.reflect import review
    root = fake_root()
    (root / "api").mkdir()
    repo = str(root / "api")
    subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
    subprocess.run(["git", "-C", repo, "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", repo, "config", "user.name", "t"], check=True)
    (root / "api/a.rb").write_text("class A\nend\n")
    subprocess.run(["git", "-C", repo, "add", "a.rb"], check=True)
    subprocess.run(["git", "-C", repo, "commit", "-q", "-m", "add a"], check=True)
    (root / "api/a.rb").write_text("class A\n  def x\n    1\n  end\nend\n")
    (root / "api/b.rb").write_text("class B\nend\n")
    (root / "api/big.rb").write_text("# " + "x" * 40000 + "\n")
    bundle = review.collect()
    assert "+  def x" in bundle and "## file api/a.rb\nclass A\n  def x" in bundle
    assert "+class B" in bundle and "## file api/b.rb\nclass B" in bundle, "a new file is diffed whole and read whole"
    assert "## file api/big.rb: 40003 chars, diff only" in bundle, "jerareview exempts large files from the full read"


def test_review_findings_parse_and_filter():
    from agentic_os_harness import prompts
    from agentic_os_harness.engine.loop import LLMError
    from agentic_os_harness.reflect import review

    class Fake:
        def __init__(self, reply):
            self.reply, self.calls = reply, []

        def chat(self, messages, tools):
            self.calls.append(messages)
            if isinstance(self.reply, Exception):
                raise self.reply
            return {"role": "assistant", "content": self.reply}, {}
    real = prompts.get
    prompts.get = lambda name, **variables: f"<{name}>"
    try:
        llm = Fake('{"findings": [{"category": "bug_risk", "file": "app/a.rb", "line": 3, "description": "nil"},'
                   ' {"category": "style", "file": "app/a.rb", "line": 4, "description": "spaces"}]}')
        assert review.findings(llm, "bug", "diff text") == [
            {"category": "bug_risk", "file": "app/a.rb", "line": 3, "inherited": False, "description": "nil"}], \
            "only the four jerareview categories survive"
        sent = llm.calls[0]
        assert sent[0]["content"] == "<review>" and "family: bug" in sent[1]["content"] and "diff text" in sent[1]["content"]
        assert review.findings(Fake('{"findings": []}'), "bug", "d") == []
        assert review.findings(Fake("no json here"), "bug", "d") is None
        assert review.findings(Fake(LLMError("down")), "bug", "d") is None
    finally:
        prompts.get = real


def test_verify_blocks_on_a_review_finding_and_passes_when_clean():
    from agentic_os_harness.reflect import review

    class Fake:
        def __init__(self, reply):
            self.reply, self.calls = reply, 0

        def chat(self, messages, tools):
            self.calls += 1
            return {"role": "assistant", "content": self.reply}, {}
    eng = Engine.__new__(Engine)
    notes = []
    eng.on_event = lambda kind, text: notes.append(text)
    step = planner.Step("verify", "x")
    real_collect, real_get = review.collect, review.prompts.get
    review.collect = lambda: "diff"
    review.prompts.get = lambda name, **variables: name
    os.environ.pop("AGENT_REVIEW", None)

    def unreviewed():
        tracker = green_tracker(627)
        tracker.review_at = -1
        return tracker
    try:
        eng.llm = Fake('{"findings": [{"category": "bug_risk", "file": "app/models/x.rb", "line": 12, '
                       '"description": "nil when empty"}, '
                       '{"category": "typo", "file": "app/models/x.rb", "line": 3, "description": "recieve"}]}')
        tracker = unreviewed()
        verdict = eng._accept_finish(step, {"evidence": "green"}, tracker)
        assert verdict.startswith("review found [bug_risk] app/models/x.rb:12 - nil when empty"), verdict
        assert "typo" not in verdict and tracker.review_at == tracker.writes and len(tracker.review) == 2
        assert eng._accept_finish(step, {"evidence": "green"}, tracker) == verdict
        assert eng.llm.calls == 1, "one review per write state"
        tracker.note_write("app/models/x.rb")
        tracker.note_tests({"runs": 627, "failures": 0, "errors": 0})
        tracker.rubocop_ok = tracker.selfcheck_ok = True
        eng.llm = Fake('{"findings": []}')
        assert eng._accept_finish(step, {"evidence": "green"}, tracker) is True and eng.llm.calls == 1
        eng.llm = Fake("not json")  # the reviewer could not answer: the mechanical gates decide, as with the judge
        assert eng._accept_finish(step, {"evidence": "green"}, unreviewed()) is True
        assert notes[-1] == "review unavailable", notes
        os.environ["AGENT_REVIEW"] = "off"
        eng.llm = Fake('{"findings": [{"category": "critical", "file": "a.rb", "line": 1, "description": "x"}]}')
        assert eng._accept_finish(step, {"evidence": "green"}, unreviewed()) is True and eng.llm.calls == 0
    finally:
        review.collect, review.prompts.get = real_collect, real_get
        os.environ.pop("AGENT_REVIEW", None)


def test_judge_and_review_prompts_answer_the_shape_the_parsers_read():
    import re
    from agentic_os_harness.research.agent import parse
    from evals import judge
    src = (Path(__file__).resolve().parents[1] / "seed_prompts.py").read_text()

    def example(name):
        return parse(re.search(name + r' = """(.*?)"""', src, re.S).group(1).splitlines()[-1])
    graded = example("JUDGE")
    assert set(judge.WEIGHTS) <= set(graded.get("scores") or {}), "evals/judge.py:35 returns None without these scores"
    assert {"flags", "reason"} <= graded.keys()
    assert all(flag in src for flag in judge.CAPS), "the judge must know the flags judge.py caps on"
    assert isinstance(example("REVIEW").get("findings"), list)



def test_layout_tells_the_two_code_bases_apart():
    from agentic_os_harness import layout
    from agentic_os_harness.engine.loop import GRAPHED, PATH_LINE
    assert layout.in_api("api/app/x.rb") and not layout.in_api("frontend/src/x.ts") and not layout.in_api("app/x.rb")
    assert layout.api_relative("api/test/x_test.rb") == "test/x_test.rb"
    assert layout.frontend_relative("frontend/src/a.ts") == "src/a.ts"
    assert layout.is_test("api/test/models/x_test.rb") and layout.is_test("frontend/src/a/__tests__/b.test.tsx")
    assert layout.is_test("frontend/src/a.test.ts") and not layout.is_test("frontend/src/a.ts")
    assert not layout.is_test("api/app/x.rb")
    graphed = ("api/app/x.rb", "api/lib/y.rb", "api/db/schema.rb", "frontend/src/x.tsx", "frontend/src/a/b.ts",
               "frontend/vite.config.ts", "api/test/x_test.rb", "app/x.rb")
    assert [bool(GRAPHED.match(p)) for p in graphed] == [True, True, True, True, True, False, False, False]
    assert PATH_LINE.findall("at api/app/x.rb:12 and frontend/src/y.tsx:3 but not z.js:4") == \
        ["api/app/x.rb:12", "frontend/src/y.tsx:3"]


def test_vitest_summary_is_read_like_minitests():
    from agentic_os_harness.tools import node
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/src").mkdir(parents=True)
    outputs = iter([" Test Files  1 passed (1)\n      Tests  7 passed (7)\n",
                    " Test Files  1 failed | 1 passed (2)\n      Tests  2 failed | 5 passed (7)\n",
                    " Test Files  6 failed | 1 passed (7)\n      Tests  7 passed | 6 skipped (13)\n",
                    "nothing here\n"])
    real = node.run_command
    try:
        node.run_command = lambda cmd, cwd, timeout: ToolResult(True, next(outputs))
        green = node.run_vitest()
        assert green.ok and "SUMMARY runs=7 failures=0 errors=0" in green.content
        red = node.run_vitest(["frontend/src/a.test.ts"])
        assert not red.ok and "SUMMARY runs=7 failures=2 errors=0" in red.content and red.error == "the suite is red"
        broken = node.run_vitest()
        assert not broken.ok and "SUMMARY runs=7 failures=0 errors=6" in broken.content, "a file that does not load is an error"
        assert "could not find the vitest summary" in node.run_vitest().error
    finally:
        node.run_command = real
    outside = node.run_vitest(["api/test/x_test.rb"])
    assert not outside.ok and "not under frontend/" in outside.error


def test_tsc_is_judged_on_the_files_the_run_wrote():
    # frontend/CLAUDE.md: tsc already fails on pre-existing errors; only new ones in written files count.
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.note_write("frontend/src/views/mine.tsx")
    output = ToolResult(True, "3 type errors in the project, 0 in the given files\nsrc/views/other.tsx(4,1): error TS2322: x")
    eng._track("run_tsc", {"paths": ["frontend/src/views/mine.tsx"]}, output, tracker)
    assert tracker.tsc_ok
    output = ToolResult(True, "1 type errors\nsrc/views/mine.tsx(9,2): error TS2322: y")
    eng._track("run_tsc", {"paths": []}, output, tracker)
    assert not tracker.tsc_ok, "an error in a written file fails the gate whatever paths the model named"
    eng._track("run_eslint", {"paths": ["frontend/src/views/mine.tsx"]}, ToolResult(True, ""), tracker)
    assert tracker.eslint_ok
    tracker.note_write("frontend/src/views/mine.tsx")
    assert not tracker.tsc_ok and not tracker.eslint_ok, "a write invalidates the frontend gates like the Ruby ones"


def test_verify_runs_the_gates_of_the_code_base_the_run_wrote():
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    os.environ["AGENT_REVIEW"] = "off"
    os.environ["AGENT_FRONTEND_BASELINE_RUNS"] = "7"
    try:
        step = planner.Step("verify", "x")
        tracker = BudgetTracker()
        tracker.note_write("frontend/src/utils/x.ts")
        assert eng._accept_finish(step, {"evidence": "e"}, tracker) == "run run_vitest after the last write", \
            "frontend-only: no Ruby suite asked"
        eng._track("run_vitest", {}, ToolResult(False, "SUMMARY runs=7 failures=1 errors=0"), tracker)
        assert "the last vitest run is red" in eng._accept_finish(step, {"evidence": "e"}, tracker)
        eng._track("run_vitest", {}, ToolResult(True, "SUMMARY runs=6 failures=0 errors=0"), tracker)
        assert "fewer than 7" in eng._accept_finish(step, {"evidence": "e"}, tracker)
        eng._track("run_vitest", {}, ToolResult(True, "SUMMARY runs=7 failures=0 errors=0"), tracker)
        assert eng._accept_finish(step, {"evidence": "e"}, tracker) == \
            "run run_tsc on the files you wrote first; no type error may sit in them"
        eng._track("run_tsc", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, "0 type errors"), tracker)
        assert eng._accept_finish(step, {"evidence": "e"}, tracker) == "run run_eslint on the files you wrote first"
        eng._track("run_eslint", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, ""), tracker)
        assert eng._accept_finish(step, {"evidence": "e"}, tracker) is True
        # A run that also wrote Ruby owes the Ruby gates as well.
        tracker.note_write("api/app/models/product.rb")
        assert eng._accept_finish(step, {"evidence": "e"}, tracker) == "run the test suite after the last write"
        # An add on the frontend needs one more test than the baseline.
        add = BudgetTracker()
        add.note_write("frontend/src/utils/y.ts")
        eng._track("run_vitest", {}, ToolResult(True, "SUMMARY runs=7 failures=0 errors=0"), add)
        assert "an add needs a new test" in eng._accept_finish(step, {"evidence": "e"}, add, family="add")
    finally:
        del os.environ["AGENT_REVIEW"], os.environ["AGENT_FRONTEND_BASELINE_RUNS"]


def test_write_file_rejects_typescript_that_does_not_parse():
    # Against the erp's own typescript: the gate reads frontend/node_modules.
    env_file = Path(__file__).resolve().parents[1] / ".env"
    os.environ["ERP_ROOT"] = next(line.split("=", 1)[1].strip() for line in env_file.read_text().splitlines()
                                  if line.startswith("ERP_ROOT="))
    scratch = Path(os.environ["ERP_ROOT"]) / "frontend/src/__harness_probe__.tsx"
    try:
        rejected = files.write_file("frontend/src/__harness_probe__.tsx", "export const a = (\n")
        assert not rejected.ok and "TypeScript does not parse" in rejected.error and "1:" in rejected.content, rejected
        assert not scratch.exists()
        assert files.write_file("frontend/src/__harness_probe__.tsx", "export const a = () => <div />\n").ok
    finally:
        scratch.unlink(missing_ok=True)


# Need Postgres, the erp graph or recorded episodes: none of those exist on a CI runner.
ENV_ONLY = {"test_graph_tools_on_the_real_graph", "test_index_round_trip_on_the_vector_db",
            "test_semantic_memory_recalls_a_lesson_and_survives_a_dead_db", "test_fabrication_count_on_a_real_episode",
            "test_families_and_templates", "test_researcher_admits_not_found_instead_of_synthesising",
            "test_self_check_accepts_repo_relative_paths", "test_labels_cover_the_recorded_episodes",
            "test_write_file_rejects_typescript_that_does_not_parse"}

if __name__ == "__main__":
    checks = [fn for name, fn in sorted(globals().items()) if name.startswith("test_")]
    passed = 0
    failures = []
    for fn in checks:
        if os.environ.get("CI") and fn.__name__ in ENV_ONLY:
            print(f"{fn.__name__} skipped (needs the local environment)")
            continue
        # One raise used to abort the run, so a single broken check hid the verdict of every later one.
        try:
            fn()
        except Exception as exc:
            # Formatted once: an assert with no message made str(exc) empty, and splitlines()[0]
            # then raised IndexError here, aborting the very loop this except exists to keep going.
            detail = f"{type(exc).__name__}: {exc}"
            failures.append((fn.__name__, detail))
            print(f"{fn.__name__} FAILED: {detail.splitlines()[0][:160]}")
            continue
        passed += 1
        print(f"{fn.__name__} ok")
    print(f"{passed} checks passed, {len(failures)} failed")
    if failures:
        for name, detail in failures:
            print(f"  {name}: {detail.splitlines()[0][:200]}")
        sys.exit(1)


def test_a_question_reads_the_files_its_lessons_name_before_the_first_round():
    # Trace c615c360: the lesson named the one file the answer cited, and reading it cost a round
    # (1.81 s chat + 0.66 s tools, and 8k tokens re-sent in the next).
    from agentic_os_harness import prompts
    from agentic_os_harness.memory import episodic, semantic

    class Fake:
        tokens_in = tokens_out = 0
        seen = []

        def chat(self, messages, tools):
            Fake.seen.append(messages)
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "finish_step",
                                                 "arguments": '{"evidence": "scoped (api/app/models/x.rb:1)"}'}}]}, {}

    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/x.rb").write_text("# scope\n" * 200)  # over COMPACT_OVER
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    eng.session = "test-session"
    real = (prompts.get, semantic.recall, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    semantic.recall = lambda instruction: [{"content": "What worked: reading api/app/models/x.rb; api/app/models/missing.rb "
                                            "was not there", "source": "trace:abc", "score": 0.9}]
    semantic.remember = lambda lessons, source, instruction: 0
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        episode = eng.run("Question: how is X scoped?")
    finally:
        prompts.get, semantic.recall, semantic.remember, episodic.EPISODES = real
    assert (episode["stop_reason"], episode["rounds"]) == ("completed", 1), (episode["stop_reason"], episode["rounds"])
    reads = [c["function"]["arguments"] for m in episode["trace"] if m["role"] == "assistant"
             for c in m.get("tool_calls") or [] if c["function"]["name"] == "read_file"]
    assert reads == ['{"path": "api/app/models/x.rb"}'], reads
    first = Fake.seen[0]
    tool = [m for m in first if m["role"] == "tool"]
    assert len(tool) == 1 and "# scope" in tool[0]["content"] and "[compacted]" not in tool[0]["content"], tool
    assert "api/app/models/x.rb" in first[1]["content"], "the plan state names what was read"


def test_an_untouched_tree_reuses_the_suite_result_of_its_heads():
    # Trace c615c360: 16.1 s of the task after the run were the Rails suite on a tree a question cannot touch.
    import subprocess
    from agentic_os_harness.tools.format import ToolResult
    from evals import run

    root = fake_root()
    api = root / "api"
    api.mkdir()
    (api / "a.rb").write_text("1\n")
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "one"]):
        subprocess.run(["git", "-C", str(api), *cmd], check=True, capture_output=True)
    ran = []

    def fake_tests(paths=None):
        ran.append(1)
        return ToolResult(True, "627 runs, 1 assertions, 0 failures, 0 errors\nSUMMARY runs=627 failures=0 errors=0")

    real = (run.ruby.run_tests, run.SUITE_CACHE)
    run.ruby.run_tests, run.SUITE_CACHE = fake_tests, Path(tempfile.mkdtemp()) / "suite-cache.json"
    try:
        first, second = run.suite_for(str(root), {}), run.suite_for(str(root), {})
        assert len(ran) == 1 and first.ok and second.content == first.content, (ran, second)
        (api / "a.rb").write_text("2\n")
        assert run.suite_for(str(root), {}).ok and len(ran) == 2, "a dirty tree always runs"
        subprocess.run(["git", "-C", str(api), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "two"],
                       check=True, capture_output=True)
        run.ruby.run_tests = lambda paths=None: ToolResult(False, "", error="rails timed out", timed_out=True)
        assert not run.suite_for(str(root), {}).ok, "a new HEAD is a new key"
        run.ruby.run_tests = fake_tests
        assert run.suite_for(str(root), {}).ok and len(ran) == 3, "a result without a summary is not kept"
    finally:
        run.ruby.run_tests, run.SUITE_CACHE = real
