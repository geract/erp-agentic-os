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


def test_read_file_window_is_300_lines_and_names_every_remaining_window():
    # Trace 619dbe42: a 750-line component took five successive 100-line rounds, each re-reading the
    # whole 120k context; the trailer names every window left so the next reply can ask for them all.
    root = fake_root()
    (root / "a.txt").write_text("\n".join(f"l{i}" for i in range(1, 1001)))
    result = files.read_file("a.txt")
    numbered = [line for line in result.content.splitlines() if "\t" in line]
    assert len(numbered) == 300 and numbered[0].split("\t")[0].strip() == "1"
    assert "continues: 700 more lines" in result.content and "start_line=301, 601, 901" in result.content
    tail = files.read_file("a.txt", start_line=901)
    assert len([line for line in tail.content.splitlines() if "\t" in line]) == 100 and "continues" not in tail.content


def test_read_file_returns_a_file_that_fits_two_windows_whole():
    root = fake_root()
    (root / "b.txt").write_text("\n".join(f"l{i}" for i in range(1, 601)))
    result = files.read_file("b.txt")
    assert len([line for line in result.content.splitlines() if "\t" in line]) == 600
    assert "continues" not in result.content
    (root / "c.txt").write_text("\n".join(f"l{i}" for i in range(1, 602)))
    longer = files.read_file("c.txt")
    assert len([line for line in longer.content.splitlines() if "\t" in line]) == 300
    assert "start_line=301, 601" in longer.content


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
    assert [s.name for s in plan.steps] == ["reproduce", "diagnose", "fix", "verify"]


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


def test_compact_returns_a_view_and_keeps_history():
    history = [{"role": "tool", "name": "run_tests", "content": "SUMMARY line\n" + "x" * 2000}]
    # Rounds, not messages: an assistant message opens a round, and the last KEEP_ROUNDS stay whole.
    history += [{"role": "assistant", "content": "s"}] * (working.KEEP_ROUNDS + 1)
    view = working.compact(history)
    assert view[0]["content"].startswith("[compacted] run_tests: SUMMARY line")
    assert history[0]["content"].startswith("SUMMARY line\nxxx")
    history = [{"role": "assistant", "content": "s"}] * 3
    history.append({"role": "tool", "content": "DIAGNOSE out\n" + "y" * 2000})
    history.append({"role": "user", "content": "next step"})
    assert working.compact(history)[3]["content"].startswith("DIAGNOSE out"), "recent window is kept"
    view = working.compact(history, boundary=4)
    assert view[3]["content"].startswith("[compacted] tool: DIAGNOSE out"), "a finished step compacts even when recent"
    assert history[3]["content"].startswith("DIAGNOSE out")


def test_compact_keeps_three_rounds_whole_and_names_what_it_compacts():
    # Trace 4487a572: 93 calls in 11 rounds, so 16 messages were two rounds; files read in round 10 were
    # compacted to a nameless first code line when round 11 wrote the answer, which made no claim about them.
    def round_(n, reads):
        out = [{"role": "assistant", "content": f"round {n}", "tool_calls": [{}] * reads}]
        out += [{"role": "tool", "name": "read_file", "subject": f"api/app/models/m{n}_{i}.rb",
                 "content": "\n".join(f"{k + 1:5d}\tcode line {k}" for k in range(100)) + "\n(file continues: 40 more lines)"}
                for i in range(reads)]
        return out
    history = round_(1, 8) + round_(2, 8) + round_(3, 8) + round_(4, 8)
    view = working.compact(history)
    assert all(not m["content"].startswith("[compacted]") for m in view[9:]), "the last three rounds are untouched"
    compacted = view[1]["content"]
    assert compacted.startswith("[compacted] read_file api/app/models/m1_0.rb lines 1-100"), compacted
    assert "re-read" in compacted
    # A compacted search keeps its whole listing (that is the result) and a graph answer its paths.
    long = {"role": "tool", "name": "graph_query", "subject": "ProductVariant",
            "content": "ProductVariant kind=model file=api/app/models/product_variant.rb:3\n"
                       + "\n".join(f"  <- Line{i} (belongs_to) api/app/models/line{i}.rb:{i}" for i in range(80))}
    text = working.summary(long)
    assert text.startswith("[compacted] graph_query ProductVariant: ProductVariant kind=model")
    assert "api/app/models/line7.rb:7" in text and "api/app/models/line38.rb:38" in text
    assert "api/app/models/line40.rb:40" not in text, "forty paths (the node's own and 39 neighbours), then the model re-queries"
    listing = {"role": "tool", "name": "search_repo", "subject": "price", "content": "api/app/models/a.rb\n" * 300}
    assert working.summary(listing).count("api/app/models/a.rb") == 300, "a listing is kept whole"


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


def shaped(cite: str) -> str:
    """Evidence in the shape the plan step and verify print for the user (gates._report_shape)."""
    return f"**Goal:** g\n**Prior art:** none\n1. {cite} - the change - the proof\nDiscarded: none"


class fake_suites:
    """What the harness's own reproduce step runs: run_tests and run_vitest replaced by canned results."""
    def __init__(self, rails=None, vitest=None):
        from agentic_os_harness.tools import node
        from agentic_os_harness.tools.format import ToolResult
        self.rails = rails or ToolResult(True, "627 runs, 1 assertions, 0 failures, 0 errors\n"
                                               "SUMMARY runs=627 failures=0 errors=0")
        self.vitest = vitest or ToolResult(False, error=node.NO_VITEST)

    def __enter__(self):
        self.real = (registry.SPECS["run_tests"]["fn"], registry.SPECS["run_vitest"]["fn"])
        registry.SPECS["run_tests"]["fn"] = lambda paths=None: self.rails
        registry.SPECS["run_vitest"]["fn"] = lambda paths=None: self.vitest
        return self

    def __exit__(self, *exc):
        registry.SPECS["run_tests"]["fn"], registry.SPECS["run_vitest"]["fn"] = self.real


def green_tracker(runs):
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    tracker.note_tests({"runs": runs, "failures": 0, "errors": 0})
    tracker.rubocop_ok = tracker.selfcheck_ok = True
    tracker.review, tracker.review_at = [], tracker.writes  # reviewed clean already: these engines have no llm to call
    return tracker


def test_replan_returns_to_fix_twice_then_stops():
    from agentic_os_harness.engine import replan
    plan = planner.build_plan("bug")
    verify = plan.steps[-1]
    fix = next(s for s in plan.steps if s.name == "fix")
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    tracker.note_tests({"runs": 627, "failures": 1, "errors": 0})
    verify.status = "failed"
    assert replan.replan(plan, verify, tracker, "verify red") == "fix"
    assert verify.status == "pending" and "replan 1" in fix.evidence
    eng = Engine.__new__(Engine)
    assert eng._accept_finish(fix, {"evidence": "app/models/x.rb"}, tracker) is not True, "fix must write again"
    tracker.note_write("app/models/x.rb")
    assert eng._accept_finish(fix, {"evidence": "app/models/x.rb"}, tracker) is True
    assert replan.replan(plan, verify, tracker, "verify red") == "fix"
    assert replan.replan(plan, verify, tracker, "verify red") is None
    assert replan.replan(plan, plan.steps[1], tracker, "no new evidence") is None


def test_hypothesis_appears_after_two_replans():
    eng = Engine.__new__(Engine)
    plan = planner.build_plan("bug")
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    assert "Hypothesis:" not in eng._plan_state(plan, plan.steps[3], tracker)
    tracker.replans["verify"] = 2
    state = eng._plan_state(plan, plan.steps[3], tracker)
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
    import networkx as nx
    from agentic_os_harness.graph import local
    g = nx.DiGraph()
    g.add_edge("StockManagerService#adjust", "StockManagerService#calculate_weighted_average", kind="calls")
    real_graph, local._graph = local._graph, g
    try:
        refused = files.remove_method("app/thing.rb", "StockManagerService#calculate_weighted_average")
        assert not refused.ok and "dependents" in refused.error
        removed = files.remove_method("app/thing.rb", "Thing#drop_me")
    finally:
        local._graph = real_graph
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
    # Three corpus passes, no synthesis: the question itself, then the planner's queries, then the reformulation.
    assert calls == ["how are TikTok ads billed?", "q1", "q2", "q3"], calls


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
        first = [{"role": "system", "content": "S"}, {"role": "system", "content": "G"}, {"role": "system", "content": "plan A"},
                 {"role": "user", "content": "do the task"}]
        message, _ = cli.chat(first, tools)
        assert "finish_step" in message["content"]
        second = [{"role": "system", "content": "S"}, {"role": "system", "content": "G"}, {"role": "system", "content": "plan B"},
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
        if cmd[0].endswith("psql"):  # psql_bin() may return a full path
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


def test_answer_is_the_last_done_step_not_a_skipped_one():
    # Trace ba903f44: diagnose closed with no_change, fix and verify were skipped with empty evidence,
    # and must_cite read the empty verify as the answer.
    from evals.run import answer_of
    steps = [{"name": "reproduce", "status": "done", "evidence": "red"},
             {"name": "diagnose", "status": "done", "evidence": "api/app/models/product.rb:32 has no recent scope"},
             {"name": "fix", "status": "skipped", "evidence": ""}, {"name": "verify", "status": "skipped", "evidence": ""}]
    assert answer_of({"steps": steps}) == "api/app/models/product.rb:32 has no recent scope"
    assert answer_of({"steps": []}) == ""


def test_written_lists_the_files_the_model_edited_or_created():
    from evals.run import written
    trace = [{"role": "assistant", "tool_calls": [
                 {"function": {"name": "edit_file", "arguments": '{"path": "a.rb", "old": "1", "new": "2"}'}},
                 {"function": {"name": "read_file", "arguments": '{"path": "b.rb"}'}},
                 {"function": {"name": "write_file", "arguments": '{"path": "c.rb", "content": ""}'}},
                 {"function": {"name": "edit_file", "arguments": "{not json"}},
                 {"function": {"name": "edit_file", "arguments": '{"path": "a.rb", "old": "2", "new": "3"}'}}]},
             {"role": "tool", "content": "ok"}]
    assert written({"trace": trace}) == ["a.rb", "c.rb"]


def test_expect_no_change_wants_a_success_that_wrote_nothing_and_a_mutation_wants_a_write():
    from evals.run import verdict, wrote
    ok = {"result": "success", "stop_reason": "completed", "rounds": 1, "answer": "app/x.rb:3", "unresolved_cites": [],
          "open_claims": 0, "suite_ok": False, "runs": 54, "touched": [], "check_ok": True, "judge": None, "written": []}
    assert verdict(ok, {"allowed": [], "expect": "no_change", "must_cite": ["app/x.rb"]}) == []
    assert verdict({**ok, "written": ["app/x.rb"]}, {"allowed": [], "expect": "no_change"}) == ["wrote"]
    assert verdict({**ok, "result": "stopped"}, {"allowed": [], "expect": "no_change"}) == ["result"]
    # A no-op on a mutation task used to fail `suite` because the mutated file counted as touched; now `wrote` says it.
    assert wrote({**ok, "mutated": True}, {}) is False
    assert wrote({**ok, "mutated": True, "written": ["app/x.rb"]}, {}) is True
    assert wrote(ok, {}) is True, "a row recorded before the column existed requires nothing"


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


def test_reproduce_is_run_by_the_harness_without_a_chat():
    # Trace 0d3684f7: three rounds and a 2,370-character finish_step to run two suites and copy their summary.
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    events = []
    eng.on_event = lambda kind, text: events.append(f"[{kind}] {text}")
    for family in ("bug", "refactor"):
        plan = planner.build_plan(family)
        assert plan.steps[0].name == "reproduce" and plan.steps[0].auto, family
        history, tracker = [], BudgetTracker()
        with fake_suites():
            assert eng._run_auto(plan.steps[0], history, tracker) == "done"
        assert plan.steps[0].status == "done" and tracker.test_summaries[-1]["runs"] == 627
        assert "rails: SUMMARY runs=627 failures=0 errors=0" in plan.steps[0].evidence
        assert "vitest is not installed" in plan.steps[0].evidence, "a suite that does not exist is said, not demanded"
        assert [m["name"] for m in history if m["role"] == "tool"] == ["run_tests", "run_vitest"], "diagnose reads the output"
    assert any(e.startswith("[tool] run_tests ok=True") for e in events) and "[step] <- reproduce done" in events, events
    red = ToolResult(False, "Failure:\nProductTest#test_x [test/models/product_test.rb:9]:\nExpected 1\n"
                     "SUMMARY runs=627 failures=1 errors=0", error="the suite is red")
    plan, tracker = planner.build_plan("bug"), BudgetTracker()
    with fake_suites(rails=red):
        assert eng._run_auto(plan.steps[0], [], tracker) == "done"
    assert "first failure: Failure: ProductTest#test_x [test/models/product_test.rb:9]" in plan.steps[0].evidence
    assert "test/models/product_test.rb:9" in tracker.seen_paths, "the failing file:line is citable in diagnose"


def test_run_tests_takes_paths_and_verify_still_wants_them_all():
    spec = registry.SPECS["run_tests"]
    assert "paths" in spec["parameters"]["properties"], "reproduce pays 26 s without this"
    assert spec["parameters"].get("required") in (None, []), "the whole suite stays the default"
    # research is back in diagnose (2026-11-04): a root cause can rest on a convention the repository does
    # not state; search_corpus is the one-hop version for a comment or commit locate already saw.
    for step in ("locate", "diagnose"):
        offered = {t["function"]["name"] for t in registry.tools_for_step(step)}
        assert {"research", "search_corpus"} <= offered, (step, offered)
    assert "search_corpus" in {t["function"]["name"] for t in registry.tools_for_step("fix")}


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
        with fake_suites():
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
    base = [{"role": "system", "content": "S"}, {"role": "system", "content": "guidance"}, {"role": "system", "content": "plan"}]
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
    _, usage = cli._answer({"result": "ok", "total_cost_usd": 0.0003246,
                            "usage": {"input_tokens": 2, "output_tokens": 4, "cache_read_input_tokens": 10,
                                      "cache_creation_input_tokens": 3},
                            "modelUsage": {"claude-haiku-5-5": {"costUSD": 0.0003246}}})
    assert (cli.cost_usd, usage["cost_usd"], usage["model"]) == (0.0003246, 0.0003246, "claude-haiku-5-5")
    # Trace 619dbe42 printed "tokens 1072880": 895,978 of those were cache reads at a tenth of the price.
    assert (cli.tokens_in, cli.tokens_cached) == (15, 10)


def test_cli_result_line_splits_new_from_cached_tokens_and_prints_the_cost():
    from agentic_os_harness.cli import result_line
    episode = {"result": "success", "stop_reason": "completed", "rounds": 12, "duration": 145.2,
               "tokens_in": 1072880, "tokens_cached": 895978, "tokens_out": 18434, "cost_usd": 1.9376718}
    assert result_line(episode) == ("result: success (completed) after 12 rounds, 145.2s, "
                                    "tokens 176902 new + 895978 cached, out 18434, $1.94")
    unpriced = {**episode, "cost_usd": None, "tokens_cached": 0}
    assert result_line(unpriced).endswith("tokens 1072880 new + 0 cached, out 18434, $?")


def test_cli_closing_lines_pair_the_trace_with_the_result():
    # The trace note printed above the answer and the result below it: run e21bf786 had 36 lines between
    # them, and the report that joined them again was retyped by whoever read the log.
    from agentic_os_harness.cli import closing_lines
    episode = {"trace_id": "763c5a014be995f5969ba75027af42fe", "result": "success", "stop_reason": "completed",
               "rounds": 7, "duration": 79.7, "tokens_in": 688504, "tokens_cached": 562309, "tokens_out": 10857,
               "cost_usd": 1.31}
    assert closing_lines(episode) == (
        "[note] episode recorded, trace 763c5a014be995f5969ba75027af42fe\n"
        "result: success (completed) after 7 rounds, 79.7s, tokens 126195 new + 562309 cached, out 10857, $1.31")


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


def test_cli_render_answer_prints_the_models_markdown_with_linked_cites():
    # Trace 2ab51d7e: split into claims and tabled per file, an explanation came out as a file index
    # (93 claims in 17 broken tables). The answer is the model's Markdown: the harness links its cites
    # and keeps its line breaks (printed with bare newlines, run 45f7691c was one paragraph).
    from agentic_os_harness import cli
    x = "api/app/models/x.rb"
    episode = {"steps": [{"name": "locate", "notes": "api/app/models/z.rb: only lists columns", "evidence":
                          "A receipt reaches a product through its lines (api/app/models/x.rb:8-10).\n"
                          "\n"
                          "## What saving does\n"
                          "1. It creates the line `api/app/models/x.rb:40`, then :44 raises.\n"
                          "2. Already a link: [x.rb:50](api/app/models/x.rb#L50).\n"
                          "```ruby\n"
                          "receipt.lines.create!  # api/app/models/x.rb:40\n"
                          "```"}]}
    # The notes are the gate's, not the reader's; the harness's own count sits above the text and the
    # Files/Rollback/Verify/Unchecked lines below it (jerabot's shape; trace 0d3684f7 had neither).
    assert cli.render_answer(episode).splitlines() == [
        "Evidence: 0 files read · 0 written · graph calls 0 · gates: none run",
        "",
        f"A receipt reaches a product through its lines ([x.rb:8-10]({x}#L8-L10)).  ",
        "",
        "## What saving does  ",
        f"1. It creates the line [x.rb:40]({x}#L40), then [x.rb:44]({x}#L44) raises.  ",
        f"2. Already a link: [x.rb:50]({x}#L50).  ",
        "```ruby",
        "receipt.lines.create!  # api/app/models/x.rb:40",
        "```",
        "",
        "**Files:** none",
        "",
        "**Rollback:** nothing written",
        "",
        "**Verify:** no gate ran",
        "",
        "**Unchecked:** none",
    ]
    # Only the last finished step is the answer: printed one under the other as "## reproduce … ## verify",
    # trace 0d3684f7 opened with 47 unrelated suite errors and said the fix twice.
    two = {"steps": [{"name": "reproduce", "status": "done", "evidence": "SUMMARY runs=3"},
                     {"name": "fix", "status": "done", "evidence": "wrote it"},
                     {"name": "verify", "status": "done", "evidence": "**Goal:** x\n1. api/app/models/x.rb:4 - y - tsc ok"}],
           "result": "success", "written": ["api/app/models/x.rb"], "files_read": ["api/app/models/x.rb", "api/app/models/z.rb"],
           "graph_calls": 4, "gates": {"run_tests": "SUMMARY runs=627 failures=0 errors=0", "run_rubocop": "ok"}}
    root = fake_root()
    (root / "api/.git").mkdir(parents=True)  # the Rollback line names the repository the written file sits in
    lines = cli.render_answer(two).splitlines()
    assert lines[0] == ("Evidence: 2 files read · 1 written · graph calls 4 · gates: "
                        "run_tests SUMMARY runs=627 failures=0 errors=0; run_rubocop ok")
    assert "## verify" not in lines and "wrote it" not in lines and "SUMMARY runs=3" not in lines
    # The plan / report shape reads as sections: run 6f26f9ac printed Goal, Prior art, five steps and Discarded
    # as one block of "**Goal:** …  " lines. Each label is a heading with air around it; the steps are spaced.
    assert lines[2:9] == ["## Goal", "", "x  ", "", "## Steps", "", "1. [x.rb:4](api/app/models/x.rb#L4) - y - tsc ok  "]
    assert lines[-7] == "**Files:** written: api/app/models/x.rb · read: api/app/models/z.rb"
    assert lines[-5] == f"**Rollback:** `git -C {root.resolve()}/api checkout -- app/models/x.rb`", lines[-5]
    only = {**two, "files_read": ["api/app/models/x.rb"], "created": ["api/app/models/x.rb"]}
    assert "**Files:** written: api/app/models/x.rb" in cli.render_answer(only), "run e7adf0ab printed '…x.tsnone'"
    assert "**Rollback:** `rm api/app/models/x.rb`" in cli.render_answer(only), "a created file is deleted, not checked out"
    assert lines[-3] == "**Verify:** run_tests: SUMMARY runs=627 failures=0 errors=0; run_rubocop: ok"
    assert lines[-1] == "**Unchecked:** none" and lines[-2] == lines[-4] == lines[-6] == lines[-8] == ""
    planned = {**two, "result": "planned", "stop_reason": "awaiting approval", "trace_id": "0d3684f705973428", "written": [],
               "gates": {}, "steps": two["steps"][:1] + [{"name": "diagnose", "status": "done", "evidence": "**Goal:** p"},
                                                          {"name": "fix", "status": "pending", "evidence": ""}]}
    lines = cli.render_answer(planned).splitlines()
    assert lines[2:5] == ["## Goal", "", "p  "] and "**Rollback:** nothing written yet" in lines
    assert lines[-1] == "**Unchecked:** nothing built yet: approve with --resume 0d3684f7", lines[-1]
    # Both spellings of Discarded the models wrote (4dff51e8 inline after the label, 6f26f9ac as bullets below it);
    # a plan's "Prior art" and the Discarded bullets keep their text, and a paragraph between steps stays one.
    shaped = {**planned, "steps": planned["steps"][:1] + [{"name": "diagnose", "status": "done", "evidence":
              "**Goal:** g\n**Prior art:** none\n1. a\n2. b\nno suite ran.\n**Discarded:**\n- c\nDiscarded: d; e"}]}
    assert cli.render_answer(shaped).splitlines()[2:-8] == [
        "## Goal", "", "g  ", "", "## Prior art", "", "none  ", "", "## Steps", "", "1. a  ", "", "2. b  ", "no suite ran.  ",
        "", "## Discarded", "", "- c  ", "", "## Discarded", "", "d; e  "]


def test_cli_render_answer_resolves_short_cites_against_the_files_the_run_read():
    # Trace 03895bd5: the model shortened its cites (":17", "ProductList.tsx:157"). A link needs the
    # file the run read; a name the run never saw, or a ":NN" with no file on its line, gets none.
    from agentic_os_harness import cli
    read = ("frontend/src/views/products/ProductList.tsx", "api/app/models/package_item.rb",
            "frontend/src/views/products/ProductForm/components/PackageItemsCard.tsx")
    episode = {"steps": [{"name": "locate", "evidence":
                          "The price lives on the variant (api/app/models/product_variant.rb:8-10, :17).\n"
                          "- The list shows the first variant's price (ProductList.tsx:157-160).\n"
                          "- The form adds IEPS (PackageItemsCard.tsx:83) and Unknown.tsx:9 does not.\n"
                          "- Totals (PackageItemsCard.tsx:202, 514-520) cover PackageItemsCard.tsx:83, 2 rows.\n"
                          "Later line: :12 names no file."}],
               "trace": [{"role": "assistant", "tool_calls": [
                   {"function": {"name": "read_file", "arguments": json.dumps({"path": path})}} for path in read]}]}
    variant = "api/app/models/product_variant.rb"
    card = "frontend/src/views/products/ProductForm/components/PackageItemsCard.tsx"
    assert cli.render_answer(episode).splitlines()[2:-8] == [
        f"The price lives on the variant ([product_variant.rb:8-10]({variant}#L8-L10), "
        f"[product_variant.rb:17]({variant}#L17)).  ",
        "- The list shows the first variant's price "
        "([ProductList.tsx:157-160](frontend/src/views/products/ProductList.tsx#L157-L160)).  ",
        f"- The form adds IEPS ([PackageItemsCard.tsx:83]({card}#L83)) and Unknown.tsx:9 does not.  ",
        # Trace f10e206a: "(receive_goods.rb:156-162, 323-349)" left its second span unlinked, seven times.
        f"- Totals ([PackageItemsCard.tsx:202]({card}#L202), [PackageItemsCard.tsx:514-520]({card}#L514-L520)) "
        f"cover [PackageItemsCard.tsx:83]({card}#L83), 2 rows.  ",
        "Later line: :12 names no file.  ",
    ]
    assert cli.render_answer(episode).splitlines()[0] == "Evidence: 3 files read · 0 written · graph calls 0 · gates: none run"


def test_the_question_prompt_and_finish_step_agree_on_notes():
    # The reader gets the explanation and the gate gets the dismissed files. A reseed that sent them
    # back into the evidence, or a schema without the field the prompt names, undoes trace 2ab51d7e's fix.
    import re
    src = (Path(__file__).resolve().parents[1] / "seed_prompts.py").read_text()
    question = " ".join(re.search(r'"question": """(.*?)"""', src, re.S).group(1).split())
    parameters = registry.FINISH_STEP["function"]["parameters"]
    assert "notes" in parameters["properties"] and parameters["required"] == ["evidence"]
    assert "notes" in question and "language of the question" in question and "no headings" not in question
    # "says nothing about what you did not read" was read as "claims nothing": run e21bf786 closed its
    # answer with a "## Lo que no se leyó" section.
    assert "no section, sentence or caveat about what you did not read, run or check" in question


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
    state = object.__new__(Engine)._plan_state(plan, plan.steps[1], BudgetTracker())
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


def test_graph_overview_runs_on_the_light_backend_and_research_on_the_main_one():
    # Span 22:13:52 of trace 619dbe42: graph_overview was one fresh opus process with all 93 community
    # reports, 39,232 tokens and $0.350 of a $1.94 run, for an eight-sentence answer.
    eng = Engine.__new__(Engine)
    eng.llm, eng.light = object(), object()
    assert eng._backend_for("graph_overview") is eng.light
    assert eng._backend_for("research") is eng.llm, "the researcher and its critic keep the main model"


def test_graph_overview_sends_only_the_communities_near_the_question():
    from agentic_os_harness.graph import globalsearch
    reports = [{"id": 0, "size": 3, "members": ["PosOrder", "PosOrderLine"], "members_hash": "a", "report": "pos tickets"},
               {"id": 1, "size": 3, "members": ["Invoice", "InvoiceLine"], "members_hash": "b", "report": "cfdi invoices"},
               {"id": 2, "size": 3, "members": ["Warehouse"], "members_hash": "c", "report": "stock moves"}]
    vectors = {"pos": [1.0, 0.0], "invoice": [0.0, 1.0]}

    def fake_embed(texts):
        return [vectors["pos"] if "pos" in t.lower() else vectors["invoice"] if "invoice" in t.lower() else [0.5, 0.5]
                for t in texts]
    sent = []

    class Capturing:
        def chat(self, messages, tools=None):
            sent.append(messages[-1]["content"])
            return {"role": "assistant", "content": "overview"}, {}
    real = (globalsearch.REPORTS, globalsearch.index.embed, globalsearch.stale_reports, globalsearch.OVERVIEW_K)
    globalsearch.REPORTS = Path(tempfile.mkdtemp()) / "communities.json"
    globalsearch.REPORTS.write_text(json.dumps(reports))
    globalsearch.index.embed, globalsearch.stale_reports, globalsearch.OVERVIEW_K = fake_embed, lambda graph=None: False, 2
    try:
        result = globalsearch.graph_overview("how does the POS price a ticket?", llm=Capturing())
    finally:
        globalsearch.REPORTS, globalsearch.index.embed, globalsearch.stale_reports, globalsearch.OVERVIEW_K = real
    assert result.ok and len(sent) == 1
    body = sent[0]
    assert body.index("community 0") < body.index("community 2") and "community 1" not in body, body


def test_reports_rebuild_only_the_communities_whose_members_changed():
    import networkx as nx
    from agentic_os_harness.graph import globalsearch
    calls = []

    class Counting:
        def chat(self, messages, tools=None):
            calls.append(messages[-1]["content"])
            return {"role": "assistant", "content": "report"}, {}
    groups = [["A", "B"], ["C", "D"]]
    real = (globalsearch.REPORTS, globalsearch.communities, globalsearch.members_text)
    globalsearch.REPORTS = Path(tempfile.mkdtemp()) / "communities.json"
    globalsearch.REPORTS.write_text(json.dumps([{"id": 7, "size": 2, "members": ["A", "B"],
                                                 "members_hash": globalsearch.members_hash(["A", "B"]), "report": "kept"}]))
    globalsearch.communities, globalsearch.members_text = lambda graph: groups, lambda graph, members: ",".join(members)
    try:
        assert globalsearch.stale_reports(nx.DiGraph()), "a community without a report is stale"
        built = globalsearch.reports(Counting(), nx.DiGraph(), build_missing=True)
        assert calls == ["C,D"], "only the new community is summarised"
        assert [(r["id"], r["report"]) for r in built] == [(0, "kept"), (1, "report")], built
        assert not globalsearch.stale_reports(nx.DiGraph())
        again = globalsearch.reports(Counting(), nx.DiGraph(), build_missing=True)
        assert calls == ["C,D"] and again == built, "nothing changed: no call"
        globalsearch.reports(Counting(), nx.DiGraph(), force=True)
        assert calls == ["C,D", "A,B", "C,D"], "--force rewrites every report"
    finally:
        globalsearch.REPORTS, globalsearch.communities, globalsearch.members_text = real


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
    assert seen[0][3] == {"role": "system", "content": "Round 1 of 1."}, seen[0]
    assert "Round" not in seen[0][2]["content"], seen[0][2]
    # The guidance never changes in a run; apart from the status it is sent once (trace 0d3684f7: four times).
    assert seen[0][1] == {"role": "system", "content": "guidance"} and "guidance" not in seen[0][2]["content"], seen[0]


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
        cli._turn([{"role": "system", "content": "S"}, {"role": "system", "content": "guidance"},
                   {"role": "system", "content": plan}, {"role": "system", "content": f"Round {round_no} of 32."}] + history,
                  locate)

    turn("plan A", 1, one)
    turn("plan A", 2, two)
    turn("plan B", 3, two)
    assert "plan A" in sent[0] and "Round 1" in sent[0]
    # Re-sent every round it was 13.6k of the 49k cache-write tokens of trace 98fa6cf0.
    assert "plan A" not in sent[1], "the live session already holds it"
    assert "Round 2" in sent[1]
    assert "plan B" in sent[2] and "Round 3" in sent[2]
    assert "guidance" in sent[0] and "guidance" not in sent[1] and "guidance" not in sent[2], "sent once, apart from the status"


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
    assert episode["tokens_cached"] == 0, "a backend without cache buckets counts as uncached"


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
            # The question itself ("why x?") finds nothing: the first critic sends the researcher to its planned queries.
            first = sum(1 for s, _ in seen if s == "research-critic") == 1
            answers = {"research-plan": '{"queries": ["q1", "q2"]}',
                       "research-critic": '{"sufficient": false}' if first else '{"sufficient": true, "useful": [1, 2, 3, 4]}',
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
    critic = [u for s, u in seen if s == "research-critic"][-1]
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
    (root / "api/coverage.json").write_text("{}\n")  # changed by run_tests, not by the run: never reviewed
    bundle = review.collect(["api/a.rb", "api/b.rb", "api/big.rb"])
    assert "coverage.json" not in bundle, "the bundle is the run's writes, not git's changed files (trace 0d3684f7)"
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
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/vitest").write_text("")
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
            "test_write_file_rejects_typescript_that_does_not_parse",
            "test_graph_tools_list_every_edge_with_its_file_and_no_cap",
            "test_the_real_graph_has_no_ruby_calls_into_the_frontend_and_sees_pricing_callbacks"}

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
    (root / "api/app/models/y.rb").write_text("# y\n" * 900)
    (root / "frontend/src/locales/lang").mkdir(parents=True)
    (root / "frontend/src/locales/lang/en.json").write_text("{}\n" * 900)
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    eng.session = "test-session"
    real = (prompts.get, semantic.recall, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    # Trace 619dbe42: lesson 4487a572 said en.json "was read only through line 100" and cited jsonApi.ts:676-681;
    # the seeder read en.json 1-100 again and jsonApi.ts 1-100. A cited line seeds its window; locales are
    # never seeded, as the coverage gate never demands them.
    semantic.recall = lambda instruction: [
        {"content": "What worked: reading api/app/models/x.rb; api/app/models/missing.rb was not there",
         "source": "trace:abc", "score": 0.9},
        {"content": "What failed: frontend/src/locales/lang/en.json was read only through line 100; the key sits at "
                    "api/app/models/y.rb:650-660", "source": "trace:def", "score": 0.8}]
    semantic.remember = lambda lessons, source, instruction: 0
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        episode = eng.run("Question: how is X scoped?")
    finally:
        prompts.get, semantic.recall, semantic.remember, episodic.EPISODES = real
    assert (episode["stop_reason"], episode["rounds"]) == ("completed", 1), (episode["stop_reason"], episode["rounds"])
    reads = [c["function"]["arguments"] for m in episode["trace"] if m["role"] == "assistant"
             for c in m.get("tool_calls") or [] if c["function"]["name"] == "read_file"]
    assert reads == ['{"path": "api/app/models/x.rb"}', '{"path": "api/app/models/y.rb", "start_line": 650}'], reads
    first = Fake.seen[0]
    tool = [m for m in first if m["role"] == "tool"]
    assert len(tool) == 2 and "# scope" in tool[0]["content"] and "[compacted]" not in tool[0]["content"], tool
    assert tool[1]["content"].startswith("  650\t# y"), tool[1]["content"][:40]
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


def test_search_repo_results_are_tracked_as_surfaced_code_files():
    # Run 409cf53b: search_repo listed purchase_order_line.rb and invoice_line.rb, nothing recorded
    # that the answer never read them.
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    listing = "\n".join(["api/app/models/a.rb", "api/lib/b.rb", "api/test/models/a_test.rb", "api/db/schema.rb",
                         "frontend/src/locales/lang/es.json", "frontend/src/views/X.tsx",
                         "(3 more files matched - narrow the pattern)"])
    eng._track("search_repo", {"pattern": "price"}, ToolResult(True, listing), tracker)
    assert tracker.surfaced == {"api/app/models/a.rb", "api/lib/b.rb", "frontend/src/views/X.tsx"}
    eng._track("search_repo", {"pattern": "x"}, ToolResult(True, "No files match."), tracker)
    assert "No files match." not in tracker.surfaced


def test_locate_and_diagnose_are_refused_once_for_surfaced_files_left_unread():
    # The same shape as the review gate (loop._accept_finish: "git_diff or read_file each changed file
    # first"), for every family: the search named the files, the step read something else.
    eng = Engine.__new__(Engine)
    for family in ("question", "bug", "add"):
        tracker = BudgetTracker()
        tracker.note_read("api/app/models/b.rb")
        tracker.surfaced = {"api/app/models/a.rb", "api/app/models/b.rb"}
        evidence = {"evidence": shaped("api/app/models/b.rb:3 b does x")}
        for name in ("locate", "diagnose"):
            step = planner.Step(name, "x")
            first = eng._accept_finish(step, evidence, tracker, family=family)
            assert first is not True and "api/app/models/a.rb" in first and "api/app/models/b.rb" not in first, (family, first)
            assert eng._accept_finish(step, evidence, tracker, family=family) is True, "the nudge is given once per step"
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/b.rb")
    tracker.surfaced = {"api/app/models/a.rb"}
    named = {"evidence": "b does x (api/app/models/b.rb:3); api/app/models/a.rb only lists columns"}
    assert eng._accept_finish(planner.Step("locate", "x"), named, tracker, family="bug") is True
    fix = eng._accept_finish(planner.Step("fix", "x"), {"evidence": "api/app/models/b.rb:3"}, tracker, family="bug")
    assert "search_repo listed" not in str(fix)
    # Trace 2ab51d7e: dismissed in the evidence, the owed files filled 45 of the answer's 167 lines.
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/b.rb")
    tracker.surfaced = {"api/app/models/a.rb"}
    noted = {"evidence": "b does x (api/app/models/b.rb:3)", "notes": "api/app/models/a.rb: only lists columns"}
    assert eng._accept_finish(planner.Step("locate", "x"), noted, tracker, family="question") is True


def resumable_engine():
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

    def restore():
        prompts.get, semantic.recall, semantic.remember, episodic.EPISODES = real
    return eng, restore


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


def test_cli_resume_of_a_completed_episode_without_a_new_instruction_says_so():
    from agentic_os_harness import cli
    from agentic_os_harness.memory import episodic
    import pytest
    done = {"trace_id": "cd25c683448606ae38368230de07dbd8", "instruction": "Question: where is the price?",
            "family": "question", "steps": [{"name": "locate", "goal": "g", "status": "done", "evidence": "e"}]}
    real = (sys.argv, episodic.load)
    sys.argv, episodic.load = ["agentic-os-harness", "--resume", "cd25c683"], lambda trace: done
    try:
        with pytest.raises(SystemExit) as stop:
            cli.main()
    finally:
        sys.argv, episodic.load = real
    assert "already completed" in str(stop.value) and "cd25c683" in str(stop.value), stop.value


# --- 2026-11-04: the graph and the corpus in every family, not only delete ------------------------------


def test_every_locate_goal_starts_from_the_graph():
    # 18 recorded question episodes: 393 tool calls, 11 to the graph, because the goal said "search and read".
    for family in ("bug", "add", "refactor", "question"):
        # A bug locates inside diagnose since 2026-11-06 (trace fcbf202c).
        locate = next(s for s in planner.build_plan(family).steps if s.name == ("diagnose" if family == "bug" else "locate"))
        for tool in ("graph_query", "graph_schema", "search_repo"):
            assert tool in locate.goal, (family, tool, locate.goal)
    assert "search_corpus" in planner.build_plan("question").steps[0].goal
    assert "graph_impact" in next(s for s in planner.build_plan("bug").steps if s.name == "diagnose").goal


def test_graph_tools_list_every_edge_with_its_file_and_no_cap():
    from agentic_os_harness.graph import local
    shown = local.graph_query("ProductVariant").content
    assert "(50 more" not in shown and "narrow the query" not in shown
    assert "<- PosOrderLine (belongs_to) api/app/models/pos_order_line.rb:" in shown, shown[:600]
    impact = local.graph_impact("ProductVariant").content
    assert 10 < int(impact.split()[0]) < 75, impact.splitlines()[0]
    assert "PosOrderLine api/app/models/pos_order_line.rb:" in impact, "each dependent carries its file:line"
    assert "Account " not in impact and "BankStatement " not in impact, "no dependence through two associations"
    column = local.graph_impact("column:product_variants.price_cents").content
    assert "ProductVariant#calculate_prices" in column and "Account " not in column
    schema = local.graph_schema("product_variants").content
    assert "backed by:" in schema and "ProductVariant api/app/models/product_variant.rb:" in schema
    assert "ProductVariant#calculate_prices" in schema, "the methods that read or write the columns"


def test_graph_query_surfaces_its_neighbours_like_search_repo():
    # The gate that made search_repo's files owed (loop._accept_finish) now owes the graph's neighbours too:
    # graph_query is the discovery, read_file the verification, and nothing mandates a ritual graph call.
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    eng._track("graph_query", {"name": "ProductVariant"}, local_result(
        "ProductVariant kind=model file=api/app/models/product_variant.rb:3\n"
        "  -> table:product_variants (backed_by)\n"
        "  -> ApplicationRecord (inherits) api/app/models/application_record.rb:1\n"
        "  -> BinStock (has_many) api/app/models/bin_stock.rb:3\n"
        "  <- PosOrderLine (belongs_to) api/app/models/pos_order_line.rb:3\n"
        "  <- api/test/models/x_test.rb (calls) api/test/models/x_test.rb:9\n"
        "  <- frontend/src/views/pos/PosTerminal.tsx#PosTerminal (calls) frontend/src/views/pos/PosTerminal.tsx:12\n"
        "  <- frontend/src/locales/lang/es.json (imports) frontend/src/locales/lang/es.json:1"), tracker)
    assert tracker.surfaced == {"api/app/models/product_variant.rb", "api/app/models/pos_order_line.rb",
                                "frontend/src/views/pos/PosTerminal.tsx"}, "the node and its dependents, not what it depends on"
    assert "api/app/models/pos_order_line.rb:3" in tracker.seen_paths and tracker.graph_calls == 1
    assert "api/app/models/bin_stock.rb:3" in tracker.seen_paths, "a -> neighbour is still citable"
    eng._track("graph_impact", {"name": "ProductVariant"}, local_result(
        "2 dependents of ProductVariant:\nA api/app/models/a.rb:1\nB api/app/models/b.rb:2"), tracker)
    assert "api/app/models/a.rb" not in tracker.surfaced, "transitive impact is citable, not owed"
    assert "api/app/models/a.rb:1" in tracker.seen_paths and tracker.graph_calls == 2
    step = planner.Step("locate", "x")
    tracker.note_read("api/app/models/product_variant.rb")
    verdict = eng._accept_finish(step, {"evidence": "api/app/models/product_variant.rb:3"}, tracker, family="question")
    assert verdict.startswith("search_repo or the graph listed files"), verdict
    assert "pos_order_line.rb" in verdict and "PosTerminal.tsx" in verdict
    from evals import labels
    assert labels.gate(verdict) == "surfaced_not_read"


def test_assemble_keeps_ruby_and_typescript_names_apart_and_sees_callbacks_and_columns():
    from agentic_os_harness.graph import build
    source = {"tables": [{"kind": "table", "name": "things"},
                         {"kind": "column", "table": "things", "name": "price_cents", "type": "integer"},
                         {"kind": "column", "table": "things", "name": "tax_rate", "type": "decimal"}],
              "permissions": [],
              "files": {}}
    rb, ts = "api/app/models/thing.rb", "frontend/src/utils/map.ts"

    def call(from_, name, bare, file, line):
        return {"kind": "call", "from": from_, "name": name, "receiver": None, "bare": bare, "file": file, "line": line}
    source["files"][rb] = [
        {"kind": "class", "name": "Thing", "superclass": "ApplicationRecord", "file": rb, "line": 1},
        {"kind": "dsl", "owner": "Thing", "call": "before_validation", "args": ["calculate"], "options": {"if": "dirty?"},
         "file": rb, "line": 2},
        {"kind": "dsl", "owner": "Thing", "call": "validate", "args": ["limits"], "options": {}, "file": rb, "line": 3},
        {"kind": "method", "name": "Thing#calculate", "owner": "Thing", "file": rb, "line": 4},
        {"kind": "method", "name": "Thing#dirty?", "owner": "Thing", "file": rb, "line": 8},
        {"kind": "method", "name": "Thing#limits", "owner": "Thing", "file": rb, "line": 9},
        # price is money-rails' reader of price_cents; price= its writer (a write wins over a read of the
        # same column); tax_rate a plain column.
        call("Thing#calculate", "price=", True, rb, 5),
        call("Thing#calculate", "price", True, rb, 6),
        call("Thing#calculate", "tax_rate", True, rb, 7),
        # `items.map { }` on a dynamic receiver: the only `map` in the repo is a frontend symbol.
        call("Thing#calculate", "map", False, rb, 7),
    ]
    source["files"][ts] = [
        {"kind": "file", "file": ts},
        {"kind": "ts_symbol", "name": f"{ts}#map", "file": ts, "line": 1, "exported": True},
        {"kind": "ts_symbol", "name": f"{ts}#use", "file": ts, "line": 5, "exported": True},
        # a TS call still resolves by unique name inside the frontend.
        {"kind": "call", "from": f"{ts}#use", "name": "map", "receiver": None, "file": ts, "line": 6},
    ]
    graph, _ = build.assemble(source)
    assert graph.has_edge("Thing", "Thing#calculate") and graph.edges["Thing", "Thing#calculate"]["kind"] == "calls"
    assert graph.has_edge("Thing", "Thing#dirty?"), "the if: option names a method the callback calls"
    assert graph.has_edge("Thing", "Thing#limits"), "validate :a_method"
    assert graph.edges["Thing#calculate", "column:things.price_cents"]["kind"] == "writes"
    assert graph.edges["Thing#calculate", "column:things.tax_rate"]["kind"] == "reads"
    assert not graph.has_edge("Thing#calculate", f"{ts}#map"), "Ruby .map is not the frontend's map"
    assert graph.has_edge(f"{ts}#use", f"{ts}#map")
    assert "Thing#calculate" in build.impact(graph, "column:things.price_cents")
    assert "Thing" in build.impact(graph, "column:things.price_cents"), "through the callback the model depends on it"


def test_the_real_graph_has_no_ruby_calls_into_the_frontend_and_sees_pricing_callbacks():
    from agentic_os_harness.graph import local
    g = local.graph()
    crossed = [(u, v) for u, v, d in g.edges(data=True) if d["kind"] == "calls"
               and not u.startswith("frontend/") and v.startswith("frontend/")]
    assert crossed == [], crossed[:5]
    assert g.has_edge("ProductVariant", "ProductVariant#calculate_prices")
    assert g.edges["ProductVariant#calculate_prices", "column:product_variants.price_cents"]["kind"] == "writes"
    assert "ProductVariant#calculate_prices" in local.graph_impact("column:product_variants.cost_price_cents").content


def test_stale_graph_is_refreshed_at_run_start():
    import time
    from agentic_os_harness.graph import build
    root = Path(tempfile.mkdtemp())
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/db").mkdir()
    (root / "api/db/schema.rb").write_text('ActiveRecord::Schema[8.0].define(version: 1) do\n'
                                           '  create_table "things", force: :cascade do |t|\n    t.string "name"\n  end\nend\n')
    (root / "api/db/seeds.rb").write_text("permission_data = []\n")
    (root / "api/app/models/thing.rb").write_text("class Thing < ApplicationRecord\n  def shout\n    name.upcase\n  end\nend\n")
    real_var = build.VAR
    build.VAR = Path(tempfile.mkdtemp())
    try:
        everything = {"api/db/schema.rb", "api/db/seeds.rb", "api/app/models/thing.rb"}
        assert set(build.stale(str(root))) == everything, "no graph: everything"
        assert len(build.refresh_stale(str(root))) == 3
        assert build.stale(str(root)) == [] and build.refresh_stale(str(root)) == []
        time.sleep(0.01)
        (root / "api/app/models/other.rb").write_text("class Other\n  def loud\n    Thing.new.shout\n  end\nend\n")
        (root / "api/app/models/thing.rb").write_text("class Thing < ApplicationRecord\n  def shout\n    name\n  end\nend\n")
        assert set(build.stale(str(root))) == {"api/app/models/other.rb", "api/app/models/thing.rb"}
        assert set(build.refresh_stale(str(root))) == {"api/app/models/other.rb", "api/app/models/thing.rb"}
        assert build.load().has_edge("Other#loud", "Thing#shout")
        (root / "api/app/models/other.rb").unlink()
        assert build.stale(str(root)) == ["api/app/models/other.rb"], "a deleted file is stale until dropped"
        build.refresh_stale(str(root))
        assert "Other" not in build.load() and build.stale(str(root)) == []
        notes = []
        eng = Engine.__new__(Engine)
        eng.on_event = lambda kind, text: notes.append(text)
        saved = os.environ.get("ERP_ROOT")
        os.environ["ERP_ROOT"] = str(root)
        try:
            assert eng._refresh_stale_graph() == "graph current"
            (root / "api/app/models/thing.rb").write_text("class Thing < ApplicationRecord\nend\n")
            time.sleep(0.01)
            assert eng._refresh_stale_graph() == "graph refreshed for 1 changed files"
            os.environ["ERP_ROOT"] = str(root / "nowhere")
            assert eng._refresh_stale_graph().startswith("graph not refreshed:"), "a broken graph never ends the run"
        finally:
            os.environ["ERP_ROOT"] = saved
    finally:
        build.VAR = real_var


def test_community_reports_say_when_they_predate_the_graph():
    import networkx as nx
    from agentic_os_harness.graph import globalsearch, local
    groups = [["A", "B"], ["C", "D"]]
    assert globalsearch.membership(groups) == globalsearch.membership([["A", "B"], ["C", "D"]])
    assert globalsearch.membership(groups) != globalsearch.membership([["A", "C"], ["B", "D"]])
    real = globalsearch.REPORTS
    globalsearch.REPORTS = Path(tempfile.mkdtemp()) / "communities.json"
    g = nx.DiGraph()
    g.add_node("A", kind="class", file="app/a.rb", line=1)
    g.add_node("B", kind="class", file="app/b.rb", line=1)
    g.add_edge("A", "B", kind="calls")
    real_graph, local._graph = local._graph, g
    try:
        assert globalsearch.stale_reports() is True, "no reports at all"
        globalsearch.REPORTS.write_text(json.dumps([{"id": 0, "size": 2, "members": ["A"], "report": "r"}]))
        assert globalsearch.stale_reports() is True, "reports from before membership was recorded"

        class Fake:
            calls = 0

            def chat(self, messages, tools):
                Fake.calls += 1
                return {"role": "assistant", "content": "overview"}, {}
        from agentic_os_harness import prompts
        real_get = prompts.get
        prompts.get = lambda name, **variables: "p"
        try:
            answer = globalsearch.graph_overview("what is where", llm=Fake())
        finally:
            prompts.get = real_get
        assert answer.ok and answer.content.startswith("overview") and "predate the current graph" in answer.content
        assert Fake.calls == 1, "a stale report is said, not rebuilt inside the run (47 calls)"
    finally:
        globalsearch.REPORTS = real
        local._graph = real_graph


def test_search_corpus_is_one_retriever_hop():
    from agentic_os_harness.research import agent
    bad = agent.search_corpus("x", kinds=["nope"])
    assert not bad.ok and "kinds: comment" in bad.error
    found = agent.search_corpus("organization scope current tenant", kinds=["comment"], k=3)
    assert found.ok and (found.content == "Nothing indexed matches." or found.content.startswith("[1] (comment api/"))


def test_tool_messages_carry_their_subject_to_the_cli_and_not_to_the_api():
    from agentic_os_harness.engine.loop import result_line, subject_of, LLM
    assert subject_of({"path": "api/app/x.rb", "start_line": 3}) == "api/app/x.rb"
    assert subject_of({"question": "why", "kinds": ["comment"]}) == "why"
    assert subject_of({}) == ""
    line = result_line({"role": "tool", "name": "read_file", "subject": "api/app/x.rb", "content": "1\tclass X"})
    assert line.startswith("tool result: read_file api/app/x.rb\n1\tclass X")
    assert result_line({"role": "tool", "content": "c"}) == "tool result:\nc"
    saved = {k: os.environ.get(k) for k in ("AGENT_API_BASE", "AGENT_API_KEY", "AGENT_MODEL")}
    os.environ.update(AGENT_API_BASE="http://localhost:1", AGENT_API_KEY="k", AGENT_MODEL="m")
    try:
        llm = LLM()
        sent = {}

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {}}
        llm.client.post = lambda url, json: sent.update(json) or Response()
        llm._chat([{"role": "tool", "tool_call_id": "t", "name": "read_file", "subject": "api/app/x.rb", "content": "c"}], None)
        assert sent["messages"] == [{"role": "tool", "tool_call_id": "t", "content": "c"}], "ours, not the provider's"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_postmortem_counts_the_tools_the_run_called():
    from agentic_os_harness import prompts
    from agentic_os_harness.reflect import postmortem
    seen = {}

    class Recorder:
        def chat(self, messages, tools):
            seen["user"] = messages[-1]["content"]
            return {"role": "assistant", "content": "ok"}, {}

    episode = {"instruction": "i", "result": "success", "stop_reason": "completed", "rounds": 2,
               "steps": [{"name": "locate", "status": "done", "evidence": "e"}],
               "trace": [{"role": "assistant", "content": "", "tool_calls": [
                   {"function": {"name": "read_file", "arguments": "{}"}}, {"function": {"name": "read_file", "arguments": "{}"}},
                   {"function": {"name": "graph_query", "arguments": "{}"}}]}]}
    real = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        postmortem.lessons(Recorder(), episode)
    finally:
        prompts.get = real
    assert "tools called: read_file 2, graph_query 1" in seen["user"]
    episode["trace"] = []
    prompts.get = lambda name, **variables: "p"
    try:
        postmortem.lessons(Recorder(), episode)
    finally:
        prompts.get = real
    assert "tools called: none" in seen["user"]


def test_eval_counts_graph_calls_and_a_task_can_require_them():
    from evals import run
    episode = {"trace": [{"role": "assistant", "tool_calls": [{"function": {"name": "graph_query"}},
                                                               {"function": {"name": "read_file"}},
                                                               {"function": {"name": "graph_schema"}}]}]}
    assert run.graph_calls(episode) == 2
    assert run.graph_used({"graph_calls": 2}, {"min_graph_calls": 2})
    assert not run.graph_used({"graph_calls": 1}, {"min_graph_calls": 2})
    assert run.graph_used({"graph_calls": 0}, {}), "a task that says nothing requires nothing"
    assert "min_graph_calls" in run.EXPECTED_KEYS and run.graph_used in run.CRITERIA
    from evals import mutate
    task = mutate.load("question_price_views")
    assert task["min_graph_calls"] >= 3 and any(c.startswith("frontend/") for c in task["must_cite"])


def test_ruby_bin_prefers_the_ruby_the_api_pins():
    # Trace 9ecb9e07: the launching shell's ruby was 4.0.1, api/.ruby-version said 4.0.9, and only that one held the gems.
    from agentic_os_harness.tools import format as fmt
    root = fake_root()
    (root / "api").mkdir()
    (root / "api/.ruby-version").write_text("9.9.9\n")
    rbenv = Path(tempfile.mkdtemp())
    pinned = rbenv / "versions/9.9.9/bin/ruby"
    pinned.parent.mkdir(parents=True)
    pinned.write_text("#!/bin/sh\nexit 0\n")
    pinned.chmod(0o755)
    old = os.environ.get("RBENV_ROOT")
    os.environ["RBENV_ROOT"] = str(rbenv)
    fmt.ruby_bin.cache_clear()
    try:
        assert fmt.ruby_bin() == str(pinned)
        (root / "api/.ruby-version").unlink()
        fmt.ruby_bin.cache_clear()
        assert fmt.ruby_bin() != str(pinned), "no pin: the PATH lookup as before"
    finally:
        os.environ.pop("RBENV_ROOT")
        if old is not None:
            os.environ["RBENV_ROOT"] = old
        fmt.ruby_bin.cache_clear()


def test_frontend_tools_find_node_and_refuse_an_absent_vitest():
    from agentic_os_harness.tools import node
    from agentic_os_harness.tools.format import ToolResult, node_bin
    root = fake_root()
    (root / "frontend/src").mkdir(parents=True)
    seen = []
    real = node.run_command
    node.run_command = lambda cmd, cwd, timeout: seen.append(cmd) or ToolResult(True, " Tests  1 passed (1)\n")
    try:
        absent = node.run_vitest()
        assert not absent.ok and "vitest is not installed" in absent.error, absent
        assert not seen, "npx would fetch an unpinned vitest and run it"
        (root / "frontend/node_modules/.bin").mkdir(parents=True)
        (root / "frontend/node_modules/.bin/vitest").write_text("")
        assert node.run_vitest().ok
        node.run_eslint(["frontend/src/a.ts"])
    finally:
        node.run_command = real
    path = f"PATH={os.path.dirname(node_bin())}{os.pathsep}"
    assert len(seen) == 2 and all(any(part.startswith(path) for part in cmd) for cmd in seen), seen


def test_tsc_that_could_not_run_is_not_a_clean_project():
    # With npx off PATH tsc printed nothing and exited 127: no error line read as "0 type errors" and tsc_ok went True.
    from agentic_os_harness.tools import node
    root = fake_root()
    (root / "frontend").mkdir()
    outputs = iter([(127, "", "env: npx: No such file or directory\n"),
                    (2, "src/a.ts(1,1): error TS2322: x\n", ""),
                    (0, "", "")])
    real = node.subprocess.run
    node.subprocess.run = lambda *args, **kwargs: type("P", (), dict(zip(("returncode", "stdout", "stderr"),
                                                                         next(outputs), strict=True)))()
    try:
        broken = node.run_tsc()
        assert not broken.ok and broken.error == "tsc could not run" and "npx" in broken.content, broken
        assert node.run_tsc().error == "type errors in the given files"
        assert node.run_tsc().ok
    finally:
        node.subprocess.run = real


def test_reproduce_stops_when_no_runner_can_start():
    # Trace 9ecb9e07: npx off PATH and the gems under another ruby; five rounds went by as "no new evidence".
    from agentic_os_harness.tools.format import ToolResult
    from evals import labels

    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    plan = planner.build_plan("bug")
    no_gems = ToolResult(False, "\nCould not find pg-1.7.0 (Bundler::GemNotFound)\n", error="ruby exited 1")
    no_npx = ToolResult(False, "env: npx: No such file or directory\n", error="env exited 127")
    with fake_suites(rails=no_gems, vitest=no_npx):
        outcome = eng._run_auto(plan.steps[0], [], BudgetTracker())
    assert outcome.startswith("test runner could not start: "), outcome
    assert "ruby exited 1: Could not find pg-1.7.0" in outcome and "npx: No such file" in outcome, outcome
    assert labels.outcome(outcome) == "runner_down"


# Trace b020f329: one line of frontend/.env took 26 rounds and 265 s, and the run stopped. The checks below
# are the gates that charged it for work the change did not owe.
def test_a_dismissed_file_is_not_owed_again_in_the_next_step():
    # The 38 files locate named in its notes were all owed again in diagnose (38 of its 68).
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/b.rb")
    tracker.surfaced = {"api/app/models/a.rb"}
    noted = {"evidence": "b does x (api/app/models/b.rb:3)", "notes": "api/app/models/a.rb: only lists columns"}
    assert eng._accept_finish(planner.Step("locate", "x"), noted, tracker, family="bug") is True
    again = eng._accept_finish(planner.Step("diagnose", "x"), {"evidence": shaped("api/app/models/b.rb:3 b does x")}, tracker,
                               family="bug")
    assert again is True, again


def test_a_search_says_how_many_files_it_left_owed():
    # The list arrived only with the refusal, after two whole finish_step replies (13.5 s and 29.0 s).
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/b.rb")
    before = set(tracker.surfaced)
    listing = ToolResult(True, "api/app/models/a.rb\napi/app/models/b.rb\nfrontend/src/views/X.tsx")
    eng._track("search_repo", {"pattern": "price"}, listing, tracker)
    note = eng._owed_note(planner.Step("locate", "x"), tracker, before)
    assert note.startswith("\n(2 of these files are now owed") and "notes" in note, note
    assert eng._owed_note(planner.Step("locate", "x"), tracker, set(tracker.surfaced)) == "", "nothing new, nothing said"
    assert eng._owed_note(planner.Step("fix", "x"), tracker, before) == "", "only locate and diagnose owe them"


def test_reproduce_with_no_frontend_suite_still_needs_a_runner_that_starts():
    # run_vitest says the frontend has no suite: that is not a runner that crashed. With the Rails runner down
    # as well, nothing ran and the run stops; with it up, the step closes on the Rails summary alone.
    from agentic_os_harness.tools import node
    from agentic_os_harness.tools.format import ToolResult
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    no_gems = ToolResult(False, "\nCould not find pg-1.7.0 (Bundler::GemNotFound)\n", error="ruby exited 1")
    plan = planner.build_plan("bug")
    with fake_suites(rails=no_gems, vitest=node.run_vitest()):
        outcome = eng._run_auto(plan.steps[0], [], BudgetTracker())
    assert outcome.startswith("test runner could not start: ") and "pg-1.7.0" in outcome, outcome
    plan = planner.build_plan("bug")
    with fake_suites(vitest=node.run_vitest()):
        assert eng._run_auto(plan.steps[0], [], BudgetTracker()) == "done"
    assert node.NO_VITEST in plan.steps[0].evidence


def test_a_replanned_fix_reads_the_round_that_turned_verify_red():
    # "compacted; the detail is not visible to me now": behind the step boundary, verify's output was
    # compacted before the session received it.
    red = "0 failures, 47 errors\n" + "x" * 2000
    history = [{"role": "assistant", "content": "", "tool_calls": [{}]},
               {"role": "tool", "name": "read_file", "subject": "api/a.rb", "content": "    1\t" + "y" * 2000},
               {"role": "assistant", "content": "", "tool_calls": [{}]},
               {"role": "tool", "name": "run_tests", "content": red}]
    eng = Engine.__new__(Engine)
    finished = working.compact(history, eng._boundary(history, [], replanned=False))
    assert finished[3]["content"].startswith("[compacted]"), "a step that finished still compacts its last round"
    view = working.compact(history, eng._boundary(history, [], replanned=True))
    assert view[3]["content"] == red
    assert view[1]["content"].startswith("[compacted]"), "the rounds before it still compact"


def test_replan_keeps_what_fix_wrote():
    # The answer printed under "## fix" was the replan note alone.
    from agentic_os_harness.engine import replan
    plan = planner.build_plan("bug")
    fix = next(s for s in plan.steps if s.name == "fix")
    fix.evidence = "frontend/.env:3 now points at localhost"
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    tracker.note_tests({"runs": 627, "failures": 1, "errors": 0})
    assert replan.replan(plan, plan.steps[-1], tracker, "verify red") == "fix"
    assert fix.evidence.startswith("frontend/.env:3 now points at localhost") and "replan 1" in fix.evidence, fix.evidence


# Trace fcbf202c: a diagnosis that needed no edit took 146 s and $5.43. One read_file of a minified bundle
# was 834,780 characters ($5.12 with the rounds that re-read it), fix spent 31.9 s refusing a finish with
# nothing to write, and locate wrote its finish twice for 43 files a broad search had listed.
def test_read_file_bounds_a_window_in_characters_and_cuts_a_minified_line():
    from agentic_os_harness.tools.format import LINE_MAX, WINDOW_CHARS
    root = fake_root()
    (root / "bundle.js").write_text("\n".join("x" * 300_000 for _ in range(3)))
    bundle = files.read_file("bundle.js")
    assert bundle.ok and len(bundle.content) <= WINDOW_CHARS, len(bundle.content)
    first = bundle.content.splitlines()[0]
    assert f"{300_000 - LINE_MAX} more characters" in first and "search_repo" in first and "path" in first, first[-200:]
    # Lines under the cut still close the window on characters, and every window left is still named.
    (root / "wide.txt").write_text("\n".join(f"{i}:" + "y" * 900 for i in range(1, 101)))
    head = files.read_file("wide.txt")
    assert len(head.content) <= WINDOW_CHARS + 200, len(head.content)
    import re
    named = re.search(r"start_line=([\d, ]+)", head.content).group(1)
    starts = [1] + [int(n) for n in named.replace(" ", "").strip(",").split(",")]
    assert len(starts) > 2, "90,000 characters do not fit one window"
    seen = []
    for start in starts:
        window = files.read_file("wide.txt", start_line=start)
        seen += [int(line.split("\t")[1].split(":")[0]) for line in window.content.splitlines() if "\t" in line]
    assert seen == list(range(1, 101)), "the named windows cover the file once, in order"


def test_search_repo_with_a_path_shows_the_text_around_each_match():
    root = fake_root()
    (root / "frontend/build/assets").mkdir(parents=True)
    (root / "frontend/src").mkdir(parents=True)
    host = 'VITE_API_BASE_URL:"https://erp-api-production-daa4.up.railway.app"'
    (root / "frontend/build/assets/index.js").write_text("a" * 100_000 + host + "b" * 100_000 + "\nsecond line\n")
    (root / "frontend/build/node_modules").mkdir()
    (root / "frontend/build/node_modules/dep.js").write_text("erp-api-production\n")
    plain = files.search_repo("erp-api-production")
    assert plain.ok and plain.content.startswith("No files match in ") and "frontend/src" in plain.content \
        and "path" in plain.content, plain.content
    for path in ("frontend/build", "frontend/build/assets/index.js"):
        found = files.search_repo("erp-api-production", path=path)
        lines = found.content.splitlines()
        assert found.ok and len(lines) == 1, (path, lines)
        assert lines[0].startswith("frontend/build/assets/index.js:1: ") and host in lines[0] and len(lines[0]) < 500, lines[0]
    assert not files.search_repo("x", path="../outside").ok
    assert not files.search_repo("x", path="frontend/nope").ok
    assert not files.search_repo("(", path="frontend/build").ok, "a pattern that is not a regex is an error, not a crash"
    assert files.search_repo("zzz", path="frontend/build").content.startswith("No lines match in frontend/build")


def test_a_search_with_a_path_is_citable_and_owes_nothing():
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    hit = ToolResult(True, 'frontend/src/configs/app.config.ts:13: apiPrefix\nfrontend/build/assets/index.js:10: lT="https://x"')
    eng._track("search_repo", {"pattern": "apiPrefix", "path": "frontend"}, hit, tracker)
    assert tracker.surfaced == set(), "the model named the path: what it lists is not owed"
    assert {"frontend/build/assets/index.js", "frontend/src/configs/app.config.ts"} <= tracker.seen_paths, tracker.seen_paths


def test_a_bug_whose_cause_is_no_tracked_file_finishes_without_a_write():
    eng = Engine.__new__(Engine)
    bundle = "frontend/build/assets/index.js"
    args = {"evidence": shaped(f"{bundle}:10 the Railway host is inlined; the source says localhost"),
            "no_change": f"{bundle} is a stale build: run npm run build"}

    def tracker_that_saw_the_bundle():
        tracker = BudgetTracker()
        tracker.note_read(bundle)
        return tracker

    plain = eng._accept_finish(planner.Step("fix", "x"), {"evidence": args["evidence"]}, tracker_that_saw_the_bundle(), "bug")
    assert plain == "no file has been written yet", plain
    for name in ("diagnose", "fix"):
        assert eng._accept_finish(planner.Step(name, "x"), args, tracker_that_saw_the_bundle(), "bug") is True, name
    wrote = tracker_that_saw_the_bundle()
    wrote.note_write("frontend/.env")
    assert "frontend/.env" in eng._accept_finish(planner.Step("fix", "x"), args, wrote, "bug")
    assert eng._accept_finish(planner.Step("fix", "x"), args, tracker_that_saw_the_bundle(), "add") is not True
    assert eng._accept_finish(planner.Step("verify", "x"), args, tracker_that_saw_the_bundle(), "bug") is not True
    uncited = {**args, "no_change": "it is a stale build"}
    assert "cite" in eng._accept_finish(planner.Step("fix", "x"), uncited, tracker_that_saw_the_bundle(), "bug")
    assert "no_change" in registry.FINISH_STEP["function"]["parameters"]["properties"]


def test_no_change_ends_the_plan_as_a_success_with_the_rest_skipped():
    from agentic_os_harness import cli, prompts
    from agentic_os_harness.memory import episodic, semantic
    from agentic_os_harness.reflect import postmortem
    bundle = "frontend/build/assets/index.js"

    class Fake:
        model = "fake"
        tokens_in = tokens_out = 0

        def __init__(self):
            self.replies = [  # reproduce is the harness's own step now: no chat before diagnose
                f'<function=read_file{{"path": "{bundle}"}}></function>',
                f'<function=finish_step{{"evidence": "**Goal:** stale build\\n1. {bundle}:1 the host is inlined'
                f'\\nDiscarded: none", '
                f'"no_change": "{bundle} is a stale build: run npm run build"}}></function>',
            ]

        def chat(self, messages, tools):
            if tools is None:
                return {"role": "assistant", "content": '{"family": "bug"}'}, {}
            return {"role": "assistant", "content": self.replies.pop(0)}, {}

    root = fake_root()
    (root / "frontend/build/assets").mkdir(parents=True)
    (root / bundle).write_text("host\n")
    real = (prompts.get, semantic.recall, semantic.remember, episodic.record, postmortem.lessons)
    prompts.get = lambda name, **kw: name
    semantic.recall, semantic.remember = (lambda instruction: []), (lambda *a, **k: None)
    episodic.record, postmortem.lessons = (lambda episode: None), (lambda llm, episode: "")
    try:
        eng = Engine.__new__(Engine)
        eng.llm = eng.light = Fake()
        eng.on_event = lambda kind, text: None
        eng._refresh_stale_graph = lambda: "graph current"
        with fake_suites():
            episode = eng._run("the login goes to Railway")
    finally:
        prompts.get, semantic.recall, semantic.remember, episodic.record, postmortem.lessons = real
    statuses = {s["name"]: s["status"] for s in episode["steps"]}
    assert statuses == {"reproduce": "done", "diagnose": "done", "fix": "skipped", "verify": "skipped"}, statuses
    assert "SUMMARY runs=627" in episode["steps"][0]["evidence"], "the harness ran the suites itself"
    assert episode["result"] == "success" and episode["stop_reason"] == "completed", episode["stop_reason"]
    assert "npm run build" in cli.render_answer(episode), "what to run instead is part of the answer"


def test_the_bug_plan_locates_and_diagnoses_in_one_step():
    # Chats 14-15 of the trace: diagnose restated locate's evidence in 16.4 s, as the answer step of a question did.
    plan = planner.build_plan("bug")
    assert [s.name for s in plan.steps] == ["reproduce", "diagnose", "fix", "verify"]
    for tool in ("graph_query", "search_repo", "graph_impact"):
        assert tool in plan.steps[1].goal, tool


def test_a_coverage_refusal_keeps_the_evidence_and_a_glob_dismisses_a_group():
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.note_read("frontend/src/services/AuthService.ts")
    services = {f"frontend/src/services/{name}Service.ts" for name in ("Account", "Asset", "Branch")}
    tracker.surfaced = services | {"frontend/src/views/Login.tsx"}
    step = planner.Step("diagnose", "x")
    evidence = {"evidence": shaped("frontend/src/services/AuthService.ts:40 apiCurrentUser calls /v1/me")}
    first = eng._accept_finish(step, evidence, tracker, family="bug")
    assert first.startswith("search_repo or the graph listed files") and "evidence is kept" in first, first
    notes = {"notes": "frontend/src/services/*Service.ts: each only imports endpointConfig for its own endpoints"}
    tracker.coverage_nudged.clear()
    second = eng._accept_finish(step, notes, tracker, family="bug")
    assert "frontend/src/views/Login.tsx" in second and "AccountService" not in second, "a glob stays inside its directory"
    tracker.coverage_nudged.clear()
    notes["notes"] += "\nfrontend/src/views/Login.tsx: renders the form, builds no URL"
    assert eng._accept_finish(step, notes, tracker, family="bug") is True, "notes alone: the refused evidence was kept"
    assert tracker.kept_evidence["diagnose"] == evidence["evidence"]
    wide = BudgetTracker()
    wide.note_read("frontend/src/services/AuthService.ts")
    wide.surfaced = set(services)
    refused_wide = eng._accept_finish(step, {**evidence, "notes": "frontend/*: not relevant"}, wide, family="bug")
    assert refused_wide is not True, "a glob does not reach below its own directory"


def test_the_cli_prints_the_answer_before_the_postmortem():
    from agentic_os_harness import cli
    from agentic_os_harness.engine import loop
    import pytest
    order = []

    class FakeEngine:
        def __init__(self, on_event=None, defer_postmortem=False):
            assert defer_postmortem, "the answer must not wait for the lesson"

        def run(self, instruction, resume=None, approve=True):
            return {"trace_id": "abc", "result": "success", "stop_reason": "completed", "rounds": 1, "duration": 1.0,
                    "steps": [{"name": "locate", "evidence": "THE ANSWER"}], "trace": []}

        def wait(self):
            order.append("wait")

    real = (sys.argv, loop.Engine, cli.print_answer, cli.closing_lines, cli.printer)
    sys.argv, loop.Engine = ["agentic-os-harness", "why"], FakeEngine
    cli.print_answer = lambda episode: order.append("answer")
    cli.closing_lines = lambda episode: order.append("closing") or ""
    cli.printer = lambda kind, text: order.append(text.split(",")[0])
    try:
        with pytest.raises(SystemExit) as stop:
            cli.main()
    finally:
        sys.argv, loop.Engine, cli.print_answer, cli.closing_lines, cli.printer = real
    assert order == ["answer ready", "answer", "wait", "closing"] and stop.value.code == 0, order


# The plan the user approved in trace 3d14e304 (var/run-20261107-111139.log), cut to six of its fourteen steps.
PLAN_3D14E304 = """**Goal:** la API tiene casi toda su superficie sin pruebas
**Prior art:** api/test/requests/branches_request_test.rb:7-19
Fase A: arreglar lo que hoy rompe la suite.
1. api/test/test_helper.rb:22-28 y api/test/test_helper.rb:44-55 — quitar el INSERT de super_admin \
(como api/test/factories/users.rb:17-20). Gate: run_tests.
2. api/test/factories/branches.rb:4-13 — la factory no define ext_number (api/app/models/branch.rb:21-23). Gate: run_tests.
3. api/test/requests/products_request_test.rb:9,75 y api/test/requests/branches_request_test.rb:22-79, \
api/test/requests/authentication_test.rb:71 — usan api_* (api/config/routes.rb:58-59). Gate: run_tests.
6. api/test/integration/api_routes_sweep_test.rb (nuevo) — recorre las rutas (api/config/routes.rb:58-286). Gate: run_tests.
11. Modelos puntuales: api/test/models/role_test.rb con normalize_name (api/app/models/role.rb:29-32); \
api/test/models/service_order_test.rb (nuevo, sin BD); api/test/models/pos_session_test.rb (nuevo). Gate: run_tests.
14. Cierre: run_tests de toda la suite en verde, run_rubocop y self_check.
Discarded: frontend/: no hay cambios."""


def _engine_for(fake):
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = fake
    eng.events = []
    eng.on_event = lambda kind, text: eng.events.append(f"[{kind}] {text}")
    eng._refresh_stale_graph = lambda: "graph current"
    return eng


class _Patched:
    """prompts, memory and the postmortem replaced for an engine-level run, restored after."""
    def __enter__(self):
        from agentic_os_harness import prompts
        from agentic_os_harness.memory import episodic, semantic
        from agentic_os_harness.reflect import postmortem
        self.modules = (prompts, semantic, episodic, postmortem)
        self.real = (prompts.get, semantic.recall, semantic.remember, episodic.record, postmortem.lessons)
        prompts.get = lambda name, **kw: name
        semantic.recall, semantic.remember = (lambda instruction: []), (lambda *a, **k: None)
        episodic.record, postmortem.lessons = (lambda episode: None), (lambda llm, episode: "")
        return self

    def __exit__(self, *exc):
        prompts, semantic, episodic, postmortem = self.modules
        prompts.get, semantic.recall, semantic.remember, episodic.record, postmortem.lessons = self.real


# --- 2026-11-07: erp/ as the one repository, atomic commits, and the pull request after a build ----------------


def _init_repo(path: Path, branch: str = "main") -> None:
    import subprocess
    subprocess.run(["git", "-C", str(path), "init", "-q", "-b", branch], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "t"], check=True)


def test_research_searches_the_question_before_planning(monkeypatch):
    # Trace a48bd5f3: the corpus held the answer (named.rb:57) at the first search, and `research` still paid the
    # planning pass: four LLM passes (plan, critic, write, check) of ~6.7k tokens each in a 74k run capped at 74k.
    from agentic_os_harness.research import agent
    monkeypatch.setattr(agent.prompts, "get", lambda name, **kw: name)
    monkeypatch.setattr(agent.index, "search", lambda q, k, kinds=None: [
        {"id": "p1", "kind": "rails_source", "source": "named.rb:57", "score": 0.9, "content": "nil or false: all"}])
    monkeypatch.setattr(agent, "with_graph", lambda useful: useful)
    fixed = {"research-write": "all is returned [1]", "research-check": '{"grounded": true}',
             "research-plan": '{"queries": ["scope nil"]}'}
    calls = []

    def answered_first(system, user):
        calls.append(system)
        return fixed.get(system) or '{"sufficient": true, "useful": [1]}'

    out = agent._research("what does a scope return when its body is nil", answered_first)
    assert calls == ["research-critic", "research-write", "research-check"] and "all is returned [1]" in out.content
    verdicts = iter(['{"sufficient": false}', '{"sufficient": true, "useful": [1]}'])
    calls.clear()

    def answered_second(system, user):
        calls.append(system)
        return fixed.get(system) or next(verdicts)

    agent._research("q", answered_second)
    assert calls[:3] == ["research-critic", "research-plan", "research-critic"], \
        "the planner's queries run when the question alone did not answer"


# ── Run b7162acf (2026-11-08): what its report, gates and context got wrong ──────────────────────────────────────


def test_the_cli_session_is_rebased_on_a_compacted_transcript_when_it_grows():
    # backends.py sends only the delta, so working.compact never reached the live session: 117k tokens a call at
    # the end of b7162acf's build, 2.89M cache-read tokens in all.
    import io
    import queue
    from agentic_os_harness.engine import backends

    class Proc:
        def __init__(self):
            self.stdin = io.StringIO()

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass
    cli = backends.ClaudeCLI("sonnet")
    cli.proc, cli.events = Proc(), queue.Queue()
    cli.sent, cli.sent_chars, cli.guidance_sent, cli.plan_sent, cli.tools_sent = 3, 10, "g", "p", "t"
    history = [{"role": "user", "content": "the instruction"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
                   "name": "read_file", "arguments": '{"path": "api/a.rb"}'}}]},
               {"role": "tool", "tool_call_id": "1", "name": "read_file", "subject": "api/a.rb",
                "content": "\n".join(f"{i:5d}\tline {i}" for i in range(1, 200))},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "type": "function", "function": {
                   "name": "edit_file", "arguments": '{"path": "api/a.rb", "old": "x", "new": "y"}'}}]},
               {"role": "tool", "tool_call_id": "2", "name": "edit_file", "subject": "api/a.rb", "content": "edited"}]
    assert cli.rebase(history, "verify") is None and cli.proc is not None, "a session under the threshold stays"
    cli.sent_chars = 300_000
    before, after = cli.rebase(history, "verify")
    assert before == 300_000 and 0 < after < 1_000, (before, after)
    assert cli.proc is None and cli.sent == 0 and cli.sent_chars == 0 and cli.replay is True
    assert cli.guidance_sent is None and cli.plan_sent is None and cli.tools_sent is None
    cli.proc, cli.events = Proc(), queue.Queue()
    cli.events.put(json.dumps({"type": "result", "result": "ok", "usage": {}, "total_cost_usd": 0.0}))
    messages = [{"role": "system", "content": "s"}, {"role": "system", "content": "g"}, {"role": "system", "content": "p"},
                {"role": "system", "content": "Round 9 of 40."}] + working.compact(history, len(history))
    cli._turn(messages, registry.tools_for_step("verify"))
    assert "[compacted] read_file api/a.rb lines 1-199" in cli.last_sent and "line 150" not in cli.last_sent
    assert "assistant (earlier turn): read_file api/a.rb" in cli.last_sent and "edit_file api/a.rb" in cli.last_sent
    assert cli.replay is False and cli.sent == len(history) and cli.sent_chars == len(cli.last_sent)
    assert cli.rebase(history, "verify") is None, "just rebased: nothing to do"
    router = backends.Router([cli])
    cli.sent_chars = 300_000
    assert router.rebase(history, "verify") is not None


def test_graph_nodes_carry_their_end_line():
    from agentic_os_harness.engine.tracking import PATH_LINE
    from agentic_os_harness.graph import build, local
    from agentic_os_harness.memory.working import PATHS
    root = fake_root()
    (root / "api").mkdir()
    (root / "api/a.rb").write_text("class A\n  def x\n    1\n  end\nend\n")
    dumped = build.dump("prism_dump.rb", "a.rb", str(root / "api"))
    method = next(r for r in dumped if r["kind"] == "method")
    assert (method["line"], method["end_line"]) == (2, 4)
    source = {"files": {"api/app/models/a.rb": [
        {"kind": "class", "name": "A", "file": "api/app/models/a.rb", "line": 1},
        {"kind": "method", "name": "A#x", "owner": "A", "file": "api/app/models/a.rb", "line": 3, "end_line": 9},
        {"kind": "method", "name": "A#y", "owner": "A", "file": "api/app/models/a.rb", "line": 11, "end_line": 12},
        {"kind": "call", "from": "A#y", "name": "x", "receiver": None, "bare": True, "file": "api/app/models/a.rb", "line": 12}]},
        "tables": [], "permissions": []}
    graph, _ = build.assemble(source)
    assert graph.nodes["A#x"]["end"] == 9 and "end" not in graph.nodes["A"]
    real = local._graph
    try:
        local._graph = graph
        shown = local.graph_query("A#x").content
        assert shown.startswith("A#x kind=method file=api/app/models/a.rb:3-9"), shown
        assert "  <- A#y (calls) api/app/models/a.rb:11-12" in shown, shown
        assert "  <- A (defines) api/app/models/a.rb:1\n" in shown + "\n", shown
    finally:
        local._graph = real
    # The cites regexes keep matching the prefix: tracking and compaction see path:line as before.
    assert PATH_LINE.findall("api/app/models/a.rb:3-9") == ["api/app/models/a.rb:3"]
    assert PATHS.findall("x api/app/models/a.rb:3-9 y") == ["api/app/models/a.rb:3"]


def test_the_ts_extractor_carries_the_end_line_too():
    from agentic_os_harness.graph import build
    frontend = os.path.join("/Users/gerardocastro/projects/erp", "frontend")
    if not os.path.isdir(os.path.join(frontend, "node_modules", "typescript")):
        return
    dumped = build.dump_ts(frontend, "src/store/localeStore.ts")
    symbols = [r for r in dumped if r["kind"] == "ts_symbol"]
    assert symbols and all(r["end_line"] >= r["line"] for r in symbols), symbols


# Run dcc41ecc (var/run-20261108-162242.log): four files written, every suite green, and `result: stopped`.
ESLINT_262 = ("\n{root}/frontend/src/views/serviceOrders/components/ServiceOrderLinesManager.tsx\n"
              "  262:15  error    'allNonTransferable' is assigned a value but never used  @typescript-eslint/no-unused-vars\n"
              "  494:25  warning  Callbacks must be listed after all other props           react/jsx-sort-props\n\n"
              "✖ 2 problems (1 error, 1 warning)\n  0 errors and 1 warning potentially fixable with the `--fix` option.\n")


def test_a_red_suite_of_the_other_code_base_does_not_send_verify_back_to_fix():
    # The run wrote frontend/.env; the API suite, red before the write, sent it back to a fix with nothing to write.
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.note_write("frontend/.env")
    tracker.note_tests({"runs": 54, "failures": 0, "errors": 47, "suite": "rails"})
    assert eng._red_after_write(tracker) is False
    tracker.note_write("api/app/models/x.rb")
    tracker.note_tests({"runs": 54, "failures": 0, "errors": 47, "suite": "rails"})
    assert eng._red_after_write(tracker) is True, "a run that wrote Ruby owes the Ruby suite"
    ruby_only = BudgetTracker()
    ruby_only.note_write("api/app/models/x.rb")
    ruby_only.note_tests({"runs": 7, "failures": 1, "errors": 0, "suite": "vitest"})
    assert eng._red_after_write(ruby_only) is False
    ruby_only.note_write("frontend/src/utils/x.ts")
    ruby_only.note_tests({"runs": 7, "failures": 1, "errors": 0, "suite": "vitest"})
    assert eng._red_after_write(ruby_only) is True


def test_add_verify_needs_more_runs_than_baseline():
    eng = Engine.__new__(Engine)
    step = planner.Step("verify", "x")
    assert eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, green_tracker(627), family="add") is not True
    assert eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, green_tracker(628), family="add") is True
    assert eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, green_tracker(627), family="bug") is True


def test_edit_file_is_offered_in_fix_and_verify_and_counted():
    verify = {t["function"]["name"] for t in registry.tools_for_step("verify")}
    assert "edit_file" in verify and "write_file" not in verify
    root = fake_root()
    (root / "c.rb").write_text("class C\nend\n")
    tracker = BudgetTracker()
    Engine.__new__(Engine)._track("edit_file", {"path": "c.rb"}, files.edit_file("c.rb", "C", "D"), tracker)
    assert tracker.writes == 1 and "c.rb" in tracker.seen_paths


def test_frontend_verify_does_not_ask_for_a_suite_the_frontend_lacks():
    # frontend/CLAUDE.md: vitest is not in package.json, so "run run_vitest after the last write" could never be met.
    from agentic_os_harness.tools.format import ToolResult
    fake_root()
    eng = Engine.__new__(Engine)
    notes = []
    eng.on_event = lambda kind, text: notes.append(text)
    os.environ["AGENT_REVIEW"] = "off"
    try:
        step = planner.Step("verify", "x")
        tracker = BudgetTracker()
        tracker.note_write("frontend/src/utils/x.ts")
        assert eng._accept_finish(step, {"evidence": "e"}, tracker).startswith("run run_tsc"), "tsc and eslint still gate"
        eng._track("run_tsc", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, "0 type errors"), tracker)
        eng._track("run_eslint", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, ""), tracker)
        assert eng._accept_finish(step, {"evidence": shaped("frontend/src/utils/x.ts")}, tracker) is True
        assert any("vitest is not installed" in note for note in notes), notes
    finally:
        del os.environ["AGENT_REVIEW"]


def test_the_verify_goal_names_the_gates_of_both_code_bases():
    # "Suite green, rubocop clean, self-check clean" was the goal shown for a frontend change.
    for family in ("bug", "add", "refactor", "delete"):
        goal = next(s for s in planner.build_plan(family).steps if s.name == "verify").goal
        assert "api/" in goal and "frontend/" in goal and "run_tsc" in goal, (family, goal)


def test_verify_asks_no_typescript_gate_for_a_frontend_file_that_is_not_typescript():
    # unchecked_writes says no gate reads a .env; tsc and eslint were demanded for it all the same.
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    os.environ["AGENT_REVIEW"] = "off"
    try:
        step = planner.Step("verify", "x")
        tracker = BudgetTracker()
        tracker.note_write("frontend/.env")
        unnamed = eng._accept_finish(step, {"evidence": "e"}, tracker)
        assert unnamed is not True and "frontend/.env" in unnamed, unnamed
        named = eng._accept_finish(step, {"evidence": shaped("frontend/.env:3 re-read: http://localhost:3000")}, tracker)
        assert named is True, named
    finally:
        del os.environ["AGENT_REVIEW"]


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
    review.collect = lambda paths: "diff"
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
        verdict = eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, tracker)
        assert verdict.startswith("review found [bug_risk] app/models/x.rb:12 - nil when empty"), verdict
        assert "typo" not in verdict and tracker.review_at == tracker.writes and len(tracker.review) == 2
        assert eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, tracker) == verdict
        assert eng.llm.calls == 1, "one review per write state"
        tracker.note_write("app/models/x.rb")
        tracker.note_tests({"runs": 627, "failures": 0, "errors": 0})
        tracker.rubocop_ok = tracker.selfcheck_ok = True
        eng.llm = Fake('{"findings": []}')
        assert eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, tracker) is True and eng.llm.calls == 1
        eng.llm = Fake("not json")  # the reviewer could not answer: the mechanical gates decide, as with the judge
        assert eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, unreviewed()) is True
        assert notes[-1] == "review unavailable", notes
        os.environ["AGENT_REVIEW"] = "off"
        eng.llm = Fake('{"findings": [{"category": "critical", "file": "a.rb", "line": 1, "description": "x"}]}')
        assert eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, unreviewed()) is True and eng.llm.calls == 0
    finally:
        review.collect, review.prompts.get = real_collect, real_get
        os.environ.pop("AGENT_REVIEW", None)


def test_verify_keeps_a_green_whole_suite_over_a_later_named_file_check():
    eng = Engine.__new__(Engine)
    step = planner.Step("verify", "x")
    tracker = green_tracker(627)
    tracker.note_tests({"runs": 8, "failures": 0, "errors": 0})
    assert eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, tracker) is True, "episode 957f8d7a"
    tracker.note_tests({"runs": 8, "failures": 1, "errors": 0})
    assert "is red" in eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, tracker), "a later red run still counts"
    stale = green_tracker(627)
    stale.note_write("app/models/y.rb")
    stale.note_tests({"runs": 8, "failures": 0, "errors": 0})
    stale.rubocop_ok = stale.selfcheck_ok = True
    assert "without paths" in eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, stale), \
        "the suite predates the write"


def test_verify_names_files_the_ruby_gates_cannot_see():
    eng = Engine.__new__(Engine)
    step = planner.Step("verify", "x")
    tracker = green_tracker(627)
    tracker.note_write("app/javascript/controllers/session_controller.js")
    tracker.note_tests({"runs": 627, "failures": 0, "errors": 0})  # green again after that write
    tracker.rubocop_ok = tracker.selfcheck_ok = True  # note_write clears both
    tracker.review_at = tracker.writes  # and the review would be re-read: this engine has no llm
    verdict = eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, tracker)
    assert verdict is not True, "verify accepted a file no gate can read"
    assert "session_controller.js" in verdict, verdict
    named = shaped("app/models/x.rb") + "; app/javascript/controllers/session_controller.js has no automated test"
    assert eng._accept_finish(step, {"evidence": named}, tracker) is True


def test_verify_names_the_criterion_it_rejects():
    eng = Engine.__new__(Engine)
    step = planner.Step("verify", "x")
    assert "an add needs a new test" in eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, green_tracker(627),
                                                             family="add")
    red = green_tracker(627)
    red.test_summaries[-1].update(failures=2, errors=1)
    assert "2 failures, 1 errors" in eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, red)
    stale = green_tracker(627)
    stale.note_write("app/models/x.rb")
    assert "after the last write" in eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, stale)
    # run_tests takes paths, so a named-file run reaches this gate green and short.
    named = green_tracker(19)
    assert "without paths" in eng._accept_finish(step, {"evidence": shaped("app/models/x.rb")}, named)


def test_verify_runs_the_gates_of_the_code_base_the_run_wrote():
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/vitest").write_text("")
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
            "run run_tsc on the files you wrote first; no new type error may sit in them"
        eng._track("run_tsc", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, "0 type errors"), tracker)
        assert eng._accept_finish(step, {"evidence": "e"}, tracker) == "run run_eslint on the files you wrote first"
        eng._track("run_eslint", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, ""), tracker)
        assert eng._accept_finish(step, {"evidence": shaped("frontend/src/utils/x.ts")}, tracker) is True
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


if __name__ == "__main__":
    checks = [fn for name, fn in sorted(globals().items()) if name.startswith("test_")]
    passed = 0
    failures = []
    for fn in checks:
        if os.environ.get("CI") and fn.__name__ in ENV_ONLY:
            print(f"{fn.__name__} skipped (needs the local environment)")
            continue
        if fn.__code__.co_argcount:
            print(f"{fn.__name__} skipped (needs a pytest fixture: uv run pytest tests)")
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
