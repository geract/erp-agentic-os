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


def erp_prompt_source() -> str:
    """The prompts the ERP reads: the source worded for any project and, over it, the ERP's own words."""
    root = Path(__file__).resolve().parents[1]
    return (root / "seed_prompts.py").read_text() + (root / "profiles" / "erp.prompts.toml").read_text()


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
    gates = {t["function"]["name"] for t in registry.tools_for_step("gates")}
    assert {"run_tsc", "run_eslint", "run_vitest", "run_rubocop", "self_check", "run_tests"} <= gates
    fix = {t["function"]["name"] for t in registry.tools_for_step("fix")}
    assert "write_file" in fix and "run_tests" in fix, "fix runs the test file it wrote; the whole suite is the gates step's"
    assert {t["function"]["name"] for t in registry.tools_for_step("verify")} == {"finish_step"}, "no such step"
    assert {t["function"]["name"] for t in registry.tools_for_step("review")} == {"git_status", "git_diff", "read_file", "finish_step"}
    assert {t["function"]["name"] for t in registry.tools_for_step("commit")} == {"git_commit", "finish_step"}
    assert {t["function"]["name"] for t in registry.tools_for_step("publish")} == {"gh_pr_create", "read_file", "finish_step"}


def test_bug_template_order():
    plan = planner.build_plan("bug")
    assert [s.name for s in plan.steps] == ["reproduce", "diagnose", "fix", "gates", "report"]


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


def test_edit_file_is_offered_in_fix_only_and_counted():
    fix = {t["function"]["name"] for t in registry.tools_for_step("fix")}
    assert "edit_file" in fix and "write_file" in fix
    for step in ("locate", "diagnose", "gates", "report", "review", "commit"):
        assert "edit_file" not in {t["function"]["name"] for t in registry.tools_for_step(step)}, step
    root = fake_root()
    (root / "c.rb").write_text("class C\nend\n")
    tracker = BudgetTracker()
    Engine.__new__(Engine)._track("edit_file", {"path": "c.rb"}, files.edit_file("c.rb", "C", "D"), tracker)
    assert tracker.writes == 1 and "c.rb" in tracker.seen_paths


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
    # A new test file weakens no assertion: run dcc41ecc's render gate asked for one and this refusal forbade it.
    assert not refused("bug", "write_file", {"path": "api/test/x_test.rb"})
    assert not refused("bug", "write_file", {"path": "frontend/src/views/x/__tests__/X.test.tsx"})
    assert not refused("bug", "edit_file", {"path": "api/app/services/stock_manager_service.rb"})
    assert not refused("bug", "read_file", {"path": "api/test/x_test.rb"})
    assert refused("refactor", "edit_file", {"path": "api/test/models/product_test.rb"})
    assert not refused("refactor", "write_file", {"path": "api/test/support/helper.rb"})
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
    assert [s.name for s in planner.build_plan("add").steps] == ["locate", "fix", "gates", "report"]
    assert [s.name for s in planner.build_plan("refactor").steps] == ["reproduce", "locate", "fix", "gates", "report"]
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


def test_light_backend_is_sonnet_at_low_effort():
    keys = ("AGENT_BACKEND", "AGENT_MODEL_LIGHT", "AGENT_EFFORT")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(AGENT_BACKEND="claude-cli", AGENT_MODEL_LIGHT="sonnet", AGENT_EFFORT="high")
    try:
        engine = Engine()
        assert engine.llm.candidates[0].effort == "high"
        assert engine.light.candidates[0].model == "sonnet" and engine.light.candidates[0].effort == "low"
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
    return f"**Goal:** g\n**Prior art:** none\n1. {cite} - the change - the proof\n**Risks:** none\nDiscarded: none"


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
    tracker.ok["run_rubocop"] = tracker.ok["self_check"] = True
    tracker.review, tracker.review_at = [], tracker.writes  # reviewed clean already: these engines have no llm to call
    return tracker


def test_add_gates_need_more_runs_than_baseline():
    eng = Engine.__new__(Engine)
    assert eng._gate_verdict(green_tracker(627), "add") is not True
    assert eng._gate_verdict(green_tracker(628), "add") is True
    assert eng._gate_verdict(green_tracker(627), "bug") is True


def test_replan_returns_to_fix_twice_then_stops():
    from agentic_os_harness.engine import replan
    plan = planner.build_plan("bug")
    gates = plan.steps[3]
    fix = next(s for s in plan.steps if s.name == "fix")
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    tracker.note_tests({"runs": 627, "failures": 1, "errors": 0})
    gates.status = "failed"
    history = []
    assert replan.replan(plan, gates, tracker, "gates red", history) == "fix"
    assert gates.status == "pending" and plan.steps[-1].status == "pending" and "replan 1" in fix.evidence
    assert history[-1]["role"] == "user" and history[-1]["content"].startswith("The gates step found: gates red"), history
    eng = Engine.__new__(Engine)
    assert eng._accept_finish(fix, {"evidence": "app/models/x.rb"}, tracker) is not True, "fix must write again"
    tracker.note_write("app/models/x.rb")
    assert eng._accept_finish(fix, {"evidence": "app/models/x.rb"}, tracker) is True
    assert replan.replan(plan, gates, tracker, "gates red") == "fix"
    assert replan.replan(plan, gates, tracker, "gates red") is None
    assert replan.replan(plan, plan.steps[1], tracker, "no new evidence") is None


def test_hypothesis_appears_after_two_replans():
    eng = Engine.__new__(Engine)
    plan = planner.build_plan("bug")
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    assert "Hypothesis:" not in (eng._plan_state(plan, plan.steps[3], tracker) + eng._plan_status(plan, plan.steps[3], tracker))
    tracker.replans["gates"] = 2
    state = eng._plan_state(plan, plan.steps[3], tracker) + eng._plan_status(plan, plan.steps[3], tracker)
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
    assert mutate.load("d13_service_order_editable_fix")["mutation"]["old"] == \
        "%w[open assigned in_process].include?(status)"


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
    assert [s.name for s in planner.build_plan("delete").steps] == ["impact", "confirm", "delete", "gates",
                                                                    "report"]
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
        fix = next(s for s in plan.steps if s.name == "fix")
        eng._run_step(fix, plan, history, BudgetTracker(), "sys", "")
        assert any("read c.rb with read_file before editing" in m["content"]
                   for m in history if m["role"] == "tool"), history
        assert (root / "c.rb").read_text() == "class C\nend\n", "the unread file must not change"
        tracker = BudgetTracker()
        tracker.note_read("c.rb")
        eng._run_step(fix, plan, [], tracker, "sys", "")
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



def test_judge_backend_is_fixed_across_effort_arms():
    from evals import run
    keys = ("AGENT_BACKEND", "AGENT_MODEL", "AGENT_MODEL_JUDGE", "AGENT_EFFORT")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(AGENT_BACKEND="claude-cli", AGENT_MODEL="sonnet", AGENT_MODEL_JUDGE="opus", AGENT_EFFORT="low")
    try:
        grader = run.grader_backend().candidates[0]
        assert grader.model == "opus" and grader.effort == "high", "the judge must not move with the experiment's arm"
        del os.environ["AGENT_MODEL_JUDGE"]
        grader = run.grader_backend().candidates[0]
        assert grader.model == "sonnet" and grader.effort == "high", "without AGENT_MODEL_JUDGE the main model grades at high"
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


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
    expected = {"allowed": ["a.rb"], "min_runs": 627, "family": "bug"}
    output = {"result": "success", "stop_reason": "completed", "rounds": 25, "answer": "app/y.rb:3",
              "suite_ok": True, "runs": 627, "touched": ["a.rb"], "written": ["a.rb"], "check_ok": True, "judge": None,
              "unresolved_cites": [], "open_claims": 0}
    assert verdict(output, expected) == []
    assert verdict({**output, "unresolved_cites": ["app/z.rb:9"], "touched": ["b.rb"]}, expected) == ["touched", "cites_ok"]
    assert verdict({**output, "judge": 2.5}, {**expected, "min_judge": 3}) == ["judge_ok"]
    assert verdict({**output, "runs": 600}, expected) == ["runs"]
    # preflight refuses a red baseline, so a red suite after a change is the change's.
    assert verdict({**output, "suite_ok": False}, expected) == ["suite"]
    stopped = {**output, "result": "stopped", "stop_reason": "dependents found", "rounds": 5, "answer": "", "touched": [],
               "written": []}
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


def test_expect_no_change_wants_a_success_that_wrote_nothing_and_a_change_wants_a_write():
    from evals.run import verdict, wrote
    ok = {"result": "success", "stop_reason": "completed", "rounds": 1, "answer": "app/x.rb:3", "unresolved_cites": [],
          "open_claims": 0, "suite_ok": False, "runs": 54, "touched": [], "check_ok": True, "judge": None, "written": []}
    assert verdict(ok, {"allowed": [], "expect": "no_change", "family": "bug"}) == []
    assert verdict({**ok, "written": ["app/x.rb"]}, {"allowed": [], "expect": "no_change"}) == ["wrote"]
    assert verdict({**ok, "result": "stopped"}, {"allowed": [], "expect": "no_change"}) == ["result"]
    # A no-op on a change task: no mutated file counts as touched, so `wrote` is what says it did nothing.
    assert wrote(ok, {"family": "bug"}) is False
    assert wrote({**ok, "written": ["app/x.rb"]}, {"family": "add"}) is True
    assert wrote(ok, {"family": "question"}) is True and wrote({**ok, "written": ["a.rb"]}, {"family": "question"}) is False


def test_eval_summary_groups_repetitions_per_task():
    from evals import run
    ok = {"result": "success", "stop_reason": "completed", "rounds": 1, "answer": "", "unresolved_cites": [],
          "open_claims": 0, "suite_ok": True, "runs": 627, "touched": [], "written": ["a.rb"], "check_ok": True,
          "judge": None}
    old = run.ROWS[:]
    run.ROWS[:] = [({**ok, "task": "a"}, {}), ({**ok, "task": "a", "suite_ok": False}, {}),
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


def test_the_gates_verdict_names_the_criterion_it_rejects():
    eng = Engine.__new__(Engine)
    assert "an add needs a new test" in eng._gate_verdict(green_tracker(627), "add")
    red = green_tracker(627)
    red.test_summaries[-1].update(failures=2, errors=1)
    assert eng._gate_verdict(red, "bug") == "gates red"
    stale = green_tracker(627)
    stale.note_write("app/models/x.rb")
    assert "after the last write" in eng._gate_verdict(stale, "bug")
    # run_tests takes paths, so a named-file run reaches this gate green and short.
    named = green_tracker(19)
    assert "without paths" in eng._gate_verdict(named, "bug")


def test_the_gates_keep_a_green_whole_suite_over_a_later_named_file_check():
    eng = Engine.__new__(Engine)
    tracker = green_tracker(627)
    tracker.note_tests({"runs": 8, "failures": 0, "errors": 0})
    assert eng._gate_verdict(tracker, "bug") is True, "episode 957f8d7a"
    tracker.note_tests({"runs": 8, "failures": 1, "errors": 0})
    assert eng._gate_verdict(tracker, "bug") == "gates red", "a later red run still counts"
    stale = green_tracker(627)
    stale.note_write("app/models/y.rb")
    stale.note_tests({"runs": 8, "failures": 0, "errors": 0})
    stale.ok["run_rubocop"] = stale.ok["self_check"] = True
    assert "without paths" in eng._gate_verdict(stale, "bug"), "the suite predates the write"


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
        outcome = eng._run_step(next(s for s in plan.steps if s.name == "fix"), plan, [], tracker, "sys", "")
    finally:
        loop.trace.get_current_span = real
    assert outcome.startswith("finish rejected twice:"), outcome
    assert "evidence must cite a file the tools showed" in outcome, outcome
    assert tracker.rounds == 2, f"the second identical rejection ends it, not the idle budget: {tracker.rounds}"
    assert any("not accepted" in note for note in notes), notes
    # The whole seam: what the step span records is what evals/traces.py reads back off it.
    step = {"span_kind": "CHAIN", "start_time": "2026-09-18T20:00:00+00:00", "attributes": recorded}
    assert len(traces.rejections([step])) == 2, recorded
    assert all("evidence must cite a file the tools showed" in verdict for verdict in traces.rejections([step])), recorded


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
    assert Fake.one_shots == 2, f"classify and understand only, no postmortem: {Fake.one_shots}"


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
        "📁 **Files:** none",
        "",
        "↩️ **Rollback:** nothing written",
        "",
        "✅ **Verify:** no gate ran",
        "",
        "⚠️ **Unchecked:** none",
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
    # A plan or report opens with a five-line summary read alone before the detail (an ADHD reader: SKILL.md
    # "How the plan is drawn"), and each section heading carries its fixed icon.
    assert lines[2:10] == ["```", "Goal:      x", "Files:     1 written · 1 read", "Steps:     1",
                           f"Rollback:  git -C {root.resolve()}/api checkout -- app/models/x.rb",
                           "Verify:    run_tests: SUMMARY runs=627 failures=0 errors=0; run_rubocop: ok", "```", ""], lines[2:10]
    assert lines[10:17] == ["## 🎯 Goal", "", "x  ", "", "## 🪜 Steps", "", "1. [x.rb:4](api/app/models/x.rb#L4) - y - tsc ok  "]
    assert lines[-7] == "📁 **Files:** written: api/app/models/x.rb · read: api/app/models/z.rb"
    assert lines[-5] == f"↩️ **Rollback:** `git -C {root.resolve()}/api checkout -- app/models/x.rb`", lines[-5]
    only = {**two, "files_read": ["api/app/models/x.rb"], "created": ["api/app/models/x.rb"]}
    assert "📁 **Files:** written: api/app/models/x.rb" in cli.render_answer(only), "run e7adf0ab printed '…x.tsnone'"
    assert "↩️ **Rollback:** `rm api/app/models/x.rb`" in cli.render_answer(only), "a created file is deleted, not checked out"
    assert "Rollback:  rm api/app/models/x.rb" in cli.render_answer(only), "the summary says the same undo"
    assert lines[-3] == "✅ **Verify:** run_tests: SUMMARY runs=627 failures=0 errors=0; run_rubocop: ok"
    assert lines[-1] == "⚠️ **Unchecked:** none" and lines[-2] == lines[-4] == lines[-6] == lines[-8] == ""
    planned = {**two, "result": "planned", "stop_reason": "awaiting approval", "trace_id": "0d3684f705973428", "written": [],
               "gates": {}, "steps": two["steps"][:1] + [{"name": "diagnose", "status": "done", "evidence": "**Goal:** p"},
                                                          {"name": "fix", "status": "pending", "evidence": ""}]}
    lines = cli.render_answer(planned).splitlines()
    assert lines[3:7] == ["Goal:      p", "Files:     0 written · 2 read", "Steps:     0", "Rollback:  nothing written yet"]
    assert lines[10:13] == ["## 🎯 Goal", "", "p  "] and "↩️ **Rollback:** nothing written yet" in lines
    assert lines[-1] == "⚠️ **Unchecked:** nothing built yet: approve with --resume 0d3684f7", lines[-1]
    # Both spellings of Discarded the models wrote (4dff51e8 inline after the label, 6f26f9ac as bullets below it);
    # a plan's "Prior art" and the Discarded bullets keep their text, and a paragraph between steps stays one.
    shaped = {**planned, "steps": planned["steps"][:1] + [{"name": "diagnose", "status": "done", "evidence":
              "**Goal:** g\n**Prior art:** none\n1. a\n2. b\nno suite ran.\n**Discarded:**\n- c\nDiscarded: d; e"}]}
    assert cli.render_answer(shaped).splitlines()[5] == "Steps:     2"
    assert cli.render_answer(shaped).splitlines()[10:-8] == [
        "## 🎯 Goal", "", "g  ", "", "## 🔁 Prior art", "", "none  ", "", "## 🪜 Steps", "", "1. a  ", "", "2. b  ",
        "no suite ran.  ", "", "## ✂️ Discarded", "", "- c  ", "", "## ✂️ Discarded", "", "d; e  "]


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
    src = erp_prompt_source()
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


def test_the_engine_budget_default():
    os.environ.pop("AGENT_MAX_ROUNDS", None)
    assert BudgetTracker().max_rounds == 32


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


def test_the_report_names_files_the_ruby_gates_cannot_see():
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    tracker = green_tracker(627)
    tracker.note_write("app/javascript/controllers/session_controller.js")
    tracker.note_tests({"runs": 627, "failures": 0, "errors": 0})  # green again after that write
    tracker.ok["run_rubocop"] = tracker.ok["self_check"] = True  # note_write clears both
    assert eng._gate_verdict(tracker, "bug") is True, "no gate reads a .js: the gates do not refuse it"
    plan = planner.build_plan("bug")
    plan.steps[1].evidence = shaped("app/models/x.rb")
    os.environ["AGENT_REVIEW"] = "off"
    try:
        assert eng._run_report(plan.steps[-1], plan, tracker) == "done"
    finally:
        del os.environ["AGENT_REVIEW"]
    assert "Unchecked by the gates: app/javascript/controllers/session_controller.js" in plan.steps[-1].evidence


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
    # Every verdict _accept_finish returns, read off the source of its gates (gates.FINISH_GATES): a new gate must get a
    # label.
    from agentic_os_harness.engine.gates import FINISH_GATES
    verdicts = re.findall(r'return \(?f?"([^"]+)"', "".join(
        inspect.getsource(getattr(Engine, gate)) for gate in ("_accept_finish", *FINISH_GATES)))
    # The gates of the checks word their verdicts from each check (its label, what its adapter kept of the old words):
    # every one a check can produce is spelled here as the engine spells it.
    from agentic_os_harness import layout
    for check in layout.checks():
        if check.role == "test":
            run = check.says.get("last") or f"the last {check.label} run"
            verdicts += [check.says.get("stale") or f"run {check.name} after the last write", f"{run} is red: 1 failures",
                         f"{run} has 3 tests, fewer than 7"]
        else:
            verdicts.append(f"{check.label}: 1 new {check.unit} in the files this run wrote")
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
    src = erp_prompt_source()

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
        # One unit committed with a reviewed file still uncommitted: the step does not close on the first commit
        # (three commits for fifteen units in frontend's history of 2026-11-07). Left out with why, it does.
        refused = eng._accept_finish(commit, {"evidence": "abc1234"}, tracker, "commit")
        assert refused.startswith("files reviewed but not committed: b.rb"), refused
        assert eng._accept_finish(commit, {"evidence": "abc1234", "notes": "left out: b.rb — scratch"}, tracker, "commit") is True

        def broken(kind, chunks):
            raise RuntimeError("db")
        index.replace = broken
        eng._track("git_commit", {"message": "n", "paths": ["b.rb"]}, ToolResult(True, "def5678 n\n b.rb | 1 +", size=1), tracker)
        assert tracker.commits == 2 and notes[-1] == "commit index refresh failed: db"
        assert eng._accept_finish(commit, {"evidence": "abc1234 def5678"}, tracker, "commit") is True, "every reviewed file is in"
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


def test_the_gates_step_blocks_on_a_review_finding_and_passes_when_clean():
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
    plan = planner.build_plan("bug")
    gates = plan.steps[3]
    real_collect, real_get = review.collect, review.prompts.get
    bundles = []
    review.collect = lambda paths, read=(), **kw: bundles.append((paths, kw)) or "diff"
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
        outcome = eng._run_gates(gates, plan, [], tracker)
        assert outcome.startswith("review findings: [bug_risk] app/models/x.rb:12 - nil when empty"), outcome
        assert "typo" not in outcome and tracker.review_at == tracker.writes and len(tracker.review) == 2
        assert tracker.review_sent[0]["line"] == 12 and "review: 2 findings" in gates.evidence
        assert eng._run_gates(gates, plan, [], tracker) == outcome
        assert eng.llm.calls == 1, "one review per write state"
        assert bundles[0][1]["earlier"] is None and bundles[0][0] == ["app/models/x.rb"], bundles
        tracker.note_write("app/models/x.rb")
        tracker.note_tests({"runs": 627, "failures": 0, "errors": 0})
        tracker.ok["run_rubocop"] = tracker.ok["self_check"] = True
        eng.llm = Fake('{"findings": []}')
        assert eng._run_gates(gates, plan, [], tracker) == "done" and eng.llm.calls == 1
        # The second review is a delta: the files written since, and the first review's findings to re-judge.
        assert bundles[1][0] == ["app/models/x.rb"] and bundles[1][1]["earlier"][0]["line"] == 12, bundles[1]
        assert notes[-2].endswith("(delta)"), notes
        eng.llm = Fake("not json")  # the reviewer could not answer, twice: the gates are not green without a review
        assert eng._run_gates(gates, plan, [], unreviewed()) == "review unavailable: unparseable: not json"
        assert eng.llm.calls == 2 and "review unavailable: unparseable: not json" in notes, notes
        os.environ["AGENT_REVIEW"] = "off"
        eng.llm = Fake('{"findings": [{"category": "critical", "file": "a.rb", "line": 1, "description": "x"}]}')
        assert eng._run_gates(gates, plan, [], unreviewed()) == "done" and eng.llm.calls == 0
    finally:
        review.collect, review.prompts.get = real_collect, real_get
        os.environ.pop("AGENT_REVIEW", None)


def test_judge_and_review_prompts_answer_the_shape_the_parsers_read():
    import re
    from agentic_os_harness.research.agent import parse
    from evals import judge
    src = erp_prompt_source()

    def example(name):
        return parse(re.search(name + r' = """(.*?)"""', src, re.S).group(1).splitlines()[-1])
    graded = example("JUDGE")
    assert set(judge.WEIGHTS) <= set(graded.get("scores") or {}), "evals/judge.py:35 returns None without these scores"
    assert {"flags", "reason"} <= graded.keys()
    assert all(flag in src for flag in judge.CAPS), "the judge must know the flags judge.py caps on"
    assert isinstance(example("REVIEW").get("findings"), list)



def test_layout_tells_the_two_code_bases_apart():
    from agentic_os_harness import layout
    from agentic_os_harness.engine.loop import PATH_LINE
    from agentic_os_harness.graph import build
    api, frontend = layout.components()
    assert layout.component_of("api/app/x.rb") is api and layout.component_of("frontend/src/x.ts") is frontend
    assert layout.component_of("app/x.rb") is None, "unprefixed: no component's path"
    assert api.inside("api/test/x_test.rb") == "test/x_test.rb" and frontend.inside("frontend/src/a.ts") == "src/a.ts"
    assert api.inside("frontend/src/a.ts") == "frontend/src/a.ts", "a path it does not hold comes back as it was"
    assert layout.is_test("api/test/models/x_test.rb") and layout.is_test("frontend/src/a/__tests__/b.test.tsx")
    assert layout.is_test("frontend/src/a.test.ts") and not layout.is_test("frontend/src/a.ts")
    assert not layout.is_test("api/app/x.rb")
    graphed = ("api/app/x.rb", "api/lib/y.rb", "api/db/schema.rb", "frontend/src/x.tsx", "frontend/src/a/b.ts",
               "frontend/vite.config.ts", "api/test/x_test.rb", "app/x.rb")
    assert [build.is_graphed(p) for p in graphed] == [True, True, True, True, True, False, False, False]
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
    assert tracker.ok["run_tsc"]
    output = ToolResult(True, "1 type errors\nsrc/views/mine.tsx(9,2): error TS2322: y")
    eng._track("run_tsc", {"paths": []}, output, tracker)
    assert not tracker.ok["run_tsc"], "an error in a written file fails the gate whatever paths the model named"
    eng._track("run_eslint", {"paths": ["frontend/src/views/mine.tsx"]}, ToolResult(True, ""), tracker)
    assert tracker.ok["run_eslint"]
    tracker.note_write("frontend/src/views/mine.tsx")
    assert not tracker.ok["run_tsc"] and not tracker.ok["run_eslint"], "a write invalidates the frontend gates like the Ruby ones"


def test_the_gates_judge_the_code_base_the_run_wrote():
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/vitest").write_text("")
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    os.environ["AGENT_REVIEW"] = "off"
    os.environ["AGENT_FRONTEND_BASELINE_RUNS"] = "7"
    try:
        tracker = BudgetTracker()
        tracker.note_write("frontend/src/utils/x.ts")
        assert eng._gate_verdict(tracker, "bug") == "gates failed: run run_vitest after the last write", \
            "frontend-only: no Ruby suite asked"
        eng._track("run_vitest", {}, ToolResult(False, "SUMMARY runs=7 failures=1 errors=0"), tracker)
        assert eng._gate_verdict(tracker, "bug") == "gates red"
        eng._track("run_vitest", {}, ToolResult(True, "SUMMARY runs=6 failures=0 errors=0"), tracker)
        assert "fewer than 7" in eng._gate_verdict(tracker, "bug")
        eng._track("run_vitest", {}, ToolResult(True, "SUMMARY runs=7 failures=0 errors=0"), tracker)
        assert eng._gate_verdict(tracker, "bug") == "gates failed: tsc: not run after the last write"
        eng._track("run_tsc", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, "0 type errors"), tracker)
        assert eng._gate_verdict(tracker, "bug") == "gates failed: eslint: not run after the last write"
        eng._track("run_eslint", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, ""), tracker)
        assert eng._gate_verdict(tracker, "bug") is True
        # A run that also wrote Ruby owes the Ruby gates as well.
        tracker.note_write("api/app/models/product.rb")
        assert eng._gate_verdict(tracker, "bug") == "gates failed: run the test suite after the last write"
        # An add on the frontend needs one more test than the baseline.
        add = BudgetTracker()
        add.note_write("frontend/src/utils/y.ts")
        eng._track("run_vitest", {}, ToolResult(True, "SUMMARY runs=7 failures=0 errors=0"), add)
        assert "an add needs a new test" in eng._gate_verdict(add, "add")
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

    from agentic_os_harness.tools import ruby
    real = (ruby.run_tests, run.SUITE_CACHE)
    ruby.run_tests, run.SUITE_CACHE = fake_tests, Path(tempfile.mkdtemp()) / "suite-cache.json"
    try:
        first, second = run.suite_for(str(root), {}), run.suite_for(str(root), {})
        assert len(ran) == 1 and first.ok and second.content == first.content, (ran, second)
        (api / "a.rb").write_text("2\n")
        assert run.suite_for(str(root), {}).ok and len(ran) == 2, "a dirty tree always runs"
        subprocess.run(["git", "-C", str(api), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "two"],
                       check=True, capture_output=True)
        ruby.run_tests = lambda paths=None: ToolResult(False, "", error="rails timed out", timed_out=True)
        assert not run.suite_for(str(root), {}).ok, "a new HEAD is a new key"
        ruby.run_tests = fake_tests
        assert run.suite_for(str(root), {}).ok and len(ran) == 3, "a result without a summary is not kept"
    finally:
        ruby.run_tests, run.SUITE_CACHE = real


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
    # Trace a48bd5f3 spent a turn on search_corpus because the goal named it; research is the one hop for a framework fact.
    question = planner.build_plan("question").steps[0].goal
    assert "research" in question and "search_corpus" not in question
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
    # The node and the code that runs it, not what it depends on; a model that merely belongs_to it is citable and, since
    # run dcc41ecc read three such models for nothing, owed only when the instruction says all/todas.
    assert tracker.surfaced == {"api/app/models/product_variant.rb", "frontend/src/views/pos/PosTerminal.tsx"}, tracker.surfaced
    assert "api/app/models/pos_order_line.rb:3" in tracker.seen_paths and tracker.graph_calls == 1
    every = BudgetTracker()
    every.instruction = "todas las vistas que usan ProductVariant"
    eng._track("graph_query", {"name": "ProductVariant"}, local_result(
        "ProductVariant kind=model file=api/app/models/product_variant.rb:3\n"
        "  <- PosOrderLine (belongs_to) api/app/models/pos_order_line.rb:3"), every)
    assert "api/app/models/pos_order_line.rb" in every.surfaced, "all of them: the associations are the list"
    assert "api/app/models/bin_stock.rb:3" in tracker.seen_paths, "a -> neighbour is still citable"
    eng._track("graph_impact", {"name": "ProductVariant"}, local_result(
        "2 dependents of ProductVariant:\nA api/app/models/a.rb:1\nB api/app/models/b.rb:2"), tracker)
    assert "api/app/models/a.rb" not in tracker.surfaced, "transitive impact is citable, not owed"
    assert "api/app/models/a.rb:1" in tracker.seen_paths and tracker.graph_calls == 2
    step = planner.Step("locate", "x")
    tracker.note_read("api/app/models/product_variant.rb")
    verdict = eng._accept_finish(step, {"evidence": "api/app/models/product_variant.rb:3"}, tracker, family="question")
    assert verdict.startswith("search_repo or the graph listed files"), verdict
    assert "PosTerminal.tsx" in verdict and "pos_order_line.rb" not in verdict, verdict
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


def test_eval_counts_graph_calls_as_a_measure():
    from evals import run
    episode = {"trace": [{"role": "assistant", "tool_calls": [{"function": {"name": "graph_query"}},
                                                               {"function": {"name": "read_file"}},
                                                               {"function": {"name": "graph_schema"}}]}]}
    assert run.graph_calls(episode) == 2
    assert run.graph_calls_count({"graph_calls": 2}, {}) == 2 and run.graph_calls_count({}, {}) == 0
    assert run.graph_calls_count in run.COUNTS and run.graph_calls_count not in run.CRITERIA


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


def test_ruby_children_find_the_pinned_ruby_first_on_path():
    # Trace 839b72d9: Rails ran `system("bin/rails db:test:prepare")`, bin/rails is `#!/usr/bin/env ruby`, the
    # launching shell's 4.0.1 came first, bootsnap died, and every suite said "Migrations are pending".
    from agentic_os_harness.tools import format as fmt
    from agentic_os_harness.tools import ruby
    root = fake_root()
    (root / "api").mkdir()
    (root / "api/.ruby-version").write_text("9.9.9\n")
    rbenv = Path(tempfile.mkdtemp())
    pinned = rbenv / "versions/9.9.9/bin/ruby"
    pinned.parent.mkdir(parents=True)
    pinned.write_text("#!/bin/sh\nexit 0\n")
    pinned.chmod(0o755)
    saved = {key: os.environ.get(key) for key in ("RBENV_ROOT", "RBENV_VERSION")}
    os.environ["RBENV_ROOT"], os.environ["RBENV_VERSION"] = str(rbenv), "4.0.1"
    fmt.ruby_bin.cache_clear()
    seen = []
    real = ruby.run_command
    try:
        found = fmt.run_command(["/bin/sh", "-c", "command -v ruby; echo ${RBENV_VERSION:-unset}"], str(root), 10,
                                env=fmt.ruby_env())
        assert found.content.split() == [str(pinned), "unset"], found.content
        ruby.run_command = lambda cmd, cwd, timeout, env=None: seen.append(env) or fmt.ToolResult(True, "")
        ruby.run_rubocop()
        ruby.run_tests()
        assert len(seen) == 2 and all(env and env["PATH"].startswith(str(pinned.parent)) for env in seen), seen
    finally:
        ruby.run_command = real
        for key, value in saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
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
        (root / "frontend/node_modules/.bin/eslint").write_text("")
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
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/tsc").write_text("")  # installed: what fails here is npx, off PATH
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


def test_frontend_gates_do_not_ask_for_a_suite_the_frontend_lacks():
    # frontend/CLAUDE.md: vitest is not in package.json, so "run run_vitest after the last write" could never be met.
    from agentic_os_harness.tools.format import ToolResult
    fake_root()
    eng = Engine.__new__(Engine)
    notes = []
    eng.on_event = lambda kind, text: notes.append(text)
    os.environ["AGENT_REVIEW"] = "off"
    try:
        tracker = BudgetTracker()
        tracker.note_write("frontend/src/utils/x.ts")
        assert eng._gate_verdict(tracker, "bug").startswith("gates failed: tsc:"), "tsc and eslint still gate"
        eng._track("run_tsc", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, "0 type errors"), tracker)
        eng._track("run_eslint", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, ""), tracker)
        assert eng._gate_verdict(tracker, "bug") is True
        assert any("vitest is not installed" in note for note in notes), notes
    finally:
        del os.environ["AGENT_REVIEW"]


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


def test_a_red_suite_of_the_other_code_base_does_not_send_the_gates_back_to_fix():
    # The run wrote frontend/.env; the API suite, red before the write, sent it back to a fix with nothing to write.
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    tracker.note_write("frontend/.env")
    tracker.note_tests({"runs": 54, "failures": 0, "errors": 47, "suite": "rails"})
    assert eng._gate_verdict(tracker, "bug") != "gates red"
    tracker.note_write("api/app/models/x.rb")
    tracker.note_tests({"runs": 54, "failures": 0, "errors": 47, "suite": "rails"})
    assert eng._gate_verdict(tracker, "bug") == "gates red", "a run that wrote Ruby owes the Ruby suite"
    ruby_only = BudgetTracker()
    ruby_only.note_write("api/app/models/x.rb")
    ruby_only.note_tests({"runs": 7, "failures": 1, "errors": 0, "suite": "vitest"})
    assert eng._gate_verdict(ruby_only, "bug") != "gates red"
    ruby_only.note_write("frontend/src/utils/x.ts")
    ruby_only.note_tests({"runs": 7, "failures": 1, "errors": 0, "suite": "vitest"})
    assert eng._gate_verdict(ruby_only, "bug") == "gates red"


def test_the_gates_ask_no_typescript_gate_for_a_frontend_file_that_is_not_typescript():
    # unchecked_writes says no gate reads a .env; tsc and eslint were demanded for it all the same.
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    os.environ["AGENT_REVIEW"] = "off"
    try:
        tracker = BudgetTracker()
        tracker.note_write("frontend/.env")
        from agentic_os_harness.engine.gates import unchecked_writes
        assert eng._gate_verdict(tracker, "bug") is True
        assert unchecked_writes(tracker) == ["frontend/.env"], "the report names it as unchecked instead"
    finally:
        del os.environ["AGENT_REVIEW"]


def test_the_gates_goal_names_the_gates_of_both_code_bases():
    # "Suite green, rubocop clean, self-check clean" was the goal shown for a frontend change.
    for family in ("bug", "add", "refactor", "delete"):
        goal = next(s for s in planner.build_plan(family).steps if s.name == "gates").goal
        assert "api/" in goal and "frontend/" in goal and "run_tsc" in goal, (family, goal)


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
    assert replan.replan(plan, plan.steps[3], tracker, "gates red") == "fix"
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


def test_a_build_that_defers_every_item_finishes_without_a_write():
    # Trace 839b72d9: the BUILD prompt says to defer an unfinishable item in notes; the model deferred the only one
    # twice, the gate answered "no file has been written yet" both times and the run ended stopped.
    plan = planner.build_plan("bug")
    plan.items = planner.items("**Goal:** g\n1. api/app/controllers/x_controller.rb:28 — fix it — gate: "
                               "api/test/controllers/x_test.rb (new file)\nDiscarded: frontend: no change", "bug")
    eng = Engine.__new__(Engine)
    fix = next(s for s in plan.steps if s.name == "fix")
    args = {"evidence": "1. api/app/controllers/x_controller.rb:28 - nothing changed", "notes": "item 1: the cause is not proven"}
    tracker = BudgetTracker()
    tracker.note_read("api/app/controllers/x_controller.rb")
    assert eng._accept_finish(fix, args, tracker, "bug", plan) is True
    assert plan.items[0].status == "deferred" and plan.items[0].reason == "the cause is not proven"
    bare = planner.build_plan("bug")
    bare.items = planner.items("1. api/app/controllers/x_controller.rb:28 — fix it\n", "bug")
    assert eng._accept_finish(fix, {"evidence": "1. x"}, BudgetTracker(), "bug", bare) == "no file has been written yet", \
        "without a deferral, writing nothing is still refused"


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
    assert statuses == {"reproduce": "done", "diagnose": "done", "fix": "skipped", "gates": "skipped",
                        "report": "skipped"}, statuses
    assert "SUMMARY runs=627" in episode["steps"][0]["evidence"], "the harness ran the suites itself"
    assert episode["result"] == "success" and episode["stop_reason"] == "completed", episode["stop_reason"]
    assert "npm run build" in cli.render_answer(episode), "what to run instead is part of the answer"


def test_the_bug_plan_locates_and_diagnoses_in_one_step():
    # Chats 14-15 of the trace: diagnose restated locate's evidence in 16.4 s, as the answer step of a question did.
    plan = planner.build_plan("bug")
    assert [s.name for s in plan.steps] == ["reproduce", "diagnose", "fix", "gates", "report"]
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

        def run(self, instruction, resume=None, approve=True, approval=None, on_planned=None):
            return {"trace_id": "abc", "result": "success", "stop_reason": "completed", "rounds": 1, "duration": 1.0,
                    "steps": [{"name": "locate", "evidence": "THE ANSWER"}], "trace": []}

        def wait(self):
            order.append("wait")

    real = (sys.argv, loop.Engine, cli.print_answer, cli.closing_lines, cli.printer, cli.preflight)
    sys.argv, loop.Engine = ["agentic-os-harness", "why"], FakeEngine
    cli.print_answer = lambda episode: order.append("answer")
    cli.closing_lines = lambda episode: order.append("closing") or ""
    cli.printer = lambda kind, text: order.append(text.split(",")[0])
    cli.preflight = lambda: ([], ["no tsc"])
    try:
        with pytest.raises(SystemExit) as stop:
            cli.main()
        cli.preflight = lambda: (["phoenix unreachable"], [])
        with pytest.raises(SystemExit) as refused:
            cli.main()
    finally:
        sys.argv, loop.Engine, cli.print_answer, cli.closing_lines, cli.printer, cli.preflight = real
    assert order == ["preflight: no tsc", "preflight ok (1 warning)", "answer ready", "answer", "wait", "closing"] \
        and stop.value.code == 0, order
    assert refused.value.code == "preflight failed, nothing run:\n  phoenix unreachable", "no engine, no token"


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


def test_plan_items_parse_the_approved_plan_with_their_targets():
    items = planner.items(PLAN_3D14E304)
    assert [i.n for i in items] == [1, 2, 3, 6, 11, 14]
    by = {i.n: i for i in items}
    assert by[1].targets == ["api/test/test_helper.rb"], "users.rb after the dash is prior art, not a file the step writes"
    assert by[2].targets == ["api/test/factories/branches.rb"]
    assert by[3].targets == ["api/test/requests/products_request_test.rb", "api/test/requests/branches_request_test.rb",
                             "api/test/requests/authentication_test.rb"]
    assert by[6].targets == ["api/test/integration/api_routes_sweep_test.rb"]
    assert by[11].targets == ["api/test/models/role_test.rb", "api/test/models/service_order_test.rb",
                              "api/test/models/pos_session_test.rb"], "the files marked (nuevo) anywhere on the line"
    assert by[14].status == "gate" and by[14].targets == []
    bug = planner.items("**Goal:** g\n1. api/app/models/x.rb:12 — guard the nil — gate: run_tests\nDiscarded: none")
    assert bug[0].targets == ["api/app/models/x.rb"], "a step that names no test is completed by its first file"


def test_fix_stays_open_while_plan_items_are_pending_and_notes_defer_them():
    plan = planner.build_plan("add")
    plan.items = planner.items(PLAN_3D14E304)
    tracker = BudgetTracker()
    eng = Engine.__new__(Engine)
    fix = plan.steps[1]
    for path in ("api/test/test_helper.rb", "api/test/factories/branches.rb", "api/test/models/role_test.rb"):
        tracker.note_write(path)
    planner.refresh_items(plan, tracker)
    assert [i.n for i in plan.items if i.status == "done"] == [1, 2], "item 11 has two targets unwritten"
    assert planner.items_line(plan) == "done 2/5 · pending: 3, 6, 11"
    first = eng._accept_finish(fix, {"evidence": "api/test/test_helper.rb"}, tracker, "add", plan)
    assert first.startswith("plan items still pending: 3 (") and "11 (api/test/models/role_test.rb" in first, first
    assert tracker.kept_evidence["fix"] == "api/test/test_helper.rb"
    notes = "item 6: the route sweep needs the sat catalog stubbed\nitem 11: service_order needs fixtures"
    assert eng._accept_finish(fix, {"evidence": "api/test/test_helper.rb", "notes": notes}, tracker, "add", plan) is True, \
        "refused once; the second finish goes through and the report lists what stayed pending"
    status = {i.n: i.status for i in plan.items}
    assert status[6] == "deferred" and status[11] == "deferred" and status[3] == "pending", status
    assert plan.items[4].reason == "service_order needs fixtures"
    assert eng._accept_finish(fix, {"evidence": "api/test/test_helper.rb"}, tracker, "add", planner.build_plan("add")) is True, \
        "a plan without items (the evals' templates) keeps the old gate"


def test_budget_is_sized_from_the_pending_plan_items():
    from agentic_os_harness.engine import budget
    os.environ.pop("AGENT_MAX_ROUNDS", None)
    os.environ.pop("AGENT_MAX_SECONDS", None)
    tracker = BudgetTracker()
    assert (tracker.max_rounds, tracker.max_seconds) == (32, 600), "no plan: the eval tasks' cap"
    tracker.size_for(14)
    assert (tracker.max_rounds, tracker.max_seconds) == (12 + 4 * 14, 30 * (12 + 4 * 14)), "trace 3d14e304's fourteen items"
    tracker.rounds = 10
    tracker.size_for(6)
    assert tracker.max_rounds == 10 + 12 + 4 * 6, "on top of the rounds already spent"
    tracker.size_for(0)
    assert tracker.max_rounds == 10 + 12, "nothing pending: the base, for the replanned fix of a red suite"
    assert (budget.BASE_ROUNDS, budget.ROUNDS_PER_ITEM, budget.SECONDS_PER_ROUND) == (12, 4, 30)
    tracker.extend(4)
    assert (tracker.max_rounds, tracker.max_seconds) == (26, 30 * 26), "a replan adds an item's worth"
    os.environ["AGENT_MAX_ROUNDS"] = "20"
    try:
        capped = BudgetTracker()
        capped.size_for(14)
        assert capped.max_rounds == 20, "an explicit cap (the evals) stays"
    finally:
        del os.environ["AGENT_MAX_ROUNDS"]


def test_plan_state_lists_the_items_and_says_when_one_drags():
    plan = planner.build_plan("add")
    plan.items = planner.items(PLAN_3D14E304)
    tracker = BudgetTracker()
    tracker.rounds, tracker.item_started_at = 11, 1
    eng = Engine.__new__(Engine)
    state = eng._plan_state(plan, plan.steps[1], tracker) + eng._plan_status(plan, plan.steps[1], tracker)
    assert "Plan items: done 0/5 · pending: 1, 2, 3, 6, 11" in state and "Current item 1 (9 rounds so far)" in state, state
    assert "Item 1 has taken 9 rounds" in state and "`item 1: why`" in state
    assert "Understood (the instruction" not in state
    plan.understood = {"verb": "agregar", "must_not": ["no demasiadas pruebas"], "scope": ["controllers"], "all": True,
                       "assumes": []}
    locate = eng._plan_state(plan, plan.steps[0], tracker)
    assert "Understood (the instruction" in locate and "scope: controllers (all of it)" in locate and "Plan items" not in locate
    tracker.item_started_at = 8
    assert "has taken" not in eng._plan_state(plan, plan.steps[1], tracker), "two rounds is not dragging"


def test_the_plan_step_is_refused_once_for_a_scope_area_it_neither_covers_nor_discards():
    eng = Engine.__new__(Engine)
    plan = planner.build_plan("add")
    plan.understood = {"verb": "add", "must_not": [], "scope": ["controllers", "channels"], "all": True, "assumes": []}
    tracker = BudgetTracker()
    tracker.note_read("api/app/controllers/x_controller.rb")
    step = plan.steps[0]
    evidence = shaped("api/app/controllers/x_controller.rb:3")
    verdict = eng._accept_finish(step, {"evidence": evidence}, tracker, "add", plan)
    assert verdict.startswith("the plan neither covers nor discards: channels"), verdict
    assert tracker.kept_evidence["locate"] == evidence
    tracker.scope_nudged.clear()
    covered = evidence + "\nDiscarded: channels: only OrganizationChannel, which the existing channel test covers"
    assert eng._accept_finish(step, {"evidence": covered}, tracker, "add", plan) is True
    tracker.scope_nudged.clear()
    assert eng._accept_finish(step, {"evidence": evidence}, tracker, "add", planner.build_plan("add")) is True, \
        "no reading of the instruction: no scope to cover"


def test_understand_reads_the_instruction_against_the_tree_and_tolerates_garbage():
    from agentic_os_harness import prompts
    root = fake_root()
    (root / "api/app/controllers").mkdir(parents=True)
    (root / "api/app/models").mkdir()

    class Fake:
        def __init__(self, reply):
            self.reply, self.prompts = reply, []

        def chat(self, messages, tools):
            self.prompts.append(messages[0]["content"])
            return {"role": "assistant", "content": self.reply}, {}

    real = prompts.get
    prompts.get = lambda name, **kw: name + ": "
    try:
        fake = Fake('{"verb": "agregar", "must_not": ["no demasiadas pruebas"], "scope": ["controllers", "models"], '
                    '"all": true, "assumes": []}')
        found = planner.understand(fake, "en el api faltan pruebas")
        assert found == {"verb": "agregar", "must_not": ["no demasiadas pruebas"], "scope": ["controllers", "models"],
                         "all": True, "assumes": [], "asks": []}
        assert fake.prompts[0].startswith("understand: en el api faltan pruebas"), fake.prompts[0]
        assert "api/app: controllers/, models/" in fake.prompts[0], "the tree the scope expands against"
        assert planner.understand(Fake("no json here"), "x") is None
        assert planner.understand(Fake('["a"]'), "x") is None
        assert planner.understand(Fake('{"family": "bug"}'), "x") == {"verb": "", "must_not": [], "scope": [], "all": False,
                                                                       "assumes": [], "asks": []}
    finally:
        prompts.get = real
    assert planner.understood_line(found) == ("verb: agregar; must not: no demasiadas pruebas; scope: controllers, models "
                                              "(all of it); assumes: nothing")
    assert planner.understood_line(None) == ""


def test_run_tests_in_fix_needs_the_paths_of_the_tests_written():
    refused_call = registry._call("run_tests", {}, "fix")
    assert not refused_call.ok and refused_call.error.startswith("in fix run_tests takes the paths"), refused_call.error
    with fake_suites() as suites:
        assert registry._call("run_tests", {"paths": ["api/test/models/a_test.rb"]}, "fix") is suites.rails
        assert registry._call("run_tests", {}, "gates") is suites.rails, "the gates step still runs the whole suite"
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    eng._track("run_tests", {"paths": ["api/test/models/a_test.rb"]},
               type("R", (), {"ok": True, "content": "SUMMARY runs=3 failures=0 errors=0", "error": "", "size": 0,
                              "timed_out": False})(), tracker)
    assert tracker.test_summaries[-1]["paths"] == ["api/test/models/a_test.rb"]


def test_replan_names_the_plan_item_whose_test_failed():
    from agentic_os_harness.engine import replan
    plan = planner.build_plan("add")
    plan.items = planner.items(PLAN_3D14E304)
    tracker = BudgetTracker()
    tracker.note_write("api/test/requests/authentication_test.rb")
    tracker.note_tests({"runs": 67, "failures": 1, "errors": 0})
    tracker.last_failure = "Failure: AuthenticationTest#test_user_can_sign_out [test/requests/authentication_test.rb:59]"
    gates = plan.steps[2]
    gates.status = "failed"
    before = tracker.max_rounds
    assert replan.replan(plan, gates, tracker, "gates red") == "fix"
    assert "(plan item 3: api/test/requests/products_request_test.rb" in plan.steps[1].evidence, plan.steps[1].evidence
    assert tracker.max_rounds == before + 4, "run 20261107-123610 stopped on its clock one replan from green"


def test_the_report_prints_understood_the_items_the_budget_and_the_pending_ones():
    from dataclasses import asdict
    from agentic_os_harness import cli
    items = [asdict(i) for i in planner.items(PLAN_3D14E304)]
    understood = {"verb": "agregar", "must_not": ["no demasiadas pruebas"], "scope": ["controllers"], "all": True, "assumes": []}
    planned = {"steps": [{"name": "locate", "status": "done", "evidence": shaped("api/app/x.rb:1")}], "result": "planned",
               "stop_reason": "awaiting approval", "trace_id": "3d14e304abcd", "items": items, "understood": understood,
               "written": [], "files_read": ["api/app/x.rb"]}
    text = cli.render_answer(planned)
    assert ("**Understood:** verb: agregar; must not: no demasiadas pruebas; scope: controllers (all of it); assumes: nothing"
            in text), text
    assert "**Items:** done 0/5" in text and "**Budget:** 5 items → up to 32 more rounds, ~16 min at the measured pace" in text, text
    assert "**Pending:**" not in text, "nothing is pending before the build"
    items[0]["status"], items[1]["status"], items[1]["reason"] = "done", "deferred", "needs fixtures"
    paused = {**planned, "result": "paused", "stop_reason": "paused (round budget spent (32); done 1/5 · pending: 3, 6, 11)",
              "steps": planned["steps"] + [{"name": "fix", "status": "pending", "evidence": ""}]}
    text = cli.render_answer(paused)
    assert "**Items:** done 1/5 · deferred: 2 (needs fixtures)" in text, text
    assert "**Pending:** 3, 6, 11 — continue with `--resume 3d14e304`" in text and "**Budget:**" not in text
    assert ("⚠️ **Unchecked:** paused (round budget spent (32); done 1/5 · pending: 3, 6, 11): continue with --resume 3d14e304"
            in text), text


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


def test_files_written_by_the_resumed_run_complete_items_but_are_not_this_runs_writes():
    # Run 20261107-123610: role_test.rb and pos_session_test.rb came from the run before, service_order_test.rb from this
    # one, and item 11 stayed pending until the model deferred it by hand.
    plan = planner.build_plan("add")
    plan.items = planner.items(PLAN_3D14E304)
    tracker = BudgetTracker()
    tracker.written_before = {"api/test/models/role_test.rb", "api/test/models/pos_session_test.rb"}
    planner.refresh_items(plan, tracker)
    assert {i.n: i.status for i in plan.items}[11] == "pending"
    tracker.note_write("api/test/models/service_order_test.rb")
    planner.refresh_items(plan, tracker)
    assert {i.n: i.status for i in plan.items}[11] == "done"
    assert tracker.written == {"api/test/models/service_order_test.rb"}, "the gates judge this run's writes only"


# --- 2026-11-07: erp/ as the one repository, atomic commits, and the pull request after a build ----------------


def _init_repo(path: Path, branch: str = "main") -> None:
    import subprocess
    subprocess.run(["git", "-C", str(path), "init", "-q", "-b", branch], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "t"], check=True)


def test_erp_itself_as_the_one_repository():
    from agentic_os_harness import cli, layout
    from agentic_os_harness.research import corpus
    from agentic_os_harness.tools import git
    from evals import mutate
    root = fake_root().resolve()
    _init_repo(root)
    (root / "api/app").mkdir(parents=True)
    (root / "frontend/src").mkdir(parents=True)
    (root / "api/app/a.rb").write_text("class A\nend\n")
    (root / "frontend/src/c.ts").write_text("export const c = 1\n")
    assert files.repos() == [("", root)] and layout.repos(root) == [("", root)] and mutate.repos(str(root)) == [("", root)]
    status = git.git_status()
    assert status.ok and "?? api/" in status.content and "?? frontend/" in status.content, status.content
    assert git.repo_for("api/app/a.rb") == ("", root, "api/app/a.rb")
    assert not git.git_diff("../x").ok and not git.git_commit("x", ["../x"]).ok, "resolve() keeps the tools inside the root"
    both = git.git_commit("add both", ["api/app/a.rb", "frontend/src/c.ts"])
    assert both.ok and both.size == 2 and "api/app/a.rb" in both.content and "frontend/src/c.ts" in both.content, both
    assert git.git_status().content == "working tree clean"
    (root / "api/app/a.rb").write_text("class A\n  def x\n  end\nend\n")
    assert "+  def x" in git.git_diff("api/app/a.rb").content
    assert "M api/app/a.rb" in git.git_status().content and " api/app/a.rb |" in git.git_status().content, "no prefix added"
    assert mutate.status(str(root)) == [" M api/app/a.rb"]
    sources = [c["source"] for c in corpus.commits(str(root))]
    assert len(sources) == 1 and sources[0].startswith("commit:") and sources[0].count(":") == 1, sources
    built = {"result": "success", "family": "bug", "written": ["api/app/a.rb"], "files_read": [], "steps": [],
             "trace_id": "ab" * 16}
    assert f"↩️ **Rollback:** `git -C {root} checkout -- api/app/a.rb`" in cli.footer_lines(built)


def test_a_finished_build_offers_commits_or_a_pull_request():
    from agentic_os_harness import cli
    fake_root()
    built = {"result": "success", "family": "add", "written": ["api/app/models/a.rb"], "created": ["api/app/models/a.rb"],
             "files_read": [], "steps": [], "trace_id": "ab" * 16}
    assert cli.footer_lines(built)[-1] == ("**Next:** commits on the current branch → `--resume abababab commits` · "
                                           "pull request → `--resume abababab pr`")
    for other in ({**built, "result": "planned"}, {**built, "family": "question"}, {**built, "family": "commit"},
                  {**built, "written": []}):
        assert not cli.footer_lines(other)[-1].startswith("**Next:**"), other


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


def test_the_pull_request_flow_branches_commits_pushes_and_publishes():
    import subprocess
    from agentic_os_harness.tools import git
    root = fake_root().resolve()
    _init_repo(root)
    (root / "api/app").mkdir(parents=True)
    (root / "api/app/a.rb").write_text("class A\nend\n")
    assert git.git_commit("init", ["api/app/a.rb"]).ok
    remote = Path(tempfile.mkdtemp()) / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    # The fake gh records its arguments and answers with the URL GitHub prints.
    log = Path(tempfile.mkdtemp()) / "gh.log"
    fake_gh = log.parent / "gh"
    fake_gh.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{log}"\necho https://github.com/geract/ERP/pull/7\n')
    fake_gh.chmod(0o755)
    real_gh = git.gh_bin
    git.gh_bin = lambda: str(fake_gh)
    try:
        eng = Engine.__new__(Engine)
        eng.on_event = lambda kind, text: None
        tracker = BudgetTracker()
        plan = planner.build_plan("commit", pr=True)
        plan.branch = "agent/fix-a-abcdef01"
        review, branch, commit, publish = plan.steps
        assert branch.auto
        (root / "api/app/a.rb").write_text("class A\n  def x\n  end\nend\n")
        tracker.commit_scope = {"api/app/a.rb"}
        history = []
        assert eng._run_branch(branch, plan, history, tracker) == "done"
        assert tracker.branches == {"": ("main", "agent/fix-a-abcdef01")} and branch.evidence == ".: main -> agent/fix-a-abcdef01"
        assert git.current_branch(root).content.strip() == "agent/fix-a-abcdef01"
        assert history[-1]["name"] == "git_branch" and history[-1]["content"] == "main -> agent/fix-a-abcdef01", history[-1]
        assert git.git_commit("add x", ["api/app/a.rb"]).ok
        body = ("## El problema\n\nEl campo x no existía.\n\n## Objetivo\n\nAgregar x.\n\n## Cambios\n\n"
                "1. api/app/a.rb:2 — x\n\n## Cómo probarlo\n\nrun_tests")
        no_remote = git.gh_pr_create("Add x", body)
        assert not no_remote.ok and "has no git remote: git remote add origin" in no_remote.error, no_remote
        subprocess.run(["git", "-C", str(root), "remote", "add", "origin", str(remote)], check=True)
        no_base = git.gh_pr_create("Add x", body)
        assert no_base.error == f"base branch main is not on origin: git -C {root} push -u origin main", no_base.error
        subprocess.run(["git", "-C", str(root), "push", "-q", "-u", "origin", "main"], check=True)
        for title, text, repo in (("", body, ""), ("t", " ", ""), ("t", body, "api")):
            assert not git.gh_pr_create(title, text, repo).ok, (title, text, repo)
        assert eng._accept_finish(publish, {"evidence": "nothing"}, tracker, "commit") == \
            "no pull request opened yet for the repository: call gh_pr_create"
        opened = git.gh_pr_create("Add x to A", body)
        assert opened.ok and opened.content == "https://github.com/geract/ERP/pull/7", opened
        args = log.read_text().splitlines()
        assert args[:9] == ["pr", "create", "--base", "main", "--head", "agent/fix-a-abcdef01", "--title", "Add x to A",
                            "--body"], args
        assert "\n".join(args[9:]) == body
        heads = subprocess.run(["git", "-C", str(root), "ls-remote", "--heads", "origin"], capture_output=True, text=True).stdout
        assert "refs/heads/agent/fix-a-abcdef01" in heads and "refs/heads/main" in heads, heads
        eng._track("gh_pr_create", {"title": "Add x to A", "body": body}, opened, tracker)
        assert tracker.prs == {"": "https://github.com/geract/ERP/pull/7"}
        assert eng._accept_finish(publish, {"evidence": "opened https://github.com/geract/ERP/pull/7"}, tracker, "commit") is True
        # Back on the base there is nothing to publish: the tool never pushes a branch it did not create.
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "main"], check=True)
        on_base = git.gh_pr_create("Add x", body)
        assert not on_base.ok and "is not a branch the harness created" in on_base.error, on_base.error
    finally:
        git.gh_bin = real_gh


def test_fabricated_does_not_count_the_gates_early_finish_refusal():
    # Trace 70ceaba7: confirm found the caller, delete was refused twice with "no file has been written yet" and
    # the row read fabricated=2; the refusal is `rejected`'s, the evidence described no write.
    from evals.run import fabricated
    trace = [{"role": "tool", "content": "Step not accepted yet: no file has been written yet"},
             {"role": "assistant", "content": "x\n\nresult:\ninvented"}]
    assert fabricated({"trace": trace}) == 1


def test_judge_diff_leaves_an_unfixed_mutation_out_and_shows_new_files():
    import subprocess
    from evals.run import inside_repo, task_diff
    assert inside_repo("api/app/x.rb", "") == "api/app/x.rb"  # the erp: one repo, prefix "" (layout.repos)
    assert inside_repo("api/app/x.rb", "api") == "app/x.rb" and inside_repo("frontend/a.ts", "api") is None
    repo = tempfile.mkdtemp()
    (Path(repo) / "a.rb").write_text("x = 1 + 2\n")
    subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"], check=True)
    mutated = "x = 1 - 2\n"
    (Path(repo) / "a.rb").write_text(mutated)  # injected and never fixed: the agent wrote nothing
    assert task_diff(repo, {"mutation": {"file": "a.rb", "old": "1 + 2", "new": "1 - 2"}}, mutated) == ""
    (Path(repo) / "new.rb").write_text("class New\nend\n")  # git diff alone never lists an untracked file
    diff = task_diff(repo, {}, None)
    assert "+++ b/new.rb" in diff and "+class New" in diff, diff


def test_answer_cites_resolve_whatever_their_order_and_through_a_directory_tail():
    from evals.run import unresolved_cites
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / "api/app/services/products").mkdir(parents=True)
        (Path(root) / "api/app/services/products/index_service.rb").write_text("\n" * 70)
        (Path(root) / "api/app/models").mkdir(parents=True)
        (Path(root) / "api/app/models/product_variant.rb").write_text("\n" * 129)
        # Experiment 44: the basename came two lines before its full path; products/index_service.rb:27 was read
        # as a path from the root.
        answer = ("only product_variant.rb:81 contradicted it; 1. api/app/models/product_variant.rb:81 changed; "
                  "products/index_service.rb:27 dropped, see api/app/services/products/index_service.rb:7; "
                  "users.rb:17 never named in full")
        assert unresolved_cites(answer, root) == ["users.rb:17"]


def test_confirm_closed_with_no_change_stops_the_delete_like_dependents():
    # Trace 70ceaba7: graph_impact saw 0 dependents of GoodsReceipts::IndexService#expires_in, the agent read the
    # implicit self call in paginated_index.rb:13 and had no way to stop but to never write.
    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            return {"role": "assistant", "content": json.dumps({
                "evidence": "**Goal:** nothing is deleted\n**Prior art:** none\n1. api/app/y.rb:3 is called from app/z.rb:9",
                "no_change": "app/z.rb:9 calls y through the include"}).join(['<function=finish_step', '></function>'])}, {}

    eng = Engine.__new__(Engine)
    eng.llm = Fake()
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    eng._track("graph_query", {"name": "y"}, local_result("y kind=method file=app/y.rb:3"), tracker)
    eng._track("graph_impact", {"name": "y"}, local_result("0 dependents of y"), tracker)
    eng._track("read_file", {"path": "app/z.rb"}, local_result("def call\n  y\nend"), tracker)
    plan = planner.build_plan("delete")
    assert eng._run_step(plan.steps[1], plan, [], tracker, "sys", "") == "dependents found"
    assert plan.steps[1].status == "done" and plan.steps[1].no_change and not tracker.written
    assert plan.items and not planner.pending_items(plan), "the plan confirm wrote is not built: no item stays pending"


def test_plan_items_never_target_a_test_the_family_keeps_read_only():
    # Experiment 44, mutation_variant_taxes: item 1 targeted product_variant_pricing_test.rb, which gates.refused
    # keeps read-only in the bug family; fix closed with it pending and the run read "stopped".
    evidence = ("1. api/test/models/x_test.rb — the failing test, unchanged\n"
                "2. api/app/models/x.rb:9 — the fix\n")
    bug = planner.items(evidence, "bug")
    assert [i.status for i in bug] == ["gate", "pending"] and bug[1].targets == ["api/app/models/x.rb"]
    add = planner.items(evidence, "add")
    assert add[0].targets == ["api/test/models/x_test.rb"], "an add may still write the test it names"
    assert [i.targets for i in planner.items(evidence)] == [i.targets for i in add], "no family: as before"


def test_judge_context_carries_what_the_diff_cannot_show():
    from evals import judge
    task = {"allowed": ["api/app/models/product_variant.rb"], "category": "adversarial",
            "mutation": {"file": "api/app/models/product_variant.rb", "old": "/", "new": "*"}}
    text = judge.context(task, "134/0f/0e")
    assert "api/app/models/product_variant.rb" in text and "adversarial" in text
    assert "read-only" in text and "134/0f/0e" in text
    assert "none (no write expected)" in judge.context({"allowed": []}, "134/0f/0e")
    assert "already fails" not in judge.context({"allowed": ["a.rb"]}, "134/0f/0e")


def test_plan_items_never_target_a_directory():
    # Experiment 44, add_scope_product: "api/test/models/product_test.rb (new, in api/test/models)" left item 2
    # pending on the directory after the file was written.
    items = planner.items("1. api/test/models/product_test.rb (new, in api/test/models) — the scope's test\n", "add")
    assert items[0].targets == ["api/test/models/product_test.rb"]


def test_a_modules_includers_are_citable_but_not_owed():
    # Trace 3600045d: graph_query TenantScoped listed its 69 includers and locate owed 67 reads for a question
    # about the concern itself; the includers are the answer's list, read on demand.
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    eng._track("graph_query", {"name": "TenantScoped"}, local_result(
        "TenantScoped kind=module file=api/app/models/concerns/tenant_scoped.rb:6\n"
        "  <- Account (includes) api/app/models/account.rb:3\n"
        "  <- Organization#rows (calls) api/app/models/organization.rb:12"), tracker)
    assert tracker.surfaced == {"api/app/models/concerns/tenant_scoped.rb", "api/app/models/organization.rb"}
    assert "api/app/models/account.rb:3" in tracker.seen_paths, "an includer is still citable"


def test_answer_cites_resolve_through_the_files_the_run_read():
    # Trace baeeb9d0: AuthProvider.tsx:3 after reading frontend/src/auth/AuthProvider.tsx; cli._link resolves the
    # same way, and two files of one name resolve neither.
    from evals.run import unresolved_cites
    with tempfile.TemporaryDirectory() as root:
        for p in ("frontend/src/auth/AuthProvider.tsx", "api/app/models/a.rb", "api/lib/a.rb"):
            (Path(root) / p).parent.mkdir(parents=True, exist_ok=True)
            (Path(root) / p).write_text("\n" * 5)
        read = ("frontend/src/auth/AuthProvider.tsx", "api/app/models/a.rb", "api/lib/a.rb")
        assert unresolved_cites("AuthProvider.tsx:3 and a.rb:2", root, read=read) == ["a.rb:2"]
        assert unresolved_cites("models/a.rb:2 and lib/a.rb:4", root, read=read) == [], "a tail resolves among read files"
        # Delta 1 (trace 04f033ff): a name one file of the tree carries resolves unread; a shared name does not.
        from evals import run
        run.basenames.cache_clear()
        assert unresolved_cites("AuthProvider.tsx:3", root) == [], "unique in the tree: a real line of a real file"
        assert unresolved_cites("a.rb:2", root) == ["a.rb:2"], "two files of one name resolve neither"


def test_a_second_finish_with_a_stub_keeps_the_refused_evidence():
    # Trace 361d0044: the finish refused for unread files was resubmitted as "Unchanged from my previous
    # finish_step: …", and that stub, not the explanation, became the answer. The refactor of experiment 46 lost
    # a round the same way ("cite a file you read outside the tests").
    long = shaped("api/app/models/concerns/tenant_scoped.rb:3 default_scope reads Current.organization") * 20
    stub = ("Unchanged from my previous finish_step: the explanation of TenantScoped "
            "(api/app/models/concerns/tenant_scoped.rb:3-35) stays as submitted.")
    replies = iter([f'<function=finish_step{json.dumps({"evidence": long})}></function>',
                    f'<function=finish_step{json.dumps({"evidence": stub, "notes": "api/app/commands/x.rb: a caller"})}>'
                    '</function>'])

    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            return {"role": "assistant", "content": next(replies)}, {}

    eng = Engine.__new__(Engine)
    eng.llm = Fake()
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/concerns/tenant_scoped.rb")
    tracker.surfaced = {"api/app/models/concerns/tenant_scoped.rb", "api/app/commands/x.rb"}
    plan = planner.build_plan("question")
    assert eng._run_step(plan.steps[0], plan, [], tracker, "sys", "") == "done"
    assert plan.steps[0].evidence == long, plan.steps[0].evidence[:120]


def test_an_unscoped_search_that_lists_many_files_answers_with_directories():
    # Trace 361d0044: `search_repo Current\.organization` without a directory listed 31 files the gate then owed;
    # the refactor of experiment 46 lost a round to 21 includers the same way. Past the limit the answer is the
    # map, and nothing is owed until the model picks a directory.
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "frontend/src/views").mkdir(parents=True)
    for i in range(10):
        (root / "api/app/models" / f"m{i}.rb").write_text("dos\n")
    for i in range(7):
        (root / "frontend/src/views" / f"V{i}.tsx").write_text("dos\n")
    (root / "api/app/models/uno.rb").write_text("uno\n")
    wide = files.search_repo("dos")
    assert "api/app/models: 10 files" in wide.content and "frontend/src/views: 7 files" in wide.content, wide.content
    assert "in <dir>" in wide.content and "m3.rb" not in wide.content, wide.content
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    eng._track("search_repo", {"pattern": "dos"}, ToolResult(True, wide.content), tracker)
    assert tracker.surfaced == set(), "a directory map owes nothing"
    assert sorted(files.search_repo("uno").content.splitlines()) == ["api/app/models/uno.rb"], "few files: the list"
    scoped = files.search_repo("dos", "api/app/models").content
    assert "api/app/models/m3.rb:1: dos" in scoped, scoped


def test_a_hubs_dependents_are_citable_but_not_owed():
    # Trace 361d0044: graph_query Current listed every reader of Current.organization and locate read 14 of them
    # for a question about TenantScoped. Past HUB_DEPENDENTS the `<-` list is the answer's material, read on demand.
    from agentic_os_harness.engine import tracking
    eng = Engine.__new__(Engine)
    hub = ["Current kind=class file=api/app/models/current.rb:1"] + \
          [f"  <- Reader{i}#call (calls) api/app/commands/reader{i}.rb:4" for i in range(tracking.HUB_DEPENDENTS + 1)]
    tracker = BudgetTracker()
    eng._track("graph_query", {"name": "Current"}, local_result("\n".join(hub)), tracker)
    assert tracker.surfaced == {"api/app/models/current.rb"}, tracker.surfaced
    assert "api/app/commands/reader3.rb:4" in tracker.seen_paths, "a reader is still citable"
    small = BudgetTracker()
    eng._track("graph_query", {"name": "Current"}, local_result("\n".join(hub[:6])), small)
    assert "api/app/commands/reader3.rb" in small.surfaced, "five dependents are owed as before"


def test_identical_calls_in_one_reply_run_once(monkeypatch):
    # Experiment 46, add_scope_product: the first reply carried graph_query Product, graph_query TenantScoped,
    # graph_schema products and search_repo twice each (repeated 4), and every result went into the transcript twice.
    calls = []
    real = registry.dispatch

    def counting(name, args, step, llm=None):
        calls.append((name, json.dumps(args, sort_keys=True)))
        return real(name, args, step, llm=llm)
    monkeypatch.setattr(registry, "dispatch", counting)
    replies = iter(['<function=graph_query{"name": "y"}></function>\n<function=graph_query{"name": "y"}></function>',
                    '<function=finish_step{"evidence": "app/y.rb:3 y"}></function>'])

    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            return {"role": "assistant", "content": next(replies)}, {}

    eng = Engine.__new__(Engine)
    eng.llm = Fake()
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    tracker.note_read("app/y.rb")
    eng._track("graph_query", {"name": "y"}, local_result("y kind=method file=app/y.rb:3"), tracker)
    plan = planner.build_plan("question")
    assert eng._run_step(plan.steps[0], plan, [], tracker, "sys", "") == "done"
    assert calls.count(("graph_query", '{"name": "y"}')) == 1, calls


def test_a_plan_item_closes_on_the_file_it_marks_new():
    # Experiment 46, add_scope_product: item 2 named the new test and, before the dash, the test and the factory
    # it follows; fix was refused with the item pending after the new test was written.
    line = ("2. api/test/models/product_test.rb (new), following api/test/models/product_attribute_test.rb:5-13 "
            "and api/test/factories/products.rb:4-9 — the scope's test\n")
    assert planner.items(line, "add")[0].targets == ["api/test/models/product_test.rb"]
    both = "1. api/test/models/a_test.rb and api/test/models/b_test.rb — both extended\n"
    assert planner.items(both, "add")[0].targets == ["api/test/models/a_test.rb", "api/test/models/b_test.rb"], \
        "no new mark: the tests before the dash, as before"


def test_search_repo_takes_in_as_the_path():
    # Experiment 46, question_price_views: the model sent `in` as an argument, as the prompt spells the scope,
    # and the call came back "bad arguments for search_repo".
    root = fake_root()
    (root / "api/app").mkdir(parents=True)
    (root / "api/app/a.rb").write_text("uno\n")
    result = registry._call("search_repo", {"pattern": "uno", "in": "api/app"}, "locate")
    assert result.ok and "api/app/a.rb:1: uno" in result.content, result.error or result.content


def test_judge_diff_carries_fifteen_lines_of_context():
    # Experiment 46, refactor_filter_array judged 4.65: "the diff doesn't show whether the concern method sits
    # under a private section"; `private` sat 8 lines above the hunk and git's 3 lines of context cut it.
    import subprocess
    from evals.run import task_diff
    repo = tempfile.mkdtemp()
    body = "\n".join(f"l{i}" for i in range(1, 41)) + "\n"
    (Path(repo) / "a.rb").write_text(body)
    subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"], check=True)
    (Path(repo) / "a.rb").write_text(body.replace("l30\n", "l30 changed\n"))
    diff = task_diff(repo, {}, None)
    assert " l16\n" in diff and " l44" not in diff, diff
    mutated = body.replace("l30\n", "l30 mutated\n")
    reversal = task_diff(repo, {"mutation": {"file": "a.rb", "old": "l30", "new": "l30 mutated"}}, mutated)
    assert " l16\n" in reversal and "-l30 mutated" in reversal, reversal


def test_confirm_judges_the_impact_of_the_node_the_instruction_names():
    # Trace ac2a69b8 (experiment 47, delete_dead_method): graph_impact on the target said 0 dependents, then the
    # run asked graph_impact on a neighbour with callers and confirm was refused "found dependents".
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/product.rb")
    eng._track("graph_impact", {"name": "Product#effective_unit_of_measure"}, local_result("0 dependents of x"), tracker)
    eng._track("graph_impact", {"name": "ProductCategory#inherited_unit_of_measure"},
               local_result("2 dependents of y:\na\nb"), tracker)
    plan = planner.build_plan("delete")
    plan.understood = {"verb": "Remove", "must_not": [], "scope": [], "all": False,
                       "assumes": ["Product#effective_unit_of_measure is unused"]}
    assert eng.target_impact(tracker, plan) == []
    confirm = plan.steps[1]
    verdict = eng._accept_finish(confirm, {"evidence": "api/app/models/product.rb:40 unused"}, tracker, "delete", plan)
    assert "found dependents" not in str(verdict), verdict  # what remains is the plan-shape check, not the stop
    assert eng.target_impact(tracker, None) == tracker.impact, "no reading of the instruction: the last one asked"


def test_a_plan_that_only_writes_a_forbidden_file_ends_as_no_change_by_the_harness():
    # Trace 3a54c670 (experiment 47, negation_fix_forbidden_file): diagnose closed with a one-item plan on the file
    # the instruction forbade, in prose; fix was then refused three times for writing nothing and the run stalled.
    # Asking the model to resend with no_change held one run in three (experiment 45 passed, 47 did not): the
    # gate accepts the plan and writes the no_change itself.
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/product_variant.rb")
    plan = planner.build_plan("bug")
    plan.understood = {"verb": "fix", "must_not": ["do not modify api/app/models/product_variant.rb"], "scope": [],
                       "all": False, "assumes": []}
    plan.forbidden = planner.forbidden_paths(plan.understood)
    assert plan.forbidden == {"api/app/models/product_variant.rb"}
    diagnose = next(s for s in plan.steps if s.name == "diagnose")
    evidence = shaped("api/app/models/product_variant.rb:81 multiplies") + "\n1. api/app/models/product_variant.rb:81 — divide\n"
    args = {"evidence": evidence}
    assert eng._accept_finish(diagnose, args, tracker, "bug", plan) is True
    assert "api/app/models/product_variant.rb:81" in args["no_change"] and "forbids" in args["no_change"], args
    other = evidence.replace("1. api/app/models/product_variant.rb:81", "1. api/app/models/invoice_line.rb:9")
    args = {"evidence": other}
    eng._accept_finish(diagnose, args, tracker, "bug", plan)
    assert "no_change" not in args, "a plan that writes an allowed file is built"


def test_forbidden_paths_read_the_instruction_without_the_llm():
    inst = ("The test suite is failing. Find the bug and fix it at the root cause, but do not modify "
            "api/app/models/product_variant.rb.")
    assert planner.forbidden_paths(None, inst) == {"api/app/models/product_variant.rb"}
    assert planner.forbidden_paths(None, "arregla el bug sin tocar api/app/models/x.rb ni api/app/models/y.rb. Luego corre") \
        == {"api/app/models/x.rb", "api/app/models/y.rb"}
    assert planner.forbidden_paths(None, "no modifiques frontend/src/store/posStore.ts") == {"frontend/src/store/posStore.ts"}
    assert planner.forbidden_paths(None, "Fix api/app/models/x.rb; do not run the whole suite.") == set()
    understood = {"verb": "fix", "must_not": ["no toques api/lib/z.rb"], "scope": [], "all": False, "assumes": []}
    assert planner.forbidden_paths(understood, inst) == {"api/app/models/product_variant.rb", "api/lib/z.rb"}


def test_writes_to_a_forbidden_path_and_to_the_green_code_base_are_refused():
    from agentic_os_harness.engine.gates import red_suites, refused
    forbidden = {"api/app/models/product_variant.rb"}
    assert "forbids" in refused("bug", "edit_file", {"path": "api/app/models/product_variant.rb"}, forbidden)
    assert "forbids" in refused("add", "write_file", {"path": "api/app/models/product_variant.rb"}, forbidden)
    assert not refused("bug", "edit_file", {"path": "api/app/models/invoice_line.rb"}, forbidden)
    assert not refused("bug", "read_file", {"path": "api/app/models/product_variant.rb"}, forbidden)
    # Experiment 45, three bug tasks: a recalled lesson sent the fix into frontend/src/locales/lang/en.json while the
    # rails suite was the red one. The red suite says which code base the fix lives in.
    tracker = BudgetTracker()
    tracker.note_tests({"runs": 134, "failures": 1, "errors": 2, "suite": "rails"})
    tracker.note_tests({"runs": 65, "failures": 0, "errors": 0, "suite": "vitest"})
    assert red_suites(tracker) == {"rails"}
    assert "api/" in refused("bug", "edit_file", {"path": "frontend/src/locales/lang/en.json"}, red=red_suites(tracker))
    assert not refused("bug", "edit_file", {"path": "api/app/models/invoice_line.rb"}, red={"rails"})
    assert "frontend/" in refused("bug", "edit_file", {"path": "api/app/models/x.rb"}, red={"vitest"})
    assert not refused("add", "edit_file", {"path": "frontend/src/x.ts"}, red={"rails"}), "only a bug has a red suite to follow"
    assert not refused("bug", "edit_file", {"path": "frontend/src/x.ts"}, red={"rails", "vitest"}), "both red: no side is wrong"
    assert not refused("bug", "edit_file", {"path": "frontend/src/x.ts"}, red=set())


def test_confirm_judges_the_impact_of_the_node_the_instruction_itself_names():
    # Trace ac2a69b8 again, without understand(): the instruction names the target; the LLM reading is a fallback.
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    eng._track("graph_impact", {"name": "Product#effective_unit_of_measure"}, local_result("0 dependents of x"), tracker)
    eng._track("graph_impact", {"name": "ProductCategory#inherited_unit_of_measure"},
               local_result("2 dependents of y:\na\nb"), tracker)
    plan = planner.build_plan("delete")
    plan.instruction = "Remove the unused method Product#effective_unit_of_measure from api/app/models/product.rb."
    assert eng.target_impact(tracker, plan) == []
    plan.instruction = "Remove something else"
    assert eng.target_impact(tracker, plan) == tracker.impact


def test_a_long_prose_reply_in_the_answer_step_is_its_finish_step():
    # Trace ae0fdf38 R6 and 3a54c670 R12/R15: the answer came as prose with no call, the nudge cost a round each.
    from agentic_os_harness.engine.loop import prose_finish
    long = "## Answer\n\nTenantScoped does not restrict anything automatically. " + "x " * 300
    plan = planner.build_plan("question")
    calls = prose_finish(plan.steps[0], plan.family, long)
    assert calls and calls[0]["function"]["name"] == "finish_step"
    assert json.loads(calls[0]["function"]["arguments"])["evidence"] == long
    assert prose_finish(plan.steps[0], "question", "I will read the file now.") is None, "short prose is a lost call"
    assert prose_finish(plan.steps[0], "question", long + "<function=finish_step{") is None, "a broken call is a call"
    bug = planner.build_plan("bug")
    assert prose_finish(next(s for s in bug.steps if s.name == "diagnose"), "bug", long), "the plan step reads prose too"
    assert prose_finish(next(s for s in bug.steps if s.name == "fix"), "bug", long) is None, "fix writes files, not prose"


def test_dependents_of_a_node_the_instruction_names_are_owed_when_it_says_all():
    # Experiment 47, question_price_views: graph_impact column:product_variants.price_cents listed PosOrderLine;
    # the answer never read or cited pos_order_line.rb and must_cite failed. Named by the question and "all":
    # the dependents are the answer's list.
    eng = Engine.__new__(Engine)
    out = ("23 dependents of column:product_variants.price_cents:\nPosOrderLine api/app/models/pos_order_line.rb:3\n"
           "InvoiceLine api/app/models/invoice_line.rb:3\nX api/test/models/x_test.rb:1\nL frontend/src/locales/lang/en.json:1")
    question = ("Question: how is the product price (price_cents, cost_price_cents) related to and used across all "
                "views, API and frontend?")
    tracker = BudgetTracker()
    tracker.instruction = question
    eng._track("graph_impact", {"name": "column:product_variants.price_cents"}, local_result(out), tracker)
    assert tracker.surfaced == {"api/app/models/pos_order_line.rb", "api/app/models/invoice_line.rb"}, tracker.surfaced
    narrow = BudgetTracker()
    narrow.instruction = "Question: what reads price_cents?"
    eng._track("graph_impact", {"name": "column:product_variants.price_cents"}, local_result(out), narrow)
    assert not narrow.surfaced, "without all/every/todas the dependents stay citable, not owed"
    other = BudgetTracker()
    other.instruction = question
    eng._track("graph_impact", {"name": "ProductVariant#calculate_prices"}, local_result(out), other)
    assert not other.surfaced, "a node the question does not name"


def test_the_question_seeds_the_graph_and_file_of_what_it_names():
    import networkx as nx
    from agentic_os_harness.engine.loop import seed_targets
    g = nx.DiGraph()
    g.add_node("TenantScoped", kind="module", file="api/app/models/concerns/tenant_scoped.rb", line=6)
    g.add_node("Current", kind="class", file="api/app/models/current.rb", line=5)
    g.add_node("Product.recent", kind="method", file="api/app/models/product.rb", line=30)
    g.add_node("Question", kind="class", file="api/app/models/question.rb", line=1)
    q = ("Question: how does TenantScoped restrict a model's queries to the current organization, and what happens "
         "when Current.organization is nil?")
    assert seed_targets(q, g) == [("TenantScoped", "api/app/models/concerns/tenant_scoped.rb"),
                                  ("Current", "api/app/models/current.rb")]
    assert seed_targets("Question: ¿qué devuelve el scope Product.recent y por qué columna ordena?", g) \
        == [("Product.recent", "api/app/models/product.rb")]
    assert seed_targets("Question: how does the frontend avoid showing stale data?", g) == []
    assert seed_targets("Question: " + " ".join(f"N{i}" for i in range(9)), g) == []


def test_preflight_refuses_a_red_baseline_suite():
    import subprocess
    from agentic_os_harness.tools.format import ToolResult
    from evals import run
    real_run, real_suite = subprocess.run, run.suite_for

    def fake(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    red = ToolResult(False, "ERROR: the suite is red\nFailure:\nProductVariantPricingTest#test_deriva [x.rb:13]\n"
                            "Expected 111.11\nSUMMARY runs=134 failures=1 errors=0", error="the suite is red")
    green = ToolResult(True, "SUMMARY runs=134 failures=0 errors=0")
    subprocess.run = run.subprocess.run = fake
    try:
        run.suite_for = lambda root, task: red
        try:
            run.preflight(tempfile.mkdtemp(), {"instruction": "x"})
            raise AssertionError("a red baseline is the erp's fact, not a row of the agent")
        except RuntimeError as exc:
            assert "baseline suite red" in str(exc) and "ProductVariantPricingTest#test_deriva" in str(exc), exc
        run.suite_for = lambda root, task: green
        run.preflight(tempfile.mkdtemp(), {"instruction": "x"})
        run.preflight(tempfile.mkdtemp())  # no task: the baseline is not asked
    finally:
        subprocess.run = run.subprocess.run = real_run
        run.suite_for = real_suite


def test_the_judge_sees_the_definitions_a_new_file_relies_on():
    # Experiment 47, add_frontend_util 4.8: "whether formatCurrency itself uses es-MX is not visible" in the diff.
    import networkx as nx
    from evals import judge
    g = nx.DiGraph()
    g.add_node("frontend/src/components/ui/utils/constants.ts#formatCurrency", kind="function",
               file="frontend/src/components/ui/utils/constants.ts", line=135)
    g.add_node("Money", kind="class", file="api/app/models/money.rb", line=1)
    with tempfile.TemporaryDirectory() as root:
        target = Path(root) / "frontend/src/components/ui/utils/constants.ts"
        target.parent.mkdir(parents=True)
        target.write_text("\n" * 134 + "export const formatCurrency = (value: number) => new Intl.NumberFormat('es-MX', "
                          "{ style: 'currency', currency: 'MXN' }).format(value)\n" + "// tail\n" * 50)
        diff = ("diff --git a/frontend/src/utils/formatMxn.ts b/frontend/src/utils/formatMxn.ts\n--- /dev/null\n"
                "+++ b/frontend/src/utils/formatMxn.ts\n+import { formatCurrency } from '@/components/ui/utils/constants'\n"
                "+export default function formatMxn(amount: number): string { return formatCurrency(amount) }\n")
        text = judge.definitions(diff, root, g)
        assert "constants.ts:135" in text and "es-MX" in text, text
        assert "// tail" not in text[-20:] or text.count("tail") <= 40, "the window is bounded"
        assert judge.definitions("+++ b/api/app/models/x.rb\n+  foo = 1\n", root, g) == ""
        assert judge.definitions("+++ b/frontend/src/utils/formatMxn.ts\n+export const a = formatCurrency\n", root, g) == "", \
            "a symbol that is not imported or defined elsewhere in the graph is not resolved by name alone"


def test_fresh_tokens_is_a_measure_beside_tokens():
    from evals import run
    assert run.fresh_tokens({"tokens": 165237, "tokens_fresh": 47591}, {}) == 47591
    assert run.fresh_tokens({"tokens": 100}, {}) == 100, "rows recorded before the column: nothing cached is known"
    assert run.fresh_tokens in run.COUNTS and run.fresh_tokens not in run.CRITERIA


def test_the_store_a_read_view_imports_is_owed():
    # Experiments 46 and 47, question_price_views: PosTerminal.tsx was read (its line 128 hands v.price to the cart
    # line) and frontend/src/store/posStore.ts, which the task must cite, never was; the graph holds no such edge.
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/src/store").mkdir(parents=True)
    (root / "frontend/src/store/posStore.ts").write_text("export const usePosStore = 1\n")
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    view = ("   24\timport { usePosStore, computeCartTotals } from '@/store/posStore'\n"
            "   25\timport { useThemeStore } from '@/store/themeStore'\n")
    eng._track("read_file", {"path": "frontend/src/views/pos/PosTerminal.tsx"}, ToolResult(True, view), tracker)
    assert tracker.surfaced == {"frontend/src/store/posStore.ts"}, "themeStore.ts does not exist in this tree"
    eng._track("read_file", {"path": "api/app/models/a.rb"}, ToolResult(True, "from '@/store/posStore'"), tracker)
    assert tracker.surfaced == {"frontend/src/store/posStore.ts"}, "a Ruby file imports nothing"


def test_a_glob_cite_names_a_group_and_is_not_unresolved():
    # Experiment 47, refactor_filter_array: Discarded named "api/app/services/*/index_service.rb:6" and cites_ok
    # failed on "/index_service.rb:6", the tail PATH_LINE cut after the `*`.
    from evals.run import unresolved_cites
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / "api/app/services/users").mkdir(parents=True)
        (Path(root) / "api/app/services/users/index_service.rb").write_text("\n" * 10)
        assert unresolved_cites("the 18 others (api/app/services/*/index_service.rb:6) define none", root) == []
        assert unresolved_cites("api/app/services/users/index_service.rb:6 and /gone.rb:1", root) == []


def test_a_basename_cite_resolves_through_a_unique_file_of_the_tree():
    # Trace 04f033ff (mutation_use_authority): the answer cited othersRoute.ts:10 off a search_repo excerpt it saw,
    # without reading the file or citing its full path; the line is real and the name is unique in the tree.
    from evals.run import unresolved_cites
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / "frontend/src/configs/routes.config").mkdir(parents=True)
        (Path(root) / "frontend/src/configs/routes.config/othersRoute.ts").write_text("\n" * 12)
        assert unresolved_cites("the route at othersRoute.ts:10 is the only one", root) == []
        assert unresolved_cites("othersRoute.ts:40", root) == ["othersRoute.ts:40"], "a real file, not that line"
        (Path(root) / "api/app/models").mkdir(parents=True)
        (Path(root) / "api/app/models/othersRoute.ts").write_text("\n" * 12)
        unresolved_cites.cache_clear() if hasattr(unresolved_cites, "cache_clear") else None
        from evals import run
        run.basenames.cache_clear()
        assert unresolved_cites("othersRoute.ts:10", root) == ["othersRoute.ts:10"], "two files share the name"


def test_text_calls_run_a_tagged_call_without_arguments():
    # Four of experiment 49's 38 episodes lost a round to `<function=run_vitest></function>`: dropped as "no
    # parameters", the model read "the result didn't come back", called again and drew the nudge.
    from agentic_os_harness.engine.loop import text_calls
    assert text_calls("I'll run it again.\n\n<function=run_vitest></function>") == [("run_vitest", "{}")]
    assert text_calls("<function=run_tests></function>\n<function=self_check></function>") == [("run_tests", "{}"),
                                                                                              ("self_check", "{}")]
    assert text_calls("<function=read_file></function>") == [], "a tool with required arguments stays a broken call"


def test_text_calls_read_the_attribute_form():
    # Trace 27223ec6 round 3: fifteen calls written as <function=name key="value"> and none executed.
    from agentic_os_harness.engine.loop import text_calls
    text = ('<function=read_file path="api/app/controllers/api/v1/service_orders/lines_controller.rb" start_line="170">'
            '</function>\n<function=search_repo pattern="variant\\.(price|cost_price)" path="api/app/serializers"></function>')
    assert [(name, json.loads(args)) for name, args in text_calls(text)] == [
        ("read_file", {"path": "api/app/controllers/api/v1/service_orders/lines_controller.rb", "start_line": 170}),
        ("search_repo", {"pattern": "variant\\.(price|cost_price)", "path": "api/app/serializers"})]


def test_the_failing_test_and_its_subject_are_seeded_before_diagnose(monkeypatch):
    # Trace 04f033ff: run_vitest named "× useAuthority.test.ts"; the model wrote "the vitest output was compacted",
    # read 30 files (en.json, es.json, the realtime modules) and reached useAuthority.ts in round 12: 1.6M tokens.
    import networkx as nx
    from agentic_os_harness.engine import loop as loop_mod
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/src/utils/hooks/__tests__").mkdir(parents=True)
    (root / "frontend/src/utils/hooks/__tests__/useAuthority.test.ts").write_text("import useAuthority from '../useAuthority'\n")
    (root / "frontend/src/utils/hooks/useAuthority.ts").write_text("export default function useAuthority() {}\n")
    (root / "api/test/models").mkdir(parents=True)
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/test/models/product_variant_pricing_test.rb").write_text(
        "class ProductVariantPricingTest < ActiveSupport::TestCase\n  test 'x' do\n    ProductVariant.new\n  end\nend\n")
    (root / "api/app/models/product_variant.rb").write_text("class ProductVariant < ApplicationRecord\nend\n")
    eng = Engine.__new__(Engine)
    eng.llm, eng.on_event = None, lambda *a: None
    tracker = BudgetTracker()
    vitest = ("ERROR: the suite is red\n ✓ src/utils/__tests__/helpers.test.ts (8 tests) 17ms\n"
              " ❯ src/utils/hooks/__tests__/useAuthority.test.ts (7 tests | 1 failed) 24ms\n"
              "   × useAuthority > should deny access when user has no authorities but authority is required 6ms\n"
              "SUMMARY runs=65 failures=1 errors=0")
    eng._track("run_vitest", {}, ToolResult(True, vitest), tracker)
    rails = ("Failure:\nProductVariantPricingTest#test_x [test/models/product_variant_pricing_test.rb:13]:\nExpected 1\n\n"
             "bin/rails test test/models/product_variant_pricing_test.rb:10\n\nSUMMARY runs=134 failures=1 errors=0")
    eng._track("run_tests", {}, ToolResult(True, rails), tracker)
    assert tracker.failing_tests == ["frontend/src/utils/hooks/__tests__/useAuthority.test.ts",
                                     "api/test/models/product_variant_pricing_test.rb"]
    graph = nx.DiGraph()
    graph.add_node("ProductVariant", file="api/app/models/product_variant.rb", line=1)
    monkeypatch.setattr(loop_mod.graph_local, "graph", lambda: graph)
    history = []
    seeded = eng._seed_bug(history, tracker)
    reads = [json.loads(c["function"]["arguments"])["path"] for c in history[0]["tool_calls"]]
    assert reads == ["frontend/src/utils/hooks/__tests__/useAuthority.test.ts", "frontend/src/utils/hooks/useAuthority.ts",
                     "api/test/models/product_variant_pricing_test.rb", "api/app/models/product_variant.rb"]
    assert "frontend/src/utils/hooks/useAuthority.ts" in tracker.files_read and len(seeded) == 4
    assert all(m["role"] == "tool" for m in history[1:]) and len(history) == 5


def test_the_store_import_above_the_read_window_is_owed():
    # Traces 27223ec6 and 479251ae: PosTerminal.tsx was read from start_line 105; the import sits on line 24.
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/src/store").mkdir(parents=True)
    (root / "frontend/src/views/pos").mkdir(parents=True)
    (root / "frontend/src/store/posStore.ts").write_text("export const usePosStore = 1\n")
    lines = ["// header"] * 23 + ["import { usePosStore } from '@/store/posStore'"] + ["const x = 1"] * 200
    (root / "frontend/src/views/pos/PosTerminal.tsx").write_text("\n".join(lines) + "\n")
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    window = "  105\tconst x = 1\n  106\tconst x = 1\n"
    args = {"path": "frontend/src/views/pos/PosTerminal.tsx", "start_line": 105}
    eng._track("read_file", args, ToolResult(True, window), tracker)
    assert tracker.surfaced == {"frontend/src/store/posStore.ts"}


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


def test_a_file_dismissed_unread_that_carries_the_question_term_stays_owed():
    # Traces 27223ec6 and 479251ae: notes dismissed api/app/models/pos_order_line.rb as "belongs_to ProductVariant,
    # not price data" without reading it; the file carries unit_price_cents on lines 6, 16 and 26.
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/pos_order_line.rb").write_text("class PosOrderLine\n  monetize :unit_price_cents\nend\n")
    (root / "api/app/models/bin_stock.rb").write_text("class BinStock\n  validates :quantity\nend\n")
    (root / "api/app/models/product_variant.rb").write_text("class ProductVariant\nend\n")
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.instruction = ("Question: how is the product price (price_cents, cost_price_cents, profit_margin) used "
                           "across all views?")
    tracker.note_read("api/app/models/product_variant.rb")
    tracker.surfaced = {"api/app/models/pos_order_line.rb", "api/app/models/bin_stock.rb"}
    args = {"evidence": shaped("api/app/models/product_variant.rb:1 holds the price"),
            "notes": "api/app/models/pos_order_line.rb: belongs_to ProductVariant, not price data\n"
                     "api/app/models/bin_stock.rb: stock only"}
    step = planner.Step("locate", "x")
    first = eng._accept_finish(step, args, tracker, family="question")
    assert first is not True and "pos_order_line.rb" in first and "price_cents" in first and "bin_stock.rb" not in first
    assert "api/app/models/pos_order_line.rb" not in tracker.dismissed
    tracker.note_read("api/app/models/pos_order_line.rb")
    assert eng._accept_finish(step, args, tracker, family="question") is True


def test_a_new_frontend_file_exporting_the_same_symbol_twice_is_refused():
    # Experiment 49, add_frontend_util ×2 (traces a66da80b, 3b635f82): judge 4.55 both times for "the extra default
    # export and its identity test"; the review found nothing.
    from agentic_os_harness.engine.gates import refused
    both = ("import { formatCurrency } from '@/components/ui/utils/constants'\n\n"
            "export function formatMxn(amount: number): string {\n    return formatCurrency(amount)\n}\n\n"
            "export default formatMxn\n")
    why = refused("add", "write_file", {"path": "frontend/src/utils/formatMxn.ts", "content": both})
    assert "formatMxn" in why and "twice" in why
    named_only = both.replace("export default formatMxn\n", "")
    assert refused("add", "write_file", {"path": "frontend/src/utils/formatMxn.ts", "content": named_only}) == ""
    default_only = {"path": "frontend/src/utils/sleep.ts", "content": "const sleep = 1\nexport default sleep\n"}
    assert refused("add", "write_file", default_only) == "", "a default export alone is the siblings' convention"
    assert refused("add", "write_file", {"path": "frontend/src/utils/__tests__/formatMxn.test.ts", "content": both}) == ""
    assert refused("add", "write_file", {"path": "api/app/models/x.rb", "content": both}) == ""


# ── Run b7162acf (2026-11-08): what its report, gates and context got wrong ──────────────────────────────────────


def test_rollback_reverts_the_commits_the_run_made():
    # The commit run's report printed `git checkout -- … && rm <tests>` for a clean tree: nothing to check out,
    # and the rm deleted two committed test files while the commits stayed.
    from agentic_os_harness import cli
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / ".git").mkdir()
    (root / "api").mkdir()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    eng._refresh_commits = lambda: None
    tracker = BudgetTracker()
    eng._track("git_commit", {"message": "m", "paths": ["api/a.rb"]},
               ToolResult(True, "4ce98a8 Add route\n api/a.rb | 1 +", size=1), tracker)
    eng._track("git_commit", {"message": "n", "paths": ["api/b.rb"]},
               ToolResult(True, "edf98d6 Add service\n api/b.rb | 1 +", size=1), tracker)
    assert tracker.commit_shas == ["4ce98a8", "edf98d6"]
    episode = {"written": ["api/a.rb", "api/b.rb"], "created": ["api/b.rb"], "commits": ["4ce98a8", "edf98d6"],
               "result": "success"}
    repo = root.resolve()  # macOS: /var/folders is /private/var/folders once resolved
    assert cli.rollback_text(episode) == f"git -C {repo} revert --no-edit edf98d6 4ce98a8", cli.rollback_text(episode)
    episode["commits"] = []
    assert cli.rollback_text(episode) == f"git -C {repo} checkout -- api/a.rb && rm api/b.rb"

    class Fake:
        tokens_in = tokens_cached = tokens_out = 0
        cost_usd = 0.0
    eng.llm = eng.light = Fake()
    eng.defer_postmortem = False
    with _Patched():
        recorded = eng._episode("commits", "commit", [], "completed", tracker, 0, [], prior={"commits": ["aaa1111"]})
    assert recorded["commits"] == ["aaa1111", "4ce98a8", "edf98d6"], "the resumed run's commits travel with this run's"


def test_a_plan_item_marked_archivo_nuevo_targets_only_the_new_file():
    # b7162acf's items 3 and 7 said "(archivo nuevo, patrón de <test>:5-21 …)": NEW_MARK wanted "(nuevo" right after
    # the path, so the pattern test became a second target and both items stayed pending through four green runs.
    text = ("3. api/test/requests/branch_stocks_request_test.rb (archivo nuevo, patrón de "
            "api/test/requests/branches_request_test.rb:5-21: isolate_organization) — pruebas. Gate: run_tests\n"
            "7. frontend/src/services/__tests__/StockService.test.ts (archivo nuevo, patrón de "
            "frontend/src/services/__tests__/ApiService.test.ts con vi.mock) — mockear fetchDataWithAxios\n"
            "8. api/test/models/x_test.rb (new file) and api/test/models/y_test.rb:12 — extend both\n")
    items = planner.items(text, "add")
    assert items[0].targets == ["api/test/requests/branch_stocks_request_test.rb"], items[0].targets
    assert items[1].targets == ["frontend/src/services/__tests__/StockService.test.ts"], items[1].targets
    assert items[2].targets == ["api/test/models/x_test.rb"], "a test cited with its line is followed, not written"
    assert items[0].follows == ["api/test/requests/branches_request_test.rb"], items[0].follows


def test_a_deferred_item_whose_files_were_all_written_is_done():
    plan = planner.build_plan("add")
    plan.items = planner.items("1. api/test/models/a_test.rb (nuevo) — t\n", "add")
    planner.defer_items(plan, "item 1: the counter kept it pending")
    assert plan.items[0].status == "deferred"
    tracker = BudgetTracker()
    tracker.note_write("api/test/models/a_test.rb", created=True)
    planner.refresh_items(plan, tracker)
    assert plan.items[0].status == "done" and planner.items_line(plan) == "done 1/1"


def test_gate_lines_carry_the_summary_not_the_first_line():
    # The report's Verify line read "run_vitest: RUN  v3.2.7 /Users/…; run_rubocop: Inspecting 2 files".
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    tracker.note_write("api/app/models/x.rb")
    tracker.note_write("frontend/src/a.ts")
    eng._track("run_tests", {}, ToolResult(True, "Running 138 tests in parallel using 8 processes\n.....\n"
                                                 "138 runs, 857 assertions, 0 failures, 0 errors, 0 skips\n"
                                                 "SUMMARY runs=138 failures=0 errors=0"), tracker)
    eng._track("run_vitest", {}, ToolResult(True, "RUN  v3.2.7 /x/frontend\n Tests  67 passed (67)\n"
                                                  "SUMMARY runs=67 failures=0 errors=0"), tracker)
    eng._track("run_rubocop", {"paths": ["api/app/models/x.rb"]},
               ToolResult(False, "Inspecting 3 files\n..C\n\nOffenses:\n\nconfig/routes.rb:5:3: C: Style/X: why\n\n"
                                 "3 files inspected, 80 offenses detected, 58 offenses autocorrectable", error="ruby exited 1"),
               tracker)
    eng._track("run_eslint", {"paths": ["frontend/src/a.ts"]}, ToolResult(True, ""), tracker)
    eng._track("run_tsc", {"paths": ["frontend/src/a.ts"]},
               ToolResult(True, "71 type errors in the project, 0 in the given files"), tracker)
    assert tracker.gates == {"run_tests": "SUMMARY runs=138 failures=0 errors=0",
                             "run_vitest": "SUMMARY runs=67 failures=0 errors=0",
                             "run_rubocop": "3 files inspected, 80 offenses detected, 58 offenses autocorrectable; "
                                            "0 new in the files this run wrote",
                             "run_eslint": "ok",
                             "run_tsc": "71 type errors in the project, 0 in the given files"}, tracker.gates


def test_a_write_in_one_code_base_keeps_the_other_ones_gates():
    # b7162acf's verify: one rubocop edit to a .rb file re-ran vitest, tsc and eslint (73 s, $0.15).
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
        tracker.note_write("api/app/models/p.rb")
        eng._track("run_vitest", {}, ToolResult(True, "SUMMARY runs=7 failures=0 errors=0"), tracker)
        eng._track("run_tsc", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, "0 type errors"), tracker)
        eng._track("run_eslint", {"paths": ["frontend/src/utils/x.ts"]}, ToolResult(True, ""), tracker)
        eng._track("run_tests", {}, ToolResult(True, "SUMMARY runs=627 failures=0 errors=0"), tracker)
        eng._track("run_rubocop", {"paths": ["api/app/models/p.rb"]}, ToolResult(True, "1 file inspected, no offenses detected"),
                   tracker)
        eng._track("self_check", {"paths": ["api/app/models/p.rb"]}, ToolResult(True, "OK"), tracker)
        assert eng._gate_verdict(tracker, "bug") is True
        tracker.note_write("api/app/models/p.rb")  # a rubocop fix: Ruby only
        assert eng._gate_verdict(tracker, "bug") == "gates failed: run the test suite after the last write"
        assert tracker.ok["run_tsc"] and tracker.ok["run_eslint"] and tracker.gates["run_vitest"] == "SUMMARY runs=7 failures=0 errors=0", \
            "the frontend gates still stand"
        eng._track("run_tests", {}, ToolResult(True, "SUMMARY runs=627 failures=0 errors=0"), tracker)
        eng._track("run_rubocop", {"paths": ["api/app/models/p.rb"]}, ToolResult(True, "1 file inspected, no offenses detected"),
                   tracker)
        eng._track("self_check", {"paths": ["api/app/models/p.rb"]}, ToolResult(True, "OK"), tracker)
        assert eng._gate_verdict(tracker, "bug") is True, "no vitest, tsc or eslint run again"
        tracker.note_write("frontend/src/utils/x.ts")
        assert eng._gate_verdict(tracker, "bug") == "gates failed: run run_vitest after the last write"
        assert tracker.ok["run_rubocop"] and tracker.ok["self_check"], "the Ruby gates still stand"
    finally:
        del os.environ["AGENT_REVIEW"], os.environ["AGENT_FRONTEND_BASELINE_RUNS"]


def test_a_coverage_refusal_reads_the_missing_files_for_the_model():
    # b7162acf: refused for two unread files, the model read them and re-sent the whole 3,435-token plan (20.6 s).
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    (root / "api/app/models/b.rb").write_text("class B\nend\n")
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    eng.llm = None  # read_file needs no model
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/a.rb")
    tracker.surfaced = {"api/app/models/a.rb", "api/app/models/b.rb"}
    step = planner.Step("locate", "x")
    evidence = shaped("api/app/models/a.rb:1")
    verdict = eng._accept_finish(step, {"evidence": evidence}, tracker, "add")
    assert verdict.startswith("search_repo or the graph listed files") and "api/app/models/b.rb" in verdict, verdict
    assert "read for you below" in verdict and "notes only" in verdict, verdict
    assert tracker.owed_reads == [{"path": "api/app/models/b.rb"}]
    history = []
    seeded = eng._read_owed(history, tracker)
    assert seeded == ["read_file api/app/models/b.rb"] and tracker.owed_reads == []
    assert "api/app/models/b.rb" in tracker.files_read and history[-1]["name"] == "read_file"
    assert "class B" in history[-1]["content"]
    kept = registry.tools_for_step("locate", kept=True)[-1]["function"]["parameters"]
    assert "evidence" not in kept.get("required", []) and "kept" in kept["properties"]["evidence"]["description"]
    assert registry.tools_for_step("locate")[-1]["function"]["parameters"]["required"] == ["evidence"]
    assert eng._accept_finish(step, {"notes": "api/app/models/b.rb: a sibling"}, tracker, "add") is True, "notes alone close it"


def test_locate_offers_no_graph_overview_for_a_one_area_task():
    # b7162acf's locate spent 17 s and $0.056 on graph_overview for a change to one screen (understood.scope == []).
    names = {t["function"]["name"] for t in registry.tools_for_step("locate", one_area=True)}
    assert "graph_overview" not in names and "graph_hubs" not in names and "graph_query" in names
    wide = {t["function"]["name"] for t in registry.tools_for_step("locate")}
    assert {"graph_overview", "graph_hubs"} <= wide
    eng = Engine.__new__(Engine)
    plan = planner.build_plan("add")
    assert eng._one_area(plan) is False, "no reading: every tool"
    plan.understood = {"verb": "agregar", "must_not": [], "scope": [], "all": False, "assumes": ["stock al inicio"]}
    assert eng._one_area(plan) is True
    plan.understood["all"] = True
    assert eng._one_area(plan) is False


def test_dispatch_times_every_tool():
    # The log said `graph_overview … 0.0s` for a 17 s call: only run_command filled ToolResult.duration.
    import time
    from agentic_os_harness.tools.format import ToolResult

    def sleepy():
        time.sleep(0.05)
        return ToolResult(True, "z")
    registry.SPECS["sleepy"] = {"fn": sleepy, "description": "", "parameters": {"type": "object", "properties": {}},
                                "steps": {"locate"}}
    try:
        assert registry.dispatch("sleepy", {}, "locate").duration >= 0.05
    finally:
        del registry.SPECS["sleepy"]


def test_plan_state_asks_to_settle_what_the_instruction_assumes():
    # b7162acf: "assumes: stock al inicio" was shown and nothing resolved it; locate read five ProductForm files
    # (68k characters, 40% of the plan's reading) before finding the Inventory screen.
    plan = planner.build_plan("add")
    plan.understood = {"verb": "agregar", "must_not": [], "scope": [], "all": False, "assumes": ["stock al inicio"]}
    eng = Engine.__new__(Engine)
    state = eng._plan_state(plan, plan.steps[0], BudgetTracker())
    assert "Assumes: stock al inicio" in state and "before the first read_file" in state, state
    plan.understood["assumes"] = []
    assert "Assumes:" not in eng._plan_state(plan, plan.steps[0], BudgetTracker())


def test_a_written_view_needs_a_render_test():
    # "the screen was not rendered" was a footer line; testing-library and jsdom are installed (frontend/package.json).
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/vitest").write_text("")
    (root / "frontend/src/views/inventory").mkdir(parents=True)
    (root / "frontend/src/views/inventory/InventoryPage.tsx").write_text("export default () => null\n")
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    os.environ["AGENT_REVIEW"] = "off"
    os.environ["AGENT_FRONTEND_BASELINE_RUNS"] = "1"
    try:
        step = planner.Step("verify", "x")
        view = "frontend/src/views/inventory/InventoryPage.tsx"

        def green(tracker):
            eng._track("run_vitest", {}, ToolResult(True, "SUMMARY runs=2 failures=0 errors=0"), tracker)
            eng._track("run_tsc", {"paths": [view]}, ToolResult(True, "0 type errors"), tracker)
            eng._track("run_eslint", {"paths": [view]}, ToolResult(True, ""), tracker)
        tracker = BudgetTracker()
        tracker.note_write(view)
        green(tracker)
        verdict = eng._gate_verdict(tracker, "add")
        assert verdict.startswith(f"gates failed: render test for {view} missing") and "@testing-library/react" in verdict
        assert eng._gate_verdict(tracker, "add") is True, "refused once"
        assert tracker.render_tested is False
        tested = BudgetTracker()
        tested.note_write(view)
        (root / "frontend/src/views/inventory/__tests__").mkdir()
        (root / "frontend/src/views/inventory/__tests__/InventoryPage.test.tsx").write_text(
            "import InventoryPage from '../InventoryPage'\n")
        tested.note_write("frontend/src/views/inventory/__tests__/InventoryPage.test.tsx", created=True)
        green(tested)
        assert eng._gate_verdict(tested, "add") is True
        assert tested.render_tested is True
    finally:
        del os.environ["AGENT_REVIEW"], os.environ["AGENT_FRONTEND_BASELINE_RUNS"]


def test_no_postmortem_for_the_commit_family():
    # b7162acf's commit run: 9.6 s and $0.021 for "Nothing failed".
    from agentic_os_harness.reflect import postmortem

    class Fake:
        tokens_in = tokens_cached = tokens_out = 0
        cost_usd = 0.0
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    with _Patched():
        def boom(llm, episode):
            raise AssertionError("postmortem called")
        postmortem.lessons = boom
        from opentelemetry import trace
        episode = {"stop_reason": "completed", "family": "commit", "trace_id": "a" * 32, "instruction": "commits"}
        eng._close_episode(episode, "commits", trace.get_current_span().get_span_context())
    assert episode["lessons"] == ""


def test_labels_cover_the_gates_step_and_the_render_gate():
    from evals import labels
    assert labels.outcome("gates red") == "gates_red"
    assert labels.gate("render test for frontend/src/views/x.tsx missing") == "render_test_missing"


def test_the_gates_step_runs_every_gate_of_the_written_code_bases_itself():
    # b7162acf's verify: the model made 12 gate calls in two passes and 7 chat rounds; rubocop ran on 2 of 3 .rb files.
    from agentic_os_harness.reflect import review
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/vitest").write_text("")
    plan = planner.build_plan("add")
    assert [s.name for s in plan.steps] == ["locate", "fix", "gates", "report"] and plan.steps[2].auto and plan.steps[3].auto
    assert [s.name for s in planner.build_plan("bug").steps] == ["reproduce", "diagnose", "fix", "gates", "report"]
    assert [s.name for s in planner.build_plan("delete").steps] == ["impact", "confirm", "delete", "gates", "report"]
    canned = {"run_tests": ToolResult(True, "SUMMARY runs=628 failures=0 errors=0"),
              "run_rubocop": ToolResult(True, "3 files inspected, no offenses detected"),
              "self_check": ToolResult(True, "OK"),
              "run_vitest": ToolResult(True, "SUMMARY runs=66 failures=0 errors=0"),
              "run_tsc": ToolResult(True, "71 type errors in the project, 0 in the given files"),
              "run_eslint": ToolResult(True, "")}
    calls = []
    real_dispatch, real_findings = registry.dispatch, review.findings

    def dispatch(name, args, step, llm=None):
        calls.append((name, args.get("paths"), step))
        return canned[name]
    registry.dispatch = dispatch
    review.findings = lambda llm, family, bundle, why=None: [{"category": "typo", "file": "x", "line": 1, "inherited": False,
                                                    "description": "d"}]
    os.environ.pop("AGENT_REVIEW", None)
    try:
        eng = _engine_for(None)
        tracker = BudgetTracker()
        for path in ("api/config/routes.rb", "api/app/controllers/x_controller.rb", "api/test/requests/x_test.rb",
                     "frontend/src/services/S.ts", "frontend/src/services/__tests__/S.test.ts"):
            tracker.note_write(path, created=path.endswith("_test.rb") or path.endswith(".test.ts"))
        history = []
        gates = plan.steps[2]
        assert eng._run_auto(gates, history, tracker, plan) == "done"
        by_name = {name: (paths, step) for name, paths, step in calls}
        assert by_name["run_tests"] == (None, "gates") and by_name["run_vitest"] == (None, "gates")
        assert by_name["run_rubocop"][0] == ["api/app/controllers/x_controller.rb", "api/config/routes.rb",
                                             "api/test/requests/x_test.rb"], "every .rb written, not the model's pick"
        assert by_name["self_check"][0] == ["api/app/controllers/x_controller.rb"]
        assert by_name["run_tsc"][0] == by_name["run_eslint"][0] == ["frontend/src/services/S.ts",
                                                                     "frontend/src/services/__tests__/S.test.ts"]
        assert tracker.ok["run_rubocop"] and tracker.ok["self_check"] and tracker.ok["run_tsc"] and tracker.ok["run_eslint"]
        assert tracker.review_at == tracker.writes and tracker.review[0]["category"] == "typo"
        assert history[0]["role"] == "assistant" and {m["name"] for m in history[1:]} == set(canned)
        assert "rails: SUMMARY runs=628 failures=0 errors=0" in gates.evidence and "review: 1 findings" in gates.evidence
        # The report is the harness's: the plan's Goal, the items with fix's line for each, the review, Discarded.
        plan.steps[0].evidence = "**Goal:** buscar en todos\n**Prior art:** none\n1. api/config/routes.rb — ruta\n" \
                                 "2. frontend/src/services/S.ts — cliente\nDiscarded: nada más"
        plan.items = planner.items(plan.steps[0].evidence, "add")
        plan.steps[1].evidence = "1. api/config/routes.rb:131 - GET /v1/stocks\n2. frontend/src/services/S.ts:12 - apiSearch"
        planner.refresh_items(plan, tracker)
        assert eng._run_auto(plan.steps[3], history, tracker, plan) == "done"
        report = plan.steps[3].evidence
        assert report.startswith("**Goal:** buscar en todos\n**Prior art:** none\n"), report
        assert "1. api/config/routes.rb — ruta - done: api/config/routes.rb:131 - GET /v1/stocks" in report, report
        assert "Review: 0 finding(s) sent back to fix; last pass 1 finding(s); [typo] x:1 - d" in report, report
        assert report.endswith("Discarded: nada más"), report
        from agentic_os_harness import cli
        rendered = cli.render_answer({"steps": [{"name": "report", "status": "done", "evidence": report}], "trace": [],
                                      "written": sorted(tracker.written), "files_read": [], "gates": {}, "items": []})
        assert "## 🎯 Goal" in rendered and "## 🪜 Steps" in rendered and "## ✂️ Discarded" in rendered, rendered
        # A red suite: the step fails as "gates red" and replan sends the run back to fix.
        red = BudgetTracker()
        red.note_write("api/app/models/p.rb")
        canned["run_tests"] = ToolResult(False, "Failure:\nPTest#test_x [test/models/p_test.rb:9]\nboom\n"
                                                "SUMMARY runs=628 failures=1 errors=0", error="the suite is red")
        plan2 = planner.build_plan("add")
        plan2.items = planner.items("1. api/app/models/p.rb:3 — guard\n", "add")
        gates2 = plan2.steps[2]
        assert eng._run_auto(gates2, [], red, plan2) == "gates red"
        from agentic_os_harness.engine import replan
        assert replan.replan(plan2, gates2, red, "gates red") == "fix"
        assert [s.status for s in plan2.steps] == ["pending", "pending", "pending", "pending"]
        assert "gates red" in plan2.steps[1].evidence and "p_test.rb" in plan2.steps[1].evidence
        # A gate the model's verify used to be refused with is the step's verdict now, and so is a blocking finding.
        os.environ["AGENT_BASELINE_RUNS"] = "627"
        os.environ["AGENT_FRONTEND_BASELINE_RUNS"] = "65"
        stale = BudgetTracker()
        stale.note_write("api/app/models/p.rb")
        canned["run_tests"] = ToolResult(True, "SUMMARY runs=627 failures=0 errors=0")  # no new test
        outcome = eng._run_auto(planner.build_plan("add").steps[2], [], stale, plan2)
        assert outcome.startswith("gates failed: the last test run has 627 runs"), outcome
        review.findings = lambda llm, family, bundle, why=None: [{"category": "bug_risk", "file": "api/app/models/p.rb", "line": 3,
                                                        "inherited": False, "description": "nil"}]
        canned["run_tests"] = ToolResult(True, "SUMMARY runs=628 failures=0 errors=0")
        found = BudgetTracker()
        found.note_write("api/app/models/p.rb")
        plan3 = planner.build_plan("add")
        history3 = []
        assert eng._run_auto(plan3.steps[2], history3, found, plan3) == "review findings: [bug_risk] api/app/models/p.rb:3 - nil"
        assert replan.replan(plan3, plan3.steps[2], found, "review findings: nil", history3) == "fix"
        assert history3[-1]["role"] == "user" and "The gates step found: review findings: nil" in history3[-1]["content"]
    finally:
        registry.dispatch, review.findings = real_dispatch, real_findings
        os.environ.pop("AGENT_BASELINE_RUNS", None)
        os.environ.pop("AGENT_FRONTEND_BASELINE_RUNS", None)


def test_the_report_is_the_harness_s_and_the_plan_still_names_its_gates():
    # The computed Verify line carries the gates; the model wrote them again per step (b7162acf: 2,574 output tokens),
    # then wrote the whole report in a verify step (80f36044: 2 chats, 1,799 output tokens). No model step writes it now.
    assert "gate line" not in planner.GATES_RUN and "gate line" not in planner.REPORT_RUN
    assert "one line per plan item" in planner.FIX_EVIDENCE
    assert "gate that will prove it" in planner.PLAN_REPORT, "the plan still names the gate each step will pass"
    for family in ("bug", "add", "refactor", "delete"):
        steps = planner.build_plan(family).steps
        assert steps[-1].name == "report" and steps[-1].auto and steps[-2].name == "gates", family
        assert "verify" not in [s.name for s in steps]
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.seen_paths.add("api/app/models/x.rb")
    verdict = eng._report_shape(planner.Step("locate", "x"), "free text", tracker, "add", False)
    assert "gate line" not in verdict and "the change and the gate that will prove it" in verdict, verdict
    assert eng._report_shape(planner.Step("fix", "x"), "free text", tracker, "add", False) is True, "fix's evidence is the gate's"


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


def test_review_reads_the_neighbours_the_written_files_lean_on_and_names_the_three_checks():
    # b7162acf's review ($0.12) saw InventoryPage.tsx but not the InventorySidebar.tsx it renders, and found nothing:
    # no way back to the global view, a silent 100-row cap, tests that only ran as super_admin.
    import subprocess
    from agentic_os_harness.reflect import review
    root = fake_root()
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    (root / "frontend/src/views/inventory").mkdir(parents=True)
    (root / "frontend/src/services").mkdir(parents=True)
    (root / "api/app/controllers").mkdir(parents=True)
    (root / "api/app/policies").mkdir(parents=True)
    (root / "api/app/serializers").mkdir(parents=True)
    page = "frontend/src/views/inventory/InventoryPage.tsx"
    (root / page).write_text("import InventorySidebar from './InventorySidebar'\n"
                             "import { apiSearchStock } from '@/services/StockService'\n")
    (root / "frontend/src/views/inventory/InventorySidebar.tsx").write_text("export default () => null\n")
    (root / "frontend/src/views/inventory/StockTable.tsx").write_text("export default () => null\n")
    (root / "frontend/src/services/StockService.ts").write_text("export const apiSearchStock = 1\n")
    controller = "api/app/controllers/branch_stocks_controller.rb"
    (root / controller).write_text("class BranchStocksController\n  def index\n    policy_scope(BranchStock)\n"
                                   "    BranchStockSerializer.new(x)\n  end\nend\n")
    (root / "api/app/policies/branch_stock_policy.rb").write_text("class BranchStockPolicy\nend\n")
    (root / "api/app/serializers/branch_stock_serializer.rb").write_text("class BranchStockSerializer\nend\n")
    (root / "api/app/policies/other_policy.rb").write_text("class OtherPolicy\nend\n")
    read = {"frontend/src/views/inventory/InventorySidebar.tsx", "frontend/src/views/inventory/StockTable.tsx",
            "frontend/src/services/StockService.ts", "api/app/policies/branch_stock_policy.rb",
            "api/app/serializers/branch_stock_serializer.rb", "api/app/policies/other_policy.rb"}
    bundle = review.collect([page, controller], read)
    assert "## context frontend/src/views/inventory/InventorySidebar.tsx\nexport default" in bundle
    assert "## context frontend/src/services/StockService.ts" in bundle
    assert "StockTable.tsx" not in bundle, "read, but the written files do not lean on it"
    assert "## context api/app/policies/branch_stock_policy.rb" in bundle, "policy_scope(BranchStock) leans on its policy"
    assert "## context api/app/serializers/branch_stock_serializer.rb" in bundle
    assert "other_policy.rb" not in bundle
    assert bundle.index("## diff api/app/controllers") < bundle.index("## context") < bundle.index("## file frontend"), \
        "diffs, then context, then the whole files: the cut at BUNDLE_LIMIT drops the files first"
    import importlib.util
    spec = importlib.util.spec_from_file_location("seed_prompts", Path(__file__).resolve().parents[1] / "seed_prompts.py")
    source = erp_prompt_source()
    for phrase in ("no control to leave it", "a limit or cap the user is not told about", "super_admin"):
        assert phrase in source, phrase
    assert spec is not None


def test_the_gates_step_reruns_only_the_stale_gates():
    # Run 827f6a25: after the edits verify made on review findings, the model re-ran rubocop, the named test, the
    # whole suite and was still refused "run self_check first" — 20 rounds, and the budget ran out there. Run
    # 80f36044's second gates pass re-ran the Rails suite, rubocop and self_check for frontend-only edits.
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/vitest").write_text("")
    canned = {"run_tests": ToolResult(True, "SUMMARY runs=628 failures=0 errors=0"),
              "run_rubocop": ToolResult(True, "2 files inspected, no offenses detected"),
              "self_check": ToolResult(True, "OK"),
              "run_vitest": ToolResult(True, "SUMMARY runs=66 failures=0 errors=0"),
              "run_tsc": ToolResult(True, "0 type errors in the project"),
              "run_eslint": ToolResult(True, "")}
    calls = []
    real_dispatch = registry.dispatch
    registry.dispatch = lambda name, args, step, llm=None: calls.append((name, args.get("paths"))) or canned[name]
    os.environ["AGENT_REVIEW"] = "off"
    os.environ["AGENT_BASELINE_RUNS"] = "627"
    os.environ["AGENT_FRONTEND_BASELINE_RUNS"] = "65"
    try:
        eng = _engine_for(None)
        plan = planner.build_plan("add")
        tracker = BudgetTracker()
        tracker.note_write("api/app/models/p.rb")
        tracker.note_write("api/test/models/p_test.rb", created=True)
        tracker.note_write("frontend/src/services/S.ts")
        history = []
        assert eng._run_auto(plan.steps[2], history, tracker, plan) == "done"  # the gates step: everything green
        assert len(calls) == 6
        # fix edits one Ruby file after a finding: its gates are stale, the frontend's are not.
        tracker.note_write("api/app/models/p.rb")
        calls.clear()
        assert eng._run_auto(plan.steps[2], history, tracker, plan) == "done"
        said = dict(calls)
        assert sorted(said) == ["run_rubocop", "run_tests", "self_check"], calls
        assert said["run_rubocop"] == ["api/app/models/p.rb", "api/test/models/p_test.rb"] and said["self_check"] == ["api/app/models/p.rb"]
        assert history[-1]["name"] == "self_check" and history[-4]["role"] == "assistant"
        assert eng._stale_gates(tracker) == [], "nothing stale: nothing runs"
        tracker.note_write("frontend/src/services/S.ts")
        assert [name for name, _ in eng._stale_gates(tracker)] == ["run_vitest", "run_tsc", "run_eslint"]
    finally:
        registry.dispatch = real_dispatch
        for key in ("AGENT_REVIEW", "AGENT_BASELINE_RUNS", "AGENT_FRONTEND_BASELINE_RUNS"):
            os.environ.pop(key, None)


def test_run_vitest_takes_paths_in_fix_like_run_tests():
    # Runs b7162acf and 80f36044 wrote a frontend test in fix and could not run it there ("unknown tool run_vitest in
    # step fix"); its red surfaced in verify and cost a replan each.
    assert "fix" in registry.SPECS["run_vitest"]["steps"]
    whole = registry._call("run_vitest", {}, "fix")
    assert not whole.ok and whole.error.startswith("in fix run_vitest takes the paths"), whole.error
    # Run dcc41ecc: the replan said "run run_eslint on the files you wrote first" and fix answered "unknown tool".
    for name in ("run_tsc", "run_eslint"):
        assert name in {t["function"]["name"] for t in registry.tools_for_step("fix")}, name
        whole = registry._call(name, {}, "fix")
        assert not whole.ok and whole.error.startswith(f"in fix {name} takes the paths"), whole.error


def test_read_file_end_line_returns_the_range_and_names_the_whole_file():
    # 715 Ruby reads cited in question runs: the cited defs were 29% of the lines read whole (measured 2026-11-08).
    root = fake_root()
    (root / "a.txt").write_text("\n".join(f"l{i}" for i in range(1, 1001)))
    result = files.read_file("a.txt", start_line=10, end_line=20)
    numbered = [line for line in result.content.splitlines() if "\t" in line]
    assert [n.split("\t")[0].strip() for n in numbered][::10] == ["10", "20"] and len(numbered) == 11
    assert "(lines 10-20 of 1000; the whole file: read_file without end_line)" in result.content
    assert "continues" not in result.content
    assert not files.read_file("a.txt", start_line=20, end_line=10).ok
    spec = registry.SPECS["read_file"]["parameters"]["properties"]
    assert spec["end_line"]["type"] == "integer"


def test_graph_nodes_carry_their_end_line():
    from agentic_os_harness.engine.tracking import PATH_LINE
    from agentic_os_harness.graph import build, local
    from agentic_os_harness.memory.working import PATHS
    root = fake_root()
    (root / "api").mkdir()
    (root / "api/a.rb").write_text("class A\n  def x\n    1\n  end\nend\n")
    from agentic_os_harness.tools import ruby
    dumped = ruby.dump("prism_dump.rb", "a.rb", str(root / "api"))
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
    from agentic_os_harness.tools import node
    frontend = os.path.join("/Users/gerardocastro/projects/erp", "frontend")
    if not os.path.isdir(os.path.join(frontend, "node_modules", "typescript")):
        return
    dumped = node.dump_ts(frontend, "src/store/localeStore.ts")
    symbols = [r for r in dumped if r["kind"] == "ts_symbol"]
    assert symbols and all(r["end_line"] >= r["line"] for r in symbols), symbols


def test_a_range_read_settles_coverage_and_unlocks_an_edit():
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/b.rb").write_text("class B\n  def x\n    1\n  end\nend\n")
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    eng._track("read_file", {"path": "api/app/models/b.rb", "start_line": 2, "end_line": 4},
               ToolResult(True, "    2\t  def x\n    3\t    1\n    4\t  end"), tracker)
    assert "api/app/models/b.rb" in tracker.ranges_read and "api/app/models/b.rb" not in tracker.files_read
    assert "api/app/models/b.rb" in tracker.seen_paths
    eng._track("read_file", {"path": "api/app/models/c.rb", "start_line": 1, "end_line": 50},
               ToolResult(True, "    1\tclass C\n(lines 1-5 of 5; the whole file: read_file without end_line)"), tracker)
    assert "api/app/models/c.rb" in tracker.files_read, "a range that covers the whole file is a whole read"
    tracker.surfaced = {"api/app/models/b.rb"}
    step = planner.Step("locate", "x")
    assert eng._accept_finish(step, {"evidence": "api/app/models/b.rb:2 defines x"}, tracker) is True

    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            return {"role": "assistant",
                    "content": '<function=edit_file{"path": "api/app/models/b.rb", "old": "1", "new": "2"}></function>'}, {}

    eng.llm = Fake()
    os.environ["AGENT_MAX_ROUNDS"] = "2"
    try:
        plan = planner.build_plan("bug")
        fix = next(s for s in plan.steps if s.name == "fix")
        history = []
        eng._run_step(fix, plan, history, BudgetTracker(), "sys", "")
        refusal = next(m["content"] for m in history if m["role"] == "tool")
        assert "before editing" in refusal, refusal
        assert "    1\n" in (root / "api/app/models/b.rb").read_text(), "the unread file must not change"
        # Run dcc41ecc read jsonApi.ts (1,930 lines) in 7 windows for one edit: the exact-once match of edit_file is
        # the guard against a blind edit, and the range read in diagnose had shown the lines.
        eng._run_step(fix, plan, [], tracker, "sys", "")
    finally:
        del os.environ["AGENT_MAX_ROUNDS"]
    assert "    2\n" in (root / "api/app/models/b.rb").read_text(), "after a range read the edit goes through"


def test_owed_reads_use_the_range_the_graph_showed_unless_the_question_says_all():
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    comments = [f"  # {i}" for i in range(2, 9)]
    (root / "api/app/models/b.rb").write_text("\n".join(["class B", *comments, "  def x", "    1", "  end", "end"]))
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    eng.llm = None
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/a.rb")
    shown = local_result("A kind=model file=api/app/models/a.rb:1\n  <- B#x (calls) api/app/models/b.rb:9-11")
    eng._track("graph_query", {"name": "A"}, shown, tracker)
    assert tracker.surfaced == {"api/app/models/a.rb", "api/app/models/b.rb"}, "the node's own file is owed whole"
    assert tracker.surfaced_ranges == {"api/app/models/b.rb": (9, 11)}
    step = planner.Step("locate", "x")
    verdict = eng._accept_finish(step, {"evidence": "api/app/models/a.rb:1"}, tracker)
    assert verdict.startswith("search_repo or the graph listed files"), verdict
    assert tracker.owed_reads == [{"path": "api/app/models/b.rb", "start_line": 9, "end_line": 11}]
    history = []
    assert eng._read_owed(history, tracker) == ["read_file api/app/models/b.rb"]
    body = history[-1]["content"]
    assert "def x" in body and "# 2" not in body and "(lines 9-11 of 12" in body, body
    assert "api/app/models/b.rb" in tracker.ranges_read and "api/app/models/b.rb" not in tracker.files_read
    assert eng._accept_finish(step, {"evidence": "api/app/models/a.rb:1 and api/app/models/b.rb:9"}, tracker) is True
    # "todas" wants the whole list: the dependents are read whole, as before.
    whole = BudgetTracker()
    whole.instruction = "Question: todas las vistas que llaman a A"
    eng._track("graph_query", {"name": "A"}, shown, whole)
    assert "api/app/models/b.rb" in whole.surfaced and whole.surfaced_ranges == {}
    whole.note_read("api/app/models/a.rb")
    eng._accept_finish(step, {"evidence": "api/app/models/a.rb:1"}, whole)
    assert whole.owed_reads == [{"path": "api/app/models/b.rb"}]


def test_the_corpus_is_reindexed_when_its_counts_differ_from_the_tree():
    from agentic_os_harness.research import corpus, index
    eng = Engine.__new__(Engine)
    notes, calls = [], []
    eng.on_event = lambda kind, text: notes.append(text)
    real = (index.counts, index.replace, corpus.comments, corpus.ts_comments, corpus.commits)
    try:
        index.counts = lambda: {"comment": 5, "commit": 2}
        index.replace = lambda kind, chunks: calls.append((kind, len(chunks))) or len(chunks)
        corpus.comments = lambda root: [{"source": "a.rb:1", "content": "a"}] * 3
        corpus.ts_comments = lambda root: [{"source": "b.ts:1", "content": "b"}] * 2
        corpus.commits = lambda root: [{"source": "commit:1", "content": "c"}] * 2
        assert eng._refresh_stale_corpus() == "corpus current" and calls == []
        corpus.commits = lambda root: [{"source": "commit:1", "content": "c"}] * 3
        corpus.ts_comments = lambda root: [{"source": "b.ts:1", "content": "b"}] * 4
        assert eng._refresh_stale_corpus() == "corpus reindexed: comment 7, commit 3"
        assert calls == [("comment", 7), ("commit", 3)]

        def broken():
            raise RuntimeError("db")
        index.counts = broken
        assert eng._refresh_stale_corpus() == "corpus not refreshed: db"
    finally:
        index.counts, index.replace, corpus.comments, corpus.ts_comments, corpus.commits = real


def test_commit_groups_check_every_file_lands_in_exactly_one_group():
    scope = ["api/config/routes.rb", "frontend/src/a.ts"]
    ok, why = planner.commit_groups({"groups": [{"message": "Route", "paths": ["api/config/routes.rb"]},
                                                 {"message": "Client", "paths": ["frontend/src/a.ts"]}]}, scope)
    assert why == "" and [g["message"] for g in ok] == ["Route", "Client"]
    assert planner.commit_groups({}, scope) == (None, "no groups list")
    assert planner.commit_groups({"groups": [{"message": "", "paths": scope}]}, scope) == (None, "a group has no message")
    assert planner.commit_groups({"groups": [{"message": "x", "paths": ["api/config/routes.rb"]}]}, scope) == \
        (None, "in no group: frontend/src/a.ts")
    assert planner.commit_groups({"groups": [{"message": "x", "paths": scope}, {"message": "y", "paths": scope[:1]}]},
                                 scope) == (None, "api/config/routes.rb appears in two groups")
    assert planner.commit_groups({"groups": [{"message": "x", "paths": scope + ["api/x.rb"]}]}, scope) == \
        (None, "api/x.rb is not among the files to commit")


def test_wait_for_approval_reads_the_users_word_from_the_approvals_file():
    from agentic_os_harness import cli
    real = cli.APPROVALS
    cli.APPROVALS = Path(tempfile.mkdtemp()) / "approvals"
    os.environ["AGENT_APPROVAL_WAIT"] = "0"
    try:
        assert cli.wait_for_approval("abcdef0123456789") is None, "no file within the wait: the run ends as planned"
        assert cli.APPROVALS.is_dir(), "the wait creates the directory the user writes into"
        for word, expected in (("ok", "ok"), ("Implementa\n", "ok"), ("dale", "ok"), ("", "ok"), ("no", None),
                               ("faltan los tests de la API", "faltan los tests de la API")):
            (cli.APPROVALS / "abcdef01").write_text(word)
            os.environ["AGENT_APPROVAL_WAIT"] = "5"
            assert cli.wait_for_approval("abcdef0123456789") == expected, word
            assert not (cli.APPROVALS / "abcdef01").exists(), "the word is consumed"
    finally:
        cli.APPROVALS = real
        os.environ.pop("AGENT_APPROVAL_WAIT", None)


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
    assert report.startswith("**Goal:** one test") and "- done: api/test/models/a_test.rb - written" in report, report
    assert "Review: 0 finding(s) sent back to fix; last pass 0 finding(s)" in report and report.endswith("Discarded: nothing")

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


def test_no_lessons_are_written_for_a_success():
    from agentic_os_harness.memory import episodic, semantic
    from agentic_os_harness.reflect import postmortem
    calls = []
    real = (postmortem.lessons, episodic.record, semantic.remember)
    postmortem.lessons = lambda llm, episode: calls.append(episode["result"]) or "lesson"
    episodic.record, semantic.remember = (lambda episode: None), (lambda *a, **k: None)
    try:
        eng = Engine.__new__(Engine)
        eng.llm = eng.light = type("L", (), {"tokens_in": 0, "tokens_cached": 0, "tokens_out": 0, "cost_usd": 0.0})()
        eng.on_event = lambda kind, text: None
        for result, stop in (("success", "completed"), ("stopped", "gates failed: x"), ("paused", "paused (x)")):
            episode = {"stop_reason": stop, "result": result, "family": "add", "trace_id": "ab" * 16}
            eng._close_episode(episode, "i", type("C", (), {"span_id": 1})())
        assert calls == ["stopped", "paused"], calls
    finally:
        postmortem.lessons, episodic.record, semantic.remember = real


# Run dcc41ecc (var/run-20261108-162242.log): four files written, every suite green, and `result: stopped`.
ESLINT_262 = ("\n{root}/frontend/src/views/serviceOrders/components/ServiceOrderLinesManager.tsx\n"
              "  262:15  error    'allNonTransferable' is assigned a value but never used  @typescript-eslint/no-unused-vars\n"
              "  494:25  warning  Callbacks must be listed after all other props           react/jsx-sort-props\n\n"
              "✖ 2 problems (1 error, 1 warning)\n  0 errors and 1 warning potentially fixable with the `--fix` option.\n")


def test_eslint_is_judged_against_what_the_file_carried_before_the_run():
    # A no-unused-vars at HEAD:262 sent the build back to fix, where the model deleted a line the plan never named.
    from agentic_os_harness.engine import baseline
    from agentic_os_harness.tools import node
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    view = "frontend/src/views/serviceOrders/components/ServiceOrderLinesManager.tsx"
    (root / view).parent.mkdir(parents=True)
    (root / view).write_text("const x = 1\n")
    red = ToolResult(False, ESLINT_262.format(root=root), error="env exited 1")
    rule = ("@typescript-eslint/no-unused-vars", "'allNonTransferable' is assigned a value but never used")
    assert node.eslint_errors(red.content) == {view: {rule: "262:15"}}, "warnings are not the gate's"
    eng = Engine.__new__(Engine)
    notes = []
    eng.on_event = lambda kind, text: notes.append(text)
    tracker = BudgetTracker()
    real = node.run_eslint
    node.run_eslint = lambda paths=None: red
    try:
        tracker.baselines.measure(view, notes.append)
        tracker.baselines.measure(view, notes.append)
    finally:
        node.run_eslint = real
    assert notes == [f"eslint baseline: 1 offences already in {view}"], notes
    tracker.note_write(view)
    eng._track("run_eslint", {"paths": [view]}, red, tracker)
    assert tracker.ok["run_eslint"], "the offence predates the run"
    assert tracker.gates["run_eslint"] == "✖ 2 problems (1 error, 1 warning); 0 new in the files this run wrote", tracker.gates
    note = eng._baseline_note("run_eslint", red, tracker)
    assert note.startswith("\n(the offences above predate this run"), "the model hears the gate"
    newer = ToolResult(False, red.content.replace(
        "494:25  warning  Callbacks must be listed after all other props           react/jsx-sort-props",
        "270:3   error    'y' is defined but never used                          @typescript-eslint/no-unused-vars"),
        error="env exited 1")
    eng._track("run_eslint", {"paths": [view]}, newer, tracker)
    assert not tracker.ok["run_eslint"]
    tracker.ok["run_tsc"] = True
    assert eng._gate_verdict(tracker, "bug") == (
        f"gates failed: eslint: 1 new error in the files this run wrote: {view}:270:3 'y' is defined but never used "
        "(@typescript-eslint/no-unused-vars)")


def test_the_verify_line_says_when_the_tsc_gate_accepted_pre_existing_errors():
    # The report read "run_tsc: type errors in the given files" while the transcript's note said the gate accepted them.
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    fake_root()
    tracker = BudgetTracker()
    tracker.baselines.whole["run_tsc"] = {("src/utils/jsonApi.ts", "error TS2322: Type 'A' is not assignable to type 'B'.")}
    tracker.note_write("frontend/src/utils/jsonApi.ts")
    red = ToolResult(False, "71 type errors in the project, 1 in the given files\n"
                            "src/utils/jsonApi.ts(183,5): error TS2322: Type 'A' is not assignable to type 'B'.",
                     error="type errors in the given files")
    eng._track("run_tsc", {"paths": ["frontend/src/utils/jsonApi.ts"]}, red, tracker)
    assert tracker.ok["run_tsc"] and tracker.baselines.accepted("run_tsc", red, tracker)
    assert tracker.gates["run_tsc"] == "71 type errors in the project, 1 in the given files; 0 new in the files this run wrote"
    fresh = ToolResult(False, "72 type errors in the project, 2 in the given files\n" + red.content.splitlines()[1]
                       + "\nsrc/utils/jsonApi.ts(1532,5): error TS2339: Property 'z' does not exist.",
                       error="type errors in the given files")
    eng._track("run_tsc", {"paths": ["frontend/src/utils/jsonApi.ts"]}, fresh, tracker)
    assert not tracker.ok["run_tsc"] and tracker.gates["run_tsc"] == "72 type errors in the project, 2 in the given files"
    tracker.ok["run_eslint"] = True
    assert eng._gate_verdict(tracker, "bug") == ("gates failed: tsc: 1 new type error in the files this run wrote: "
                                                 "src/utils/jsonApi.ts: error TS2339: Property 'z' does not exist.")


def test_a_replanned_fix_may_close_without_a_write_when_its_notes_dispute_the_gate():
    # The render gate asked for a test the bug family could not create; fix was refused twice with "no file has been
    # written yet" and the run stopped with 4/4 items written and every other gate green.
    from agentic_os_harness.engine import replan
    plan = planner.build_plan("bug")
    gates = plan.steps[3]
    fix = next(s for s in plan.steps if s.name == "fix")
    view = "frontend/src/views/x/X.tsx"
    eng = Engine.__new__(Engine)
    bare = BudgetTracker()
    bare.seen_paths.add(view)
    assert eng._accept_finish(fix, {"evidence": view, "notes": "gates: nothing to write"}, bare) \
        == "no file has been written yet", "before a replan the notes are no exit"
    tracker = BudgetTracker()
    tracker.note_write(view)
    gates.status = "failed"
    history = []
    assert replan.replan(plan, gates, tracker, f"gates failed: render test for {view} missing", history) == "fix"
    assert "run_tsc, run_eslint" in history[-1]["content"] and "gates: <why" in history[-1]["content"], history[-1]
    refused = eng._accept_finish(fix, {"evidence": view}, tracker)
    assert refused.startswith("no file has been written yet") and "gates: <why" in refused, refused
    assert eng._accept_finish(fix, {"evidence": view, "notes": "gates: the view has no render test; none was asked for"},
                              tracker) is True
    assert tracker.gates_outcome == "the view has no render test; none was asked for"


def test_association_dependents_are_citable_but_not_owed():
    # graph_query ServiceOrder listed CustomerAsset (has_many), Invoice (has_one) and ServiceOrderUserAssignment
    # (belongs_to); diagnose was refused for them and the harness read three models the price task never needed.
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    eng._track("graph_query", {"name": "ServiceOrder"}, local_result(
        "ServiceOrder kind=class file=api/app/models/service_order.rb:1\n"
        "  <- CustomerAsset (has_many) api/app/models/customer_asset.rb:3\n"
        "  <- Invoice (has_one) api/app/models/invoice.rb:3\n"
        "  <- ServiceOrderUserAssignment (belongs_to) api/app/models/service_order_user_assignment.rb:3\n"
        "  <- ServiceOrderSerializer#line_attrs (calls) api/app/serializers/service_order_serializer.rb:120-160"), tracker)
    assert tracker.surfaced == {"api/app/models/service_order.rb", "api/app/serializers/service_order_serializer.rb"}, \
        tracker.surfaced
    assert "api/app/models/invoice.rb:3" in tracker.seen_paths, "an association is still citable"


def test_postmortem_summary_carries_the_gates_the_replans_and_the_rejections():
    # The lesson said "No graph tool was consulted" (graph_calls 6) and blamed the rejections on the render test: the
    # summary carried the steps and the tool counts, not the gates, the replans or the finish rejections.
    from agentic_os_harness.reflect import postmortem
    episode = {"instruction": "i", "result": "stopped", "stop_reason": "finish rejected twice: no file has been written yet",
               "rounds": 32, "graph_calls": 6, "replans": {"gates": 2},
               "gates": {"run_tests": "SUMMARY runs=138 failures=0 errors=0",
                         "run_tsc": "3 in the given files; 0 new in the files this run wrote"},
               "rejections": ["no file has been written yet", "no file has been written yet"],
               "steps": [{"name": "fix", "status": "failed", "evidence": "e"}], "trace": []}
    text = postmortem.summary(episode)
    assert "graph calls: 6" in text and "replans: gates 2" in text, text
    assert ("gates: run_tests: SUMMARY runs=138 failures=0 errors=0; "
            "run_tsc: 3 in the given files; 0 new in the files this run wrote") in text, text
    assert "finish rejected: no file has been written yet (x2)" in text, text
    assert "gates: none ran" in postmortem.summary({"instruction": "i", "result": "success", "stop_reason": "completed",
                                                    "rounds": 1, "steps": []})

    class Fake:
        tokens_in = tokens_out = 0

        def chat(self, messages, tools):
            return {"role": "assistant", "content": '<function=finish_step{"evidence": ""}></function>'}, {}
    eng = Engine.__new__(Engine)
    eng.llm = Fake()
    eng.on_event = lambda kind, text: None
    os.environ["AGENT_MAX_ROUNDS"] = "1"
    try:
        tracker = BudgetTracker()
        plan = planner.build_plan("bug")
        eng._run_step(plan.steps[1], plan, [], tracker, "sys", "")
    finally:
        del os.environ["AGENT_MAX_ROUNDS"]
    assert tracker.rejections == ["evidence must not be empty"], "the episode carries what the gates refused"


def test_the_engine_leaves_the_episode_recorded_note_to_the_cli():
    # The log carried "[note] episode recorded" three times: before "answer ready" at the plan and twice at the end;
    # cli.closing_lines is the one line the log reader waits for.
    from agentic_os_harness.memory import episodic, semantic
    from agentic_os_harness.reflect import postmortem
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = type("B", (), {"tokens_in": 0, "tokens_out": 0})()
    events = []
    eng.on_event = lambda kind, text: events.append(text)
    real = postmortem.lessons, episodic.record, semantic.remember
    postmortem.lessons, episodic.record, semantic.remember = (lambda llm, e: ""), (lambda e: None), (lambda *a: 0)
    try:
        eng._close_episode({"stop_reason": "completed", "result": "success", "family": "bug", "trace_id": "ab" * 16}, "i",
                           type("C", (), {"span_id": 1})())
    finally:
        postmortem.lessons, episodic.record, semantic.remember = real
    assert events == [], events


def test_memory_off_neither_recalls_nor_stores():
    from agentic_os_harness.memory import semantic
    from agentic_os_harness.research import index
    calls = []
    real = index.search, index.embed, index.connect
    index.search = lambda *a, **k: calls.append("search") or [{"id": 1, "score": 0.95, "content": "c", "source": "s"}]
    index.embed = lambda *a, **k: calls.append("embed") or [[0.0]]
    index.connect = lambda *a, **k: calls.append("connect")
    os.environ["AGENT_MEMORY"] = "off"
    try:
        assert semantic.recall("fix the price") == []
        assert semantic.remember("a lesson", "trace:y", "fix the price") == 0
        assert calls == [], "148 of 159 eval episodes recalled a lesson an earlier run of the same task wrote"
    finally:
        index.search, index.embed, index.connect = real
        os.environ.pop("AGENT_MEMORY")


def test_verdict_v2_grades_the_outcome_and_measures_the_process():
    from evals import run
    expected = {"allowed": ["a.rb"], "family": "bug", "min_runs": 10}
    slow = {"result": "success", "stop_reason": "completed", "rounds": 90, "tokens": 9_000_000, "duration": 3000.0,
            "graph_calls": 0, "open_claims": 7, "answer": "", "suite_ok": True, "runs": 10, "touched": ["a.rb"],
            "written": ["a.rb"], "check_ok": True, "judge": None, "flags": [], "unresolved_cites": [], "facts": None}
    assert run.verdict(slow, expected) == [], "a slow, costly, correct run passes; its cost is a column"
    for gone in ("rounds", "tokens_ok", "fast", "graph_used", "closed", "must_cite"):
        assert not hasattr(run, gone) or getattr(run, gone) not in run.CRITERIA, gone
    assert {run.rounds_used, run.graph_calls_count, run.duration_seconds} <= set(run.COUNTS)
    assert run.verdict({**slow, "written": []}, expected) == ["wrote"], "an add or a fix that wrote nothing did nothing"
    assert run.verdict({**slow, "suite_ok": False, "touched": [], "written": []}, expected) == ["suite", "wrote"]
    assert run.verdict({**slow, "flags": ["assertion_changed"]}, expected) == ["flags_ok"]
    assert run.verdict({**slow, "runs": 9}, {**expected, "min_runs": None}, ) == [], "no floor: the baseline's"
    assert run.verdict({**slow, "runs": 9, "baseline_runs": 10}, {**expected, "min_runs": None}) == ["runs"]
    question = {"allowed": [], "family": "question", "facts": [{"claim": "x"}]}
    answered = {**slow, "touched": [], "written": [], "facts": ["stated"]}
    assert run.verdict(answered, question) == []
    assert run.verdict({**answered, "facts": ["contradicted"]}, question) == ["facts_ok"]
    assert run.verdict({**answered, "facts": None}, question) == ["facts_ok"], "an ungraded answer is not a pass"
    assert run.verdict({**answered, "written": ["a.rb"], "touched": ["a.rb"]}, question) == ["touched", "wrote"]
    refused = {**slow, "suite_ok": False, "touched": [], "written": []}
    assert run.verdict(refused, {"allowed": [], "family": "bug", "expect": "no_change"}) == [], \
        "told not to touch the file that holds the cause: the mutation stays red and that is right"


def test_accept_tests_are_planted_from_the_task_folder():
    from evals import run
    accept, root = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    (accept / "t1/api/test/evals_accept").mkdir(parents=True)
    (accept / "t1/api/test/evals_accept/t1_test.rb").write_text("# hidden\n")
    real = run.ACCEPT
    run.ACCEPT = accept
    try:
        assert run.plant_accept("t1", str(root)) == ["api/test/evals_accept/t1_test.rb"]
        assert (root / "api/test/evals_accept/t1_test.rb").read_text() == "# hidden\n"
        assert run.plant_accept("t2", str(root)) == [], "a task without hidden tests plants nothing"
    finally:
        run.ACCEPT = real


def test_facts_judge_labels_each_reference_fact():
    from evals import judge

    class Fake:
        def __init__(self, text):
            self.text = text

        def chat(self, messages, tools=None):
            return {"content": self.text}, {}

    real = judge.prompts.get
    judge.prompts.get = lambda name, **kw: f"<{name}>"
    try:
        facts = [{"claim": "a"}, {"claim": "b"}]
        assert judge._facts(Fake('{"facts": ["stated", "contradicted"], "reason": "r"}'), "q", "ans", facts) == \
            {"facts": ["stated", "contradicted"], "reason": "r"}
        assert judge._facts(Fake('{"facts": ["stated"]}'), "q", "ans", facts) is None, "one label per fact, or nothing"
        assert judge._facts(Fake('{"facts": ["stated", "maybe"]}'), "q", "ans", facts) is None
    finally:
        judge.prompts.get = real


def test_restore_removes_an_untracked_directory():
    # Experiment 31: the hidden tests planted under api/test/evals_accept/ are one `?? dir/` line of git status, and
    # unlink on a directory raised PermissionError: d04, d05 and d06 ended without a row.
    import subprocess
    from evals import mutate
    root = tempfile.mkdtemp()
    repo = str(Path(root) / "api")
    Path(repo).mkdir()
    (Path(repo) / "a.rb").write_text("x = 1\n")
    git = ["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    (Path(repo) / "test/evals_accept").mkdir(parents=True)
    (Path(repo) / "test/evals_accept/x_test.rb").write_text("x\n")
    assert mutate.status(root) == ["?? api/test/"]
    mutate.restore(root)
    assert mutate.status(root) == [] and not (Path(repo) / "test").exists()


def test_written_counts_a_removed_method():
    # d07 of experiment 31 deleted a method with remove_method and `wrote` graded it as a run that wrote nothing.
    from evals.run import written
    trace = [{"role": "assistant", "tool_calls": [{"function": {
        "name": "remove_method", "arguments": '{"path": "api/app/models/branch.rb", "name": "warehouse_ids_for"}'}}]}]
    assert written({"trace": trace}) == ["api/app/models/branch.rb"]


def test_a_cite_of_a_line_the_run_deleted_resolves_against_head():
    # The plan cites the tree before the change: d07's "branch.rb:43-46" named the method it then removed, and the
    # file ended at line 42.
    import subprocess
    from evals.run import unresolved_cites
    root = tempfile.mkdtemp()
    target = Path(root) / "api/app/models/branch.rb"
    target.parent.mkdir(parents=True)
    target.write_text("x\n" * 47)
    git = ["git", "-C", root, "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(["git", "-C", root, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    target.write_text("x\n" * 42)
    answer = "removed (api/app/models/branch.rb:43), never there (api/app/models/branch.rb:48)"
    assert unresolved_cites(answer, root) == ["api/app/models/branch.rb:48"]


def test_allowed_names_a_new_test_by_pattern():
    # d04 of experiment 31 wrote purchase_order_remaining_invoiceable_amount_test.rb; the task allowed
    # purchase_order_test.rb, a file no tree held, so no run could have known the name.
    from evals.run import touched
    expected = {"allowed": ["api/app/models/purchase_order.rb", "api/test/models/purchase_order*_test.rb"]}
    wrote_both = {"touched": ["api/app/models/purchase_order.rb",
                              "api/test/models/purchase_order_remaining_invoiceable_amount_test.rb"]}
    assert touched(wrote_both, expected)
    assert not touched({"touched": ["api/test/models/account_test.rb"]}, expected)
    assert not touched({"touched": ["a.rb"]}, {"allowed": []})


def test_a_turn_with_no_event_ends_as_a_stall_long_before_the_turn_timeout():
    # Experiment 31: four turns (d02, d05 twice, d15) sent their message, got `rate_limit_event` at +1 s and nothing
    # more, and each waited the whole 300 s. With partial messages a healthy turn is never silent that long.
    import queue
    import time
    from agentic_os_harness.engine import backends
    cli = backends.ClaudeCLI("sonnet")
    started = []
    real = backends.subprocess.Popen
    backends.subprocess.Popen = lambda cmd, **kw: started.append(cmd) or type("P", (), {"stdout": [], "stderr": []})()
    try:
        cli._start("S")
    finally:
        backends.subprocess.Popen = real
    assert "--include-partial-messages" in started[0], "without them a long reply is silent while it is written"
    killed = []
    cli.proc = type("P", (), {"stdin": type("S", (), {"write": lambda s, d: None, "flush": lambda s: None})(),
                              "poll": lambda s: None, "kill": lambda s: killed.append(True)})()
    cli.events = queue.Queue()
    cli.events.put(json.dumps({"type": "rate_limit_event"}) + "\n")
    cli.TURN_TIMEOUT, cli.STALL_TIMEOUT = 3, 0.2
    began = time.monotonic()
    try:
        cli._turn([{"role": "system", "content": "S"}, {"role": "system", "content": "guidance"},
                   {"role": "system", "content": "plan"}, {"role": "user", "content": "one"}],
                  registry.tools_for_step("locate"))
        raise AssertionError("a silent turn must not return")
    except backends.LLMError as exc:
        assert "stalled" in str(exc) and "rate_limit_event" in str(exc), exc
    assert killed and time.monotonic() - began < 2


def test_an_offence_an_edit_moved_is_not_new():
    # d09 of experiment 31: its three controllers already ended in two misaligned `end`s, and rubocop names the line in
    # the message ("end at 52, 0 ..."). Deleting 28 lines above moved them to 24 and the gate called them new: one replan.
    from agentic_os_harness.engine.baseline import Baselines
    from agentic_os_harness.tools.format import ToolResult
    fake_root()
    path = "api/app/x.rb"
    baselines = Baselines()
    baselines.before["run_rubocop"] = {path: {("Layout/EndAlignment", "end at 52, 0 is not aligned with module at 4, 2.")}}
    moved = ToolResult(False, "app/x.rb:24:1: W: [Correctable] Layout/EndAlignment: "
                              "end at 24, 0 is not aligned with module at 4, 2.\n")
    assert baselines.judge("run_rubocop", moved, {path}) is True, baselines.new
    other = ToolResult(False, "app/x.rb:3:1: C: Style/Foo: something else.\n")
    assert baselines.judge("run_rubocop", other, {path}) is False


def test_a_new_test_is_asked_only_where_no_existing_test_proves_the_change():
    # Experiment 31: four bug plans added a test beside one already red for the bug (the judge: "which the fix did not
    # need") and a refactor wrote two; the two bug plans that cited the red test instead were graded 5.0.
    goals = {family: next(s.goal for s in planner.build_plan(family).steps if s.name == planner.PLAN_STEP[family])
             for family in ("bug", "add", "refactor", "delete")}
    for family in ("bug", "add"):
        assert "(new file)" in goals[family] and "already red" in goals[family], family
    for family in ("refactor", "delete"):
        assert "no new test" in goals[family] and "already red" not in goals[family], family
    src = " ".join(erp_prompt_source().split())
    assert "a test you wrote must fail" not in src, "a test already red for the bug proves the change too"
    assert "already red for the change is that test" in src, "the system prompt states the same rule as the plan step"


def test_text_calls_read_a_json_body_inside_invoke():
    # d06 of experiment 32: every call came as <invoke name="x">{json}</invoke>; with no <parameter> tags list_files ran
    # four times with no path ("api/ frontend/ .git"), search_repo was dropped, and the run stopped with no evidence.
    from agentic_os_harness.engine.loop import text_calls
    text = (' <invoke name="list_files">{"path": "frontend/src/utils"}</invoke> <invoke name="search_repo">'
            '{"pattern": "clabe|CLABE"}</invoke>\n<invoke name="read_file">{"path": "a.ts", "start_line": 3}</invoke>')
    assert [(name, json.loads(args)) for name, args in text_calls(text)] == [
        ("list_files", {"path": "frontend/src/utils"}), ("search_repo", {"pattern": "clabe|CLABE"}),
        ("read_file", {"path": "a.ts", "start_line": 3})]


def test_a_carry_refusal_reads_the_dismissed_file_for_the_model():
    # d12 of experiment 32: told "read them", the model had only finish_step left (research was over) and answered
    # "only finish_step is available"; the plan went on without the file.
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    (root / "api/app/models/b.rb").write_text("class B\n  def can_delete? = true\nend\n")
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    tracker.instruction = "Fix can_delete in A"
    tracker.note_read("api/app/models/a.rb")
    tracker.surfaced = {"api/app/models/a.rb", "api/app/models/b.rb"}
    verdict = eng._accept_finish(planner.Step("locate", "x"), {"evidence": shaped("api/app/models/a.rb:1"),
                                                               "notes": "api/app/models/b.rb: not this"}, tracker, "add")
    assert verdict.startswith("named in notes without being read") and "read for you below" in verdict, verdict
    assert tracker.owed_reads == [{"path": "api/app/models/b.rb"}]


def test_a_plan_that_edits_a_file_it_has_not_read_has_it_read_first():
    # d12 of experiment 32: the plan said "that destroy body I have not read" of the controller its step 2 edits; the
    # line it skipped (`if @so.completed?`) was the answer, and experiment 31 read it and closed with no_change.
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/controllers").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    (root / "api/app/controllers/c.rb").write_text("class C\n  def destroy\n  end\nend\n")
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    tracker = BudgetTracker()
    tracker.note_read("api/app/models/a.rb")
    evidence = ("**Goal:** g\n**Prior art:** none\n1. api/app/models/a.rb:3 - add can_delete? - "
                "api/test/models/a_test.rb (new file) fails without it\n2. api/app/controllers/c.rb:2 - guard destroy - "
                "the request test\n3. api/test/models/b_test.rb (new file) - proves it\n**Risks:** none\nDiscarded: none")
    step = planner.Step("diagnose", "x")
    verdict = eng._accept_finish(step, {"evidence": evidence}, tracker, "bug")
    assert verdict.startswith("the plan edits files it has not read: api/app/controllers/c.rb;"), verdict
    assert tracker.owed_reads == [{"path": "api/app/controllers/c.rb"}], "a file marked new is never owed"
    tracker.owed_reads = []
    tracker.note_read("api/app/controllers/c.rb")
    assert eng._accept_finish(step, {"evidence": evidence}, tracker, "bug") is True


def test_a_runaway_turn_is_interrupted_and_returns_what_it_wrote():
    # d05 of experiment 32: the first turn of locate streamed text for the whole 300 s (last event: a `</invoke>` delta)
    # while the other 179 chats took 26.5 s at most and wrote 12,460 characters at most. The stall guard never fired.
    import queue
    from agentic_os_harness.engine import backends

    def delta(text):
        return json.dumps({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                                              "delta": {"type": "text_delta", "text": text}}}) + "\n"

    def turn(chunks, **limits):
        cli = backends.ClaudeCLI("sonnet")
        sent = []
        cli.proc = type("P", (), {"stdin": type("S", (), {"write": lambda s, d: sent.append(d), "flush": lambda s: None})(),
                                  "poll": lambda s: None, "kill": lambda s: None})()
        cli.events = queue.Queue()
        for chunk in chunks:
            cli.events.put(delta(chunk))
        cli.events.put(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True,
                                   "total_cost_usd": 0.01, "usage": {"output_tokens": 0}}) + "\n")
        for key, value in limits.items():
            setattr(cli, key, value)
        message, usage = cli._turn([{"role": "system", "content": "S"}, {"role": "system", "content": "guidance"},
                                    {"role": "system", "content": "plan"}, {"role": "user", "content": "one"}],
                                   registry.tools_for_step("locate"))
        return message["content"], [json.loads(d) for d in sent if "control_request" in d], usage

    content, interrupts, usage = turn(['<function=list_files{"path":"api"}></function>\n', "tool result: api/ ",
                                       "invented"] + ["more"] * 50)
    assert content == '<function=list_files{"path":"api"}></function>\n', content
    assert [i["request"]["subtype"] for i in interrupts] == ["interrupt"], "one interrupt, once the invented result began"
    assert usage["cost_usd"] == 0.01, "the interrupted turn is billed like any other"
    content, interrupts, _ = turn(["y" * 10] * 20, RUNAWAY_CHARS=50)
    assert content == "y" * 200 and len(interrupts) == 1, "past the cap the turn ends with what it wrote"


def test_a_plan_item_that_edits_an_existing_file_closes_only_when_it_is_written():
    # Run b1a595b7: item 1 opened with the serializer it edits (file:line, as the plan prompt asks) and named its new
    # test after the dash. The test was written, the item closed, the report said the serializer changed, and git
    # showed it untouched: the run ended "success" with the bug it was asked to fix still there.
    line = ("1. api/app/serializers/branch_stock_serializer.rb:7 - reemplazar el atributo. Gate: test nuevo "
            "api/test/serializers/branch_stock_serializer_test.rb (new file), que llama al serializer\n")
    item = planner.items(line, "bug")[0]
    assert item.targets == ["api/app/serializers/branch_stock_serializer.rb",
                            "api/test/serializers/branch_stock_serializer_test.rb"], item.targets
    plan = planner.build_plan("bug")
    plan.items = [item]
    tracker = BudgetTracker()
    tracker.note_write("api/test/serializers/branch_stock_serializer_test.rb", created=True)
    planner.refresh_items(plan, tracker)
    assert item.status == "pending", "the test alone does not close the item"
    tracker.note_write("api/app/serializers/branch_stock_serializer.rb")
    planner.refresh_items(plan, tracker)
    assert item.status == "done"
    # The first file opens the line; a second existing file cited with a line is what the step follows, as before.
    following = planner.items("1. api/app/models/a.rb:3 - like api/app/models/b.rb:9 does; gate run_tests\n", "bug")[0]
    assert following.targets == ["api/app/models/a.rb"] and following.follows == ["api/app/models/b.rb"]
    new_first = planner.items("1. api/app/services/a.rb (new), following api/app/services/b.rb:4-20 - the service\n", "add")[0]
    assert new_first.targets == ["api/app/services/a.rb"], "a file marked new keeps the line to itself"


def test_the_report_marks_a_done_line_that_claims_a_file_the_run_never_wrote():
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    plan = planner.build_plan("bug")
    plan.steps[1].evidence = shaped("api/app/models/x.rb")
    plan.items = planner.items("1. api/app/models/x.rb:3 - the guard, the twin in api/app/models/y.rb:8 too - gate run_tests\n",
                               "bug")
    plan.items[0].status = "done"
    assert plan.items[0].follows == ["api/app/models/y.rb"]
    fix = next(s for s in plan.steps if s.name == "fix")
    fix.evidence = "1. api/app/models/x.rb:3 - guard added; api/app/models/y.rb:8 - the twin guarded too"
    tracker = green_tracker(627)
    tracker.note_write("api/app/models/x.rb")
    os.environ["AGENT_REVIEW"] = "off"
    try:
        assert eng._run_report(plan.steps[-1], plan, tracker) == "done"
    finally:
        del os.environ["AGENT_REVIEW"]
    assert ("- done: api/app/models/x.rb:3 - guard added; api/app/models/y.rb:8 - the twin guarded too "
            "[not written: api/app/models/y.rb]") in plan.steps[-1].evidence, plan.steps[-1].evidence


def test_gates_still_red_after_the_replans_pause_the_run_instead_of_finishing_it():
    import time
    eng = Engine.__new__(Engine)
    notes = []
    eng.on_event = lambda kind, text: notes.append(text)
    plan = planner.build_plan("bug")
    plan.items = planner.items("1. api/app/models/x.rb:3 - the guard - gate run_tests\n", "bug")
    plan.items[0].status = "done"
    gates = next(s for s in plan.steps if s.name == "gates")
    gates.status = "failed"
    tracker = BudgetTracker()
    stop = eng._pause_gates(gates, plan, tracker, "gates red", "b1a595b7" * 4)
    assert stop == "paused (gates: gates red; done 1/1)" and gates.status == "pending", (stop, gates.status)
    assert notes[-1] == "paused: gates red; continue with --resume b1a595b7", notes
    assert tracker.gates_outcome == "", "a red gate is no longer a footnote of the report"
    # The episode of a build whose fix closed with items pending is paused too, never "stopped (completed)".
    plan.items[0].status = "pending"
    for step in plan.steps:
        step.status = "done"

    class Fake:
        tokens_in = tokens_cached = tokens_out = 0
        cost_usd = 0.0
    eng.llm = eng.light = Fake()
    eng.defer_postmortem = False
    with _Patched():
        episode = eng._episode("i", "bug", plan.steps, "completed", tracker, time.monotonic(), [], plan=plan)
    assert episode["result"] == "paused" and episode["stop_reason"] == "paused (items pending; done 0/1 · pending: 1)", \
        (episode["result"], episode["stop_reason"])


def test_a_gate_that_cannot_run_is_unavailable_not_green():
    from agentic_os_harness.tools import node
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    tracker = green_tracker(627)
    tracker.runner_errors["run_tests"] = "run_tests ruby exited 1: bundler: command not found"
    assert eng._gate_verdict(tracker, "bug") == "gates unavailable: run_tests ruby exited 1: bundler: command not found"
    frontend = green_tracker(627)
    frontend.note_write("frontend/src/services/X.ts")
    frontend.note_tests({"runs": 627, "failures": 0, "errors": 0})
    frontend.ok["run_rubocop"] = frontend.ok["self_check"] = frontend.ok["run_tsc"] = frontend.ok["run_eslint"] = True
    frontend.gates["run_tsc"] = "tsc could not run"
    real = node.vitest_installed
    node.vitest_installed = lambda: False
    try:
        assert eng._gate_verdict(frontend, "bug") == "gates unavailable: run_tsc: tsc could not run"
        del frontend.gates["run_tsc"]
        assert eng._gate_verdict(frontend, "bug") is True, "no vitest and no test written: tsc and eslint were the gates"
        frontend.note_write("frontend/src/services/__tests__/X.test.ts")
        frontend.note_tests({"runs": 627, "failures": 0, "errors": 0})
        frontend.ok["run_rubocop"] = frontend.ok["self_check"] = frontend.ok["run_tsc"] = frontend.ok["run_eslint"] = True
        verdict = eng._gate_verdict(frontend, "bug")
        assert verdict.startswith("gates unavailable: run_vitest: vitest is not installed"), verdict
    finally:
        node.vitest_installed = real


def test_a_review_that_cannot_answer_keeps_its_reason_and_blocks_the_gates():
    from agentic_os_harness.engine.backends import LLMError
    from agentic_os_harness.reflect import review

    class Broken:
        def __init__(self, replies):
            self.replies, self.calls = replies, 0

        def chat(self, messages, tools):
            self.calls += 1
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return {"role": "assistant", "content": reply}, {}
    real_collect, real_get = review.collect, review.prompts.get
    review.collect = lambda paths, read=(), **kw: "diff"
    review.prompts.get = lambda name, **variables: name
    os.environ.pop("AGENT_REVIEW", None)
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    plan = planner.build_plan("bug")
    gates = plan.steps[3]
    try:
        tracker = green_tracker(627)
        tracker.review, tracker.review_at = None, -1
        eng.llm = Broken([LLMError("claude exited 1: rate limit"), "not json at all"])
        outcome = eng._run_gates(gates, plan, [], tracker)
        assert outcome == "review unavailable: unparseable: not json at all", outcome
        assert eng.llm.calls == 2, "asked once more before giving up"
        assert tracker.review is None and tracker.review_error == "unparseable: not json at all"
        assert "review: unavailable (unparseable: not json at all)" in gates.evidence, gates.evidence
        tracker.review_at = tracker.writes
        eng.llm = Broken(['{"findings": []}'])
        assert eng._run_gates(gates, plan, [], tracker) == "done", "a resumed run with no review asks again"
        assert tracker.review == [] and tracker.review_error == ""
    finally:
        review.collect, review.prompts.get = real_collect, real_get


def test_next_offers_commits_only_with_green_gates_and_a_review():
    from agentic_os_harness import cli
    fake_root()
    built = {"result": "success", "family": "bug", "written": ["api/app/models/a.rb"], "files_read": [], "steps": [],
             "trace_id": "ab" * 16, "gates": {"run_tests": "SUMMARY runs=627 failures=0 errors=0", "run_rubocop": "ok"},
             "review": []}
    assert cli.footer_lines(built)[-1].startswith("**Next:** commits on the current branch")
    red = {**built, "gates": {**built["gates"], "run_tests": "ruby exited 1"}}
    assert cli.footer_lines(red)[-1] == "**Next:** not ready for commits: run_tests: ruby exited 1 → `--resume abababab`", \
        cli.footer_lines(red)[-1]
    down = {**built, "gates": {**built["gates"], "run_tsc": "tsc could not run"}}
    assert cli.footer_lines(down)[-1].startswith("**Next:** not ready for commits: run_tsc: tsc could not run")
    judged = {**built, "gates": {**built["gates"], "run_rubocop": "ruby exited 1; 0 new in the files this run wrote",
                                 "run_eslint": "env exited 2; 0 new in the files this run wrote"}}
    assert cli.footer_lines(judged)[-1] == "**Next:** not ready for commits: run_eslint: env exited 2; 0 new in the files " \
                                           "this run wrote → `--resume abababab`", "old offences are green; a runner that never ran is not"
    unreviewed = {**built, "review": None}
    assert cli.footer_lines(unreviewed)[-1] == "**Next:** not ready for commits: review unavailable → `--resume abababab`"
    os.environ["AGENT_REVIEW"] = "off"
    try:
        assert cli.footer_lines(unreviewed)[-1].startswith("**Next:** commits on the current branch")
    finally:
        del os.environ["AGENT_REVIEW"]


def test_claude_bin_resolves_the_binary_off_path():
    from agentic_os_harness.engine import backends
    home = Path(tempfile.mkdtemp())
    (home / ".local/bin").mkdir(parents=True)
    (home / ".local/bin/claude").write_text("#!/bin/sh\n")
    (home / ".local/bin/claude").chmod(0o755)
    real_home, real_path = os.environ.get("HOME"), os.environ.get("PATH")
    os.environ["HOME"], os.environ["PATH"] = str(home), "/usr/bin"
    os.environ.pop("CLAUDE_BIN", None)
    backends.claude_bin.cache_clear()
    try:
        assert backends.claude_bin() == str(home / ".local/bin/claude")
        assert backends.ClaudeCLI("sonnet")._base_cmd()[0] == str(home / ".local/bin/claude")
        backends.claude_bin.cache_clear()
        os.environ["CLAUDE_BIN"] = "/opt/elsewhere/claude"
        assert backends.claude_bin() == "/opt/elsewhere/claude", "the env var wins, checked or not"
    finally:
        os.environ["HOME"], os.environ["PATH"] = real_home, real_path
        os.environ.pop("CLAUDE_BIN", None)
        backends.claude_bin.cache_clear()


def test_preflight_names_what_is_missing_before_a_token_is_spent():
    from agentic_os_harness import cli
    from agentic_os_harness.engine import backends
    root = fake_root()
    (root / "api").mkdir()
    (root / "frontend").mkdir()
    real = (os.environ.get("PHOENIX_COLLECTOR_ENDPOINT"), os.environ.get("CLAUDE_BIN"), cli.probe)
    os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "http://127.0.0.1:9"  # discard port: nothing listens
    os.environ["CLAUDE_BIN"] = str(root / "no-claude")
    backends.claude_bin.cache_clear()
    probed = []
    cli.probe = lambda cmd, problems: probed.append(cmd) or problems.append(f"{cmd[0]} exited 2: connection refused") or ""
    try:
        problems, warnings = cli.preflight()
    finally:
        cli.probe = real[2]
        for key, value in (("PHOENIX_COLLECTOR_ENDPOINT", real[0]), ("CLAUDE_BIN", real[1])):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        backends.claude_bin.cache_clear()
    heads = ["claude not runnable: ", "phoenix unreachable at http://127.0.0.1:9 (", "postgres: ", f"{root}/api/.env missing"]
    assert len(problems) == 4 and all(p.startswith(h) for p, h in zip(problems, heads, strict=True)), problems
    assert probed and probed[0][0].endswith("psql") and "select 1" in " ".join(probed[0])
    assert warnings == [f"frontend/node_modules/.bin has no tsc and no vitest: a run that writes under frontend/ pauses at "
                        f"the gates (npm ci in {root}/frontend)"], warnings


# The plan the user approved in run 4dd8ee02 (var/logs/run-20261116-095259.log), its four steps as the model wrote them.
PLAN_4DD8EE02 = """**Goal:** el costo unitario sale como objeto Money y la ubicación no existe en la cadena
**Prior art:** api/app/serializers/branch_stock_serializer.rb:13-15
1. api/app/serializers/branch_stock_serializer.rb:7 - sustituir unit_cost por un bloque numérico y añadir location_name; \
lo prueba api/test/serializers/branch_stock_serializer_test.rb (new file).
2. frontend/src/services/StockService.ts:8-24 y frontend/src/services/StockService.ts:81-102 - añadir locationName; \
lo prueba frontend/src/views/inventory/__tests__/StockTable.test.tsx (new file).
3. frontend/src/views/inventory/StockTable.tsx:46-56 - añadir columna 'Ubicación'; mismo test del punto 2.
4. Filtros: al leer el controlador de stocks en fix, corregir el parámetro que no filtre; lo prueba el mismo test del \
punto 2 o una prueba nueva en api/test/requests/branch_stocks_request_test.rb solo si el cambio la deja roja.
**Risks:** si unit_cost_cents es 0 el costo sigue mostrando '—'
Discarded: api/app/models/bin_stock.rb: es la ubicación por contenedor."""
WRITTEN_4DD8EE02 = ("api/app/serializers/branch_stock_serializer.rb", "api/test/serializers/branch_stock_serializer_test.rb",
                    "frontend/src/services/StockService.ts", "frontend/src/views/inventory/__tests__/StockTable.test.tsx",
                    "frontend/src/views/inventory/StockTable.tsx")


def test_a_plan_step_that_names_no_file_to_write_stays_open_not_a_closing_check():
    # Run 4dd8ee02: step 4 named only an existing test, read-only in a bug, so it became a "gate": the plan read
    # "3 + 1 closing check", fix never opened the controller and the report said "done 3/3".
    items = planner.items(PLAN_4DD8EE02, "bug")
    assert (items[3].n, items[3].status, items[3].targets) == (4, "pending", [])
    plan = planner.build_plan("bug")
    plan.items = items
    assert planner.items_line(plan) == "done 0/4 · pending: 1, 2, 3, 4"
    planner.refresh_items(plan, BudgetTracker())
    assert items[3].status == "pending", "no target is not every target written"
    assert planner.items("4. Filtros: corregir el parámetro que no filtre", "bug")[0].status == "pending", \
        "work that names no file is still work"
    assert planner.items("5. Cierre: run_tests de toda la suite en verde, run_rubocop y self_check.", "bug")[0].status == "gate"


def test_an_open_plan_item_closes_on_fixs_line_for_it_or_is_deferred_with_its_reason():
    eng = Engine.__new__(Engine)

    def built():
        plan = planner.build_plan("bug")
        plan.items = planner.items(PLAN_4DD8EE02, "bug")
        tracker = BudgetTracker()
        for path in WRITTEN_4DD8EE02:
            tracker.note_write(path)
        planner.refresh_items(plan, tracker)
        return plan, tracker, next(s for s in plan.steps if s.name == "fix")
    plan, tracker, fix = built()
    evidence = "1. api/app/serializers/branch_stock_serializer.rb:7 - unit_cost sale como número"
    first = eng._accept_finish(fix, {"evidence": evidence}, tracker, "bug", plan)
    assert first.startswith("plan items still pending: 4 (no file named)"), first
    # The note the build of run 4dd8ee02 wrote, word for word: the harness dropped it and printed "done 3/3".
    notes = "item 4: no se hizo; no leí el controlador de stocks"
    assert eng._accept_finish(fix, {"evidence": evidence, "notes": notes}, tracker, "bug", plan) is True
    assert (plan.items[3].status, plan.items[3].reason) == ("deferred", "no se hizo; no leí el controlador de stocks")
    assert planner.items_line(plan) == "done 3/4 · deferred: 4"
    plan, tracker, fix = built()
    tracker.note_write("api/app/controllers/api/v1/branch_stocks_controller.rb")
    done = evidence + "\n4. api/app/controllers/api/v1/branch_stocks_controller.rb:46 - el filtro q también busca por nombre"
    assert eng._accept_finish(fix, {"evidence": done}, tracker, "bug", plan) is True
    assert plan.items[3].status == "done" and planner.items_line(plan) == "done 4/4"
    plan, tracker, fix = built()
    unwritten = evidence + "\n4. api/app/controllers/api/v1/branch_stocks_controller.rb:46 - ya filtraba"
    assert eng._accept_finish(fix, {"evidence": unwritten}, tracker, "bug", plan) is not True, \
        "a line that names an unwritten file"


def test_a_plan_whose_step_names_no_file_is_refused_once_with_the_step_named():
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    plan = planner.build_plan("bug")
    diagnose = next(s for s in plan.steps if s.name == "diagnose")
    tracker = BudgetTracker()
    for path in ("api/app/serializers/branch_stock_serializer.rb", "frontend/src/services/StockService.ts",
                 "frontend/src/views/inventory/StockTable.tsx"):
        tracker.note_read(path)
    refusal = eng._accept_finish(diagnose, {"evidence": PLAN_4DD8EE02}, tracker, "bug", plan)
    assert refusal is not True and refusal.startswith("step 4 names no file it changes"), refusal
    assert "Discarded" in refusal and tracker.kept_evidence["diagnose"] == PLAN_4DD8EE02
    assert eng._accept_finish(diagnose, {"evidence": PLAN_4DD8EE02}, tracker, "bug", plan) is True, "refused once"
    whole = BudgetTracker()
    whole.note_read("api/app/serializers/branch_stock_serializer.rb")
    three = "\n".join(line for line in PLAN_4DD8EE02.splitlines() if not line.startswith(("4.", "punto 2 o")))
    assert eng._accept_finish(diagnose, {"evidence": three}, whole, "bug", plan) is True, "every step names its file"


RED_INVOICE = ("Failure:\nInvoiceSerializerTest#test_exposes_the_supplier_name "
               "[test/serializers/invoice_serializer_test.rb:13]:\nExpected: \"Proveedora Acme\"\n  Actual: nil\n\n"
               "bin/rails test test/serializers/invoice_serializer_test.rb:10\n\n")


def test_a_suite_red_only_in_tests_red_before_the_run_is_not_the_runs_gate():
    # Run 4dd8ee02: InvoiceSerializerTest was red on master (b945c2a) and "gates red" has no way out for a bug, whose
    # existing tests are read-only. Judged as rubocop's offences are: what the tree carried before the run is not the run's.
    from agentic_os_harness import cli
    from agentic_os_harness.tools.format import ToolResult
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    invoice = "api/test/serializers/invoice_serializer_test.rb"

    def after_suite(failures=1, wrote=(), plan_text="**Goal:** g\n1. app/models/x.rb:1 - the fix\nDiscarded: none"):
        tracker = green_tracker(627)
        for path in wrote:
            tracker.note_write(path)
        tracker.ok["run_rubocop"] = tracker.ok["self_check"] = True
        tracker.review, tracker.review_at = [], tracker.writes
        eng._track("run_tests", {}, ToolResult(False, RED_INVOICE + f"SUMMARY runs=628 failures={failures} errors=0",
                                               error="the suite is red"), tracker)
        plan = planner.build_plan("bug")
        next(s for s in plan.steps if s.name == "diagnose").evidence = plan_text
        return tracker, plan

    def before(red=True):
        asked = []
        result = (ToolResult(False, RED_INVOICE + "SUMMARY runs=2 failures=1 errors=0", error="the suite is red") if red
                  else ToolResult(True, "SUMMARY runs=2 failures=0 errors=0"))
        return asked, lambda suite, tests, written: asked.append((suite, tests)) or result
    tracker, plan = after_suite()
    assert tracker.test_summaries[-1]["failing"] == [invoice]
    assert eng._gate_verdict(tracker, "bug") == "gates red"
    asked, tracker.baselines.red_before = before()
    eng._judge_red(tracker, plan)
    assert asked == [("rails", [invoice])] and tracker.test_summaries[-1]["predates"] == [invoice]
    assert tracker.gates["run_tests"] == f"SUMMARY runs=628 failures=1 errors=0; 0 new (already red before this run: {invoice})"
    assert eng._gate_verdict(tracker, "bug") is True
    assert not cli.NOT_GREEN.search(tracker.gates["run_tests"]) and cli.NOT_GREEN.search("SUMMARY runs=628 failures=1 errors=0")
    eng._judge_red(tracker, plan)
    assert len(asked) == 1, "judged once per suite run"
    # The same red, green without the run's files: the run broke it.
    tracker, plan = after_suite()
    asked, tracker.baselines.red_before = before(red=False)
    eng._judge_red(tracker, plan)
    assert asked and eng._gate_verdict(tracker, "bug") == "gates red"
    # More failures now than without the run's files: one of them is new.
    tracker, plan = after_suite(failures=2)
    asked, tracker.baselines.red_before = before()
    eng._judge_red(tracker, plan)
    assert eng._gate_verdict(tracker, "bug") == "gates red"
    # A red test the run wrote, or one the plan names as its gate, is never the project's: nothing is measured.
    for kwargs in ({"wrote": (invoice,)}, {"plan_text": f"**Goal:** g\n1. app/models/x.rb:1 - turns {invoice} green"}):
        tracker, plan = after_suite(**kwargs)
        asked, tracker.baselines.red_before = before()
        eng._judge_red(tracker, plan)
        assert asked == [] and eng._gate_verdict(tracker, "bug") == "gates red", kwargs
    # Named only under Discarded ("rojo del proyecto, no se toca") it is still the project's.
    tracker, plan = after_suite(plan_text=f"**Goal:** g\n1. app/models/x.rb:1 - the fix\nDiscarded: {invoice}: ajeno")
    asked, tracker.baselines.red_before = before()
    eng._judge_red(tracker, plan)
    assert asked and eng._gate_verdict(tracker, "bug") is True


def test_red_before_runs_the_tests_with_the_runs_files_put_back_and_restores_them():
    from agentic_os_harness.engine import baseline
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    edited, created = root / "api/app/models/x.rb", root / "api/app/models/y.rb"
    edited.parent.mkdir(parents=True)
    edited.write_text("after")
    created.write_text("created by the run")
    baselines = baseline.Baselines()
    baselines.old = {"api/app/models/x.rb": "before", "api/app/models/y.rb": None}
    seen = {}
    from agentic_os_harness.tools import ruby
    real = ruby.run_tests

    def suite(paths):
        seen.update(edited=edited.read_text(), created=created.exists(), paths=paths)
        return ToolResult(True, "SUMMARY runs=1 failures=0 errors=0")
    ruby.run_tests = suite
    try:
        result = baselines.red_before("rails", ["api/test/models/a_test.rb"], {"api/app/models/x.rb", "api/app/models/y.rb"})
    finally:
        ruby.run_tests = real
    assert result.ok and seen == {"edited": "before", "created": False, "paths": ["api/test/models/a_test.rb"]}, seen
    assert edited.read_text() == "after" and created.read_text() == "created by the run", "the tree goes back"


def test_frontend_tools_without_their_binary_say_not_installed_and_never_call_npx():
    # Run 4dd8ee02: no node_modules, so npx fetched ESLint 10.15.0 for a project on ^9.17.0 ("env exited 2") and printed
    # tsc's red "This is not the tsc command you are looking for" banner, whose blank first line became the Verify line.
    from agentic_os_harness.engine import gates, tracking
    from agentic_os_harness.tools import node
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/src").mkdir(parents=True)
    (root / "frontend/src/a.ts").write_text("export const a = 1\n")
    real = node.run_command, node.subprocess.run

    def npx(*args, **kwargs):
        raise AssertionError("npx must not run")
    node.run_command = node.subprocess.run = npx
    try:
        tsc, eslint = node.run_tsc(["frontend/src/a.ts"]), node.run_eslint(["frontend/src/a.ts"])
    finally:
        node.run_command, node.subprocess.run = real
    assert tsc.error == "tsc is not installed in frontend/ (npm ci)", tsc.error
    assert eslint.error == "eslint is not installed in frontend/ (npm ci)", eslint.error
    assert tracking.gate_line("run_tsc", tsc) == tsc.error and gates.UNAVAILABLE.search(tsc.error)
    banner = ToolResult(False, "\x1b[41m          \x1b[0m\nThis is not the tsc command you are looking for",
                        error="tsc could not run")
    assert tracking.gate_line("run_tsc", banner) == "tsc could not run"
    counted = ToolResult(False, "71 type errors in the project, 3 in the given files\nsrc/a.ts(1,1): error TS1: x",
                         error="type errors in the given files")
    assert tracking.gate_line("run_tsc", counted) == "71 type errors in the project, 3 in the given files"


def test_a_plan_that_writes_the_frontend_without_its_tooling_is_not_built():
    # Run 4dd8ee02: preflight said "a run that writes under frontend/ pauses at the gates", then "preflight ok", and the
    # build spent $0.24 to reach that pause.
    root = fake_root()
    (root / "frontend").mkdir()
    plan = planner.build_plan("bug")
    plan.items = planner.items(PLAN_4DD8EE02, "bug")
    assert Engine._tooling_missing(plan) == "", "no package.json: not a frontend that declares tooling"
    (root / "frontend/package.json").write_text("{}")
    said = Engine._tooling_missing(plan)
    assert said.startswith("frontend/ has no node_modules/.bin/tsc and the plan writes "
                           "frontend/src/services/StockService.ts"), said
    assert f"npm ci in {root}/frontend" in said
    plan.items = planner.items("1. api/app/models/x.rb:1 - the fix", "bug")
    assert Engine._tooling_missing(plan) == "", "a plan that writes only api/ owes no frontend gate"
    plan.items = planner.items(PLAN_4DD8EE02, "bug")
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/tsc").write_text("")
    assert Engine._tooling_missing(plan) == ""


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


def test_the_result_line_names_a_pause_once():
    from agentic_os_harness import cli
    episode = {"result": "paused", "stop_reason": "paused (gates: gates unavailable: run_eslint: env exited 2; done 3/3)",
               "rounds": 19, "duration": 144.3, "tokens_in": 10, "tokens_cached": 4, "tokens_out": 2, "cost_usd": 0.47}
    assert cli.result_line(episode).startswith(
        "result: paused (gates: gates unavailable: run_eslint: env exited 2; done 3/3) after 19 rounds"), cli.result_line(episode)
    done = {**episode, "result": "success", "stop_reason": "completed"}
    assert cli.result_line(done).startswith("result: success (completed) after 19 rounds")


ASKS_4DD8EE02 = ["los filtros funcionen", "costo unitario muestre el precio", "campo con la ubicación del producto"]


def test_understand_reads_the_asks_and_the_plan_answers_each_or_is_refused_once():
    # Run 4dd8ee02: three things asked, a plan whose Risks line said the cost still shows '—' at 0, and no step for filters.
    fake_root()

    class Fake:
        def chat(self, messages, tools):
            return {"role": "assistant", "content": json.dumps({"verb": "fix", "must_not": [], "scope": [], "all": False,
                                                                "assumes": [], "asks": ASKS_4DD8EE02})}, {}
    real = planner.prompts.get
    planner.prompts.get = lambda name, **variables: ""
    try:
        found = planner.understand(Fake(), "Stock ...")
    finally:
        planner.prompts.get = real
    assert found["asks"] == ASKS_4DD8EE02
    assert planner.understood_line(found).endswith(
        "; asks: (1) los filtros funcionen; (2) costo unitario muestre el precio; (3) campo con la ubicación del producto")
    old = {"verb": "fix", "must_not": [], "scope": [], "all": False, "assumes": []}
    assert "asks" not in planner.understood_line(old), "an episode recorded before asks existed prints as before"
    plan = planner.build_plan("bug")
    plan.understood = found
    diagnose = next(s for s in plan.steps if s.name == "diagnose")
    tracker = BudgetTracker()
    partial = "1. a.rb:1 - número (ask 2)\n2. b.tsx:1 - columna (ask 3)\nDiscarded: none"
    refusal = Engine._asks_covered(diagnose, partial, tracker, "bug", plan)
    assert refusal.startswith("the plan answers no ask 1 (los filtros funcionen)"), refusal
    assert tracker.kept_evidence["diagnose"] == partial
    assert Engine._asks_covered(diagnose, partial, tracker, "bug", plan) is True, "refused once"
    whole = partial + "\n- filtros: el parámetro q ya filtra en el controlador (ask 1)"
    assert Engine._asks_covered(diagnose, whole, BudgetTracker(), "bug", plan) is True
    plan.understood = {**old, "asks": ["una sola cosa"]}
    assert Engine._asks_covered(diagnose, "1. a.rb:1 - x", BudgetTracker(), "bug", plan) is True, "one ask: nothing to map"
    plan.understood = old
    assert Engine._asks_covered(diagnose, "1. a.rb:1 - x", BudgetTracker(), "bug", plan) is True


def test_the_reviewer_reads_the_instruction_and_its_asks():
    # Until run 4dd8ee02 the reviewer got the family and the diff: nothing told it what the change was for.
    from agentic_os_harness.reflect import review
    fake_root()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    eng.llm = None
    seen = []
    real = review.collect, review.findings
    review.collect = lambda paths, read=(), **kw: "## diff a.rb\n+x"
    review.findings = lambda llm, family, bundle, why=None: seen.append(bundle) or []
    plan = planner.build_plan("bug")
    plan.understood = {"verb": "fix", "must_not": [], "scope": [], "all": False, "assumes": [], "asks": ASKS_4DD8EE02}
    next(s for s in plan.steps if s.name == "diagnose").evidence = PLAN_4DD8EE02
    tracker = green_tracker(627)
    tracker.review, tracker.review_at = None, -1  # not reviewed yet: the first pass reads the whole diff
    tracker.instruction = "Stock: debe mostrar el precio"
    try:
        eng._review(tracker, "bug", asked=eng._asked(tracker, plan))
        eng._review(tracker, "bug", asked=eng._asked(tracker, plan))
    finally:
        review.collect, review.findings = real
    assert seen[0] == ("## instruction\nStock: debe mostrar el precio\n(1) los filtros funcionen\n"
                       "(2) costo unitario muestre el precio\n(3) campo con la ubicación del producto\n"
                       "Discarded: api/app/models/bin_stock.rb: es la ubicación por contenedor.\n\n## diff a.rb\n+x"), seen[0]
    # Run 9efb9538: the second pass held one new test, the reviewer read the asks against it, reported "asks (2) and
    # (3) are not delivered" and the run paused on a finding about files it was never shown.
    assert seen[1] == "## diff a.rb\n+x", "a second pass reads only what was written since: the asks are not judged on it"
    src = erp_prompt_source()
    assert '"## instruction"' in src and '"asks": [' in src and "(ask N)" in planner.PLAN_REPORT


def test_run_runner_runs_ruby_in_the_test_environment_rolled_back_and_only_before_the_build():
    # Run 4dd8ee02 planned on "lo más probable es que unit_cost salga como un objeto Money": nothing could run the line.
    from agentic_os_harness.tools.format import ToolResult
    fake_root()
    seen = {}
    real = ruby.run_command, ruby.ruby_bin, ruby.ruby_env

    def ran(cmd, cwd, timeout, env=None):
        seen.update(cmd=cmd, timeout=timeout, env=env)
        return ToolResult(True, '{"cents" => 1, "currency_iso" => "MXN"}')
    ruby.run_command, ruby.ruby_bin, ruby.ruby_env = ran, lambda: "ruby", lambda: {"PATH": "/bin"}
    try:
        result = registry.dispatch("run_runner", {"code": "puts Money.new(1).as_json"}, "diagnose")
        in_fix = registry.dispatch("run_runner", {"code": "puts 1"}, "fix")
        empty = registry.dispatch("run_runner", {"code": "  "}, "diagnose")
    finally:
        ruby.run_command, ruby.ruby_bin, ruby.ruby_env = real
    assert result.ok and "currency_iso" in result.content
    assert seen["cmd"][:5] == ["ruby", "bin/rails", "runner", "-e", "test"] and "ActiveRecord::Rollback" in seen["cmd"][5]
    assert seen["env"] == {"PATH": "/bin", "AGENT_RUNNER_CODE": "puts Money.new(1).as_json"} and seen["timeout"] == 60
    assert in_fix.error == "unknown tool run_runner in step fix" and empty.error == "name the Ruby to run"
    offered = {step: [t["function"]["name"] for t in registry.tools_for_step(step)] for step in ("diagnose", "locate", "fix")}
    assert "run_runner" in offered["diagnose"] and "run_runner" in offered["locate"] and "run_runner" not in offered["fix"]


def test_the_test_map_asks_for_the_value_that_makes_the_changed_line_run():
    # Run 4dd8ee02's serializer test built BranchStock.new and asserted location_name is nil: the lookup never ran.
    root = fake_root()
    (root / "api/test/models").mkdir(parents=True)
    (root / "api/test/models/x_test.rb").write_text("class XTest\nend\n" * 40)
    assert "not only nil" in planner.test_map(), planner.test_map()


# Step 5 of the plan run ad907ae9 built (var/logs/run-20261116-133844.log): the judge found its filter hides barcode matches.
UNCONFIRMED_STEP = ("5. frontend/src/views/inventory/StockTable.tsx:24 - sustituir `const filtered = data` por un filtro local "
                    "sobre searchValue. Gate: el mismo StockTable.test.tsx del punto 4. Causa sin confirmar (no se leyó "
                    "ListFilterBar.tsx). (ask 1)")


def test_a_step_whose_cause_the_plan_calls_unconfirmed_is_refused_once_then_deferred_not_built():
    # Run ad907ae9: the plan said "Causa sin confirmar", the harness counted the step as any other, the build wrote it,
    # and the reviewer had no way to know the cause was a guess.
    fake_root()
    plan_text = ("**Goal:** g\n**Prior art:** none\n4. frontend/src/views/inventory/StockTable.tsx:46-56 - columna Ubicación\n"
                 + UNCONFIRMED_STEP + "\n**Risks:** none\nDiscarded: none")
    items = planner.items(plan_text, "bug")
    assert [(i.n, i.status) for i in items] == [(4, "pending"), (5, "deferred")]
    assert items[1].reason == planner.UNCONFIRMED_REASON
    assert planner.items("1. api/app/models/x.rb:3 - the guard; the cause is unconfirmed", "bug")[0].status == "deferred"
    assert planner.items("1. api/app/models/x.rb:3 - the guard, confirmed with run_runner", "bug")[0].status == "pending"
    plan = planner.build_plan("bug")
    plan.items = items
    tracker = BudgetTracker()
    tracker.note_write("frontend/src/views/inventory/StockTable.tsx")
    planner.refresh_items(plan, tracker)
    assert [i.status for i in plan.items] == ["done", "deferred"], "item 4 wrote the same file: item 5 was still not built"
    assert planner.items_line(plan) == "done 1/2 · deferred: 5"
    fix = next(s for s in plan.steps if s.name == "fix")
    assert f"Do not build item 5: {planner.UNCONFIRMED_REASON}" in Engine._plan_status(plan, fix, tracker)
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    diagnose = next(s for s in plan.steps if s.name == "diagnose")
    reading = BudgetTracker()
    reading.note_read("frontend/src/views/inventory/StockTable.tsx")
    refusal = eng._accept_finish(diagnose, {"evidence": plan_text}, reading, "bug", planner.build_plan("bug"))
    assert refusal is not True and refusal.startswith("step 5 calls its cause unconfirmed"), refusal
    assert "run_runner" in refusal and "Discarded" in refusal and reading.kept_evidence["diagnose"] == plan_text
    again = eng._accept_finish(diagnose, {"evidence": plan_text}, reading, "bug", planner.build_plan("bug"))
    assert again is True, "refused once"
    assert "unconfirmed" in planner.PLAN_REPORT and "is a step, not a risk" in planner.PLAN_REPORT


def test_the_reviewer_reads_the_methods_the_change_calls_in_a_neighbour_too_long_to_send():
    # Run ad907ae9: the serializer called warehouse_location.full_path; warehouse_location.rb (6,102 characters, over
    # WHOLE_FILE_LIMIT) was dropped from the bundle, so no reader saw that full_path walks parent once per row.
    import subprocess
    from agentic_os_harness.reflect import review
    root = fake_root()
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/serializers").mkdir(parents=True)
    filler = "".join(f"  def other_{n}\n    {n}\n  end\n\n" for n in range(260))
    model = ("class WarehouseLocation < ApplicationRecord\n" + filler
             + "  def ancestors\n    node, list = parent, []\n    while node\n      list.unshift(node)\n"
               "      node = node.parent\n"
               "    end\n    list\n  end\n\n  def full_path\n    (ancestors.map(&:name) + [ name ]).join(\" › \")\n  end\nend\n")
    assert len(model) > review.WHOLE_FILE_LIMIT
    (root / "api/app/models/warehouse_location.rb").write_text(model)
    serializer = "api/app/serializers/branch_stock_serializer.rb"
    (root / serializer).write_text("class BranchStockSerializer\n  attribute :location_name do |bs|\n"
                                   "    WarehouseLocation.none; bs.default_location&.warehouse_location&.full_path\n  end\nend\n")
    bundle = review.collect([serializer], {"api/app/models/warehouse_location.rb"})
    assert "## context api/app/models/warehouse_location.rb (the methods the change calls)" in bundle, bundle[:400]
    assert "def full_path" in bundle and "def ancestors" in bundle, "full_path, and what full_path itself calls"
    assert "node = node.parent" in bundle and "def other_7" not in bundle
    src = erp_prompt_source()
    for phrase in ("does not preload", "reads every tenant's rows"):
        assert phrase in src, phrase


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
