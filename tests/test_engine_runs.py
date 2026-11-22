"""Whole runs of the engine: its steps, the resume modes, the gates step, the approval, the episode."""
import json
import os
import tempfile
from pathlib import Path

from helpers import (erp_prompt_source, fake_root, shaped, fake_suites, green_tracker, local_result, _engine_for, _init_repo)
from agentic_os_harness.tools.format import run_command
from agentic_os_harness.tools import registry, ruby
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine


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
