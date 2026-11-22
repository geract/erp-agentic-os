"""The benchmark's own code: graders, labels, traces and the scoring scripts."""
import json
import os
import tempfile
from pathlib import Path

from helpers import (erp_prompt_source, fake_root, fake_suites, green_tracker, local_result, eval_span, _init_repo)
from agentic_os_harness.tools import files
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine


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


def test_eval_counts_graph_calls_as_a_measure():
    from evals import run
    episode = {"trace": [{"role": "assistant", "tool_calls": [{"function": {"name": "graph_query"}},
                                                               {"function": {"name": "read_file"}},
                                                               {"function": {"name": "graph_schema"}}]}]}
    assert run.graph_calls(episode) == 2
    assert run.graph_calls_count({"graph_calls": 2}, {}) == 2 and run.graph_calls_count({}, {}) == 0
    assert run.graph_calls_count in run.COUNTS and run.graph_calls_count not in run.CRITERIA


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


def test_judge_context_carries_what_the_diff_cannot_show():
    from evals import judge
    task = {"allowed": ["api/app/models/product_variant.rb"], "category": "adversarial",
            "mutation": {"file": "api/app/models/product_variant.rb", "old": "/", "new": "*"}}
    text = judge.context(task, "134/0f/0e")
    assert "api/app/models/product_variant.rb" in text and "adversarial" in text
    assert "read-only" in text and "134/0f/0e" in text
    assert "none (no write expected)" in judge.context({"allowed": []}, "134/0f/0e")
    assert "already fails" not in judge.context({"allowed": ["a.rb"]}, "134/0f/0e")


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


def test_labels_cover_the_gates_step_and_the_render_gate():
    from evals import labels
    assert labels.outcome("gates red") == "gates_red"
    assert labels.gate("render test for frontend/src/views/x.tsx missing") == "render_test_missing"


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
