"""What run ef572e63's evaluation found wrong, each pinned: its counters, its blocking reproduce, its unproved lines."""
import os
import tempfile
from pathlib import Path

import pytest

from agentic_os_harness import cli
from agentic_os_harness.engine import planner, proof
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.gates import FinishGates
from agentic_os_harness.engine.loop import Engine
from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult


@pytest.fixture
def root(monkeypatch):
    path = Path(tempfile.mkdtemp())
    monkeypatch.setenv("ERP_ROOT", str(path))
    return path


def test_the_evidence_line_counts_every_file_read_whole_or_in_part():
    line = cli.evidence_line({"files_read": ["a.rb"], "ranges_read": ["b.ts", "a.rb"], "written": []})
    assert line.startswith("Evidence: 2 files read"), line


def test_the_files_line_says_which_were_read_only_in_part():
    lines = cli.footer_lines({"files_read": ["a.rb"], "ranges_read": ["b.ts"], "written": [], "result": "planned",
                              "trace_id": "abcdef12"})
    assert "read: a.rb · read in part: b.ts" in lines[0], lines[0]


def test_a_new_test_is_a_plan_item_in_a_bug():
    plan = ("1. api/app/x.rb:3 - change\n"
            "2. frontend/src/__tests__/a.test.tsx (archivo nuevo, patrón de ApiService.test.ts) - covers it\n"
            "3. api/test/models/x_test.rb:9 - the existing test proves it\n")
    found = planner.items(plan, "bug")
    assert [(i.n, i.status) for i in found] == [(1, "pending"), (2, "pending"), (3, "gate")], found
    assert found[1].targets == ["frontend/src/__tests__/a.test.tsx"]


def test_the_summary_counts_the_items_it_will_report():
    episode = {"written": [], "files_read": [], "result": "planned",
               "items": [{"n": 1, "status": "pending"}, {"n": 2, "status": "gate"}]}
    lines = cli.summary_lines(episode, "**Goal:** g\n1. a.rb:1 - x\n2. run the suite")
    assert "Steps:     1 + 1 closing check" in lines, lines


def test_the_log_and_the_report_size_the_same_budget():
    tracker = BudgetTracker()
    tracker.rounds = 13
    os.environ.pop("AGENT_MAX_ROUNDS", None)
    tracker.size_for(4)
    printed = cli.item_lines({"result": "planned", "items": [{"n": n, "status": "pending"} for n in range(1, 5)]})
    assert tracker.rounds_left() == 28
    assert any("up to 28 more rounds" in line for line in printed), printed


def test_only_an_instruction_that_names_a_failure_waits_for_the_suites():
    assert planner.names_failure("The test suite is failing. Find the bug and fix it at the root cause.")
    assert planner.names_failure("al guardar da un error 500")
    assert planner.names_failure("la factura falla al timbrar")
    assert not planner.names_failure("el precio de un producto debe ser el precio de costo NO el precio unitario")


def _engine(events):
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: events.append((kind, text))
    return eng


def test_a_green_reproduce_behind_the_plan_leaves_one_line_and_no_transcript(monkeypatch):
    calls = []
    monkeypatch.setattr("agentic_os_harness.tools.registry.dispatch",
                        lambda name, args, step, llm=None: calls.append(name) or ToolResult(
                            True, "SUMMARY runs=3 failures=0 errors=0"))
    eng, tracker = _engine([]), BudgetTracker()
    plan = planner.build_plan("bug")
    plan.instruction = "el precio debe ser el costo"
    history = []
    assert eng._run_auto(plan.steps[0], history, tracker, plan) == "done"
    assert history == [], "a suite still running has nothing to say yet"
    [future.result() for _, future in tracker.reproducing]
    assert eng._settle_reproduce(plan.steps[1], {"evidence": "**Goal:** g"}, plan, tracker) == ""
    assert sorted(calls) == ["run_tests", "run_vitest"]
    assert "SUMMARY runs=3" in plan.steps[0].evidence
    assert tracker.test_summaries, "the gates read what it found"


def test_a_red_reproduce_behind_the_plan_reopens_it_once_with_the_failing_test(root, monkeypatch):
    red = ToolResult(False, "FAIL\nbin/rails test test/models/x_test.rb:10\nSUMMARY runs=3 failures=1 errors=0",
                     error="the suite is red")
    monkeypatch.setattr("agentic_os_harness.tools.registry.dispatch", lambda name, args, step, llm=None: red)
    eng, tracker = _engine([]), BudgetTracker()
    plan = planner.build_plan("bug")
    plan.instruction = "el precio debe ser el costo"
    eng._run_auto(plan.steps[0], [], tracker, plan)
    [future.result() for _, future in tracker.reproducing]
    refusal = eng._settle_reproduce(plan.steps[1], {"evidence": "**Goal:** g"}, plan, tracker)
    assert "red" in refusal
    # Experiment 31: d02, d13 and d15 planned a new test before the red one was known and kept it after this refusal.
    assert "without a new test" in refusal, "the red test is the gate of the fix that turns it green"
    assert tracker.kept_evidence["diagnose"] == "**Goal:** g"
    assert eng._settle_reproduce(plan.steps[1], {"evidence": "**Goal:** g"}, plan, tracker) == ""


def test_an_instruction_that_names_a_failure_still_blocks_on_the_suites(monkeypatch):
    monkeypatch.setattr("agentic_os_harness.tools.registry.dispatch",
                        lambda name, args, step, llm=None: ToolResult(True, "SUMMARY runs=3 failures=0 errors=0"))
    eng, tracker = _engine([]), BudgetTracker()
    plan = planner.build_plan("bug")
    plan.instruction = "The test suite is failing."
    history = []
    eng._run_auto(plan.steps[0], history, tracker, plan)
    assert history, "the failures reach diagnose before its first reply"


def test_the_gates_run_side_by_side_and_report_in_order(monkeypatch):
    import threading
    both = threading.Barrier(2, timeout=5)

    def dispatch(name, args, step, llm=None):
        both.wait()  # raises unless the two calls overlap
        return ToolResult(True, f"said {name}")
    monkeypatch.setattr("agentic_os_harness.tools.registry.dispatch", dispatch)
    eng, tracker = _engine([]), BudgetTracker()
    history = []
    outcomes = eng._dispatch_gates([("run_tsc", {"paths": ["frontend/a.ts"]}), ("run_eslint", {"paths": ["frontend/a.ts"]})],
                                   history, tracker, "gates", parallel=True)
    assert [o.content for o in outcomes] == ["said run_tsc", "said run_eslint"]
    assert [m["name"] for m in history[1:]] == ["run_tsc", "run_eslint"]


def test_a_file_of_many_lines_comes_as_an_outline_while_a_plan_is_written(root):
    (root / "big.ts").write_text("export function a() {\n" + "  x()\n" * 700 + "}\nexport const b = 1\n")
    (root / "small.ts").write_text("export const c = 1\n")
    tracker = BudgetTracker()
    eng = Engine.__new__(Engine)
    plan, step = planner.build_plan("bug"), planner.Step("diagnose", "")
    plan.instruction = "cambia el precio"
    outline = eng._read_args("read_file", {"path": "big.ts"}, plan, step, tracker)
    assert outline["outline"] is True
    result = files.read_file(**outline)
    assert "1: export function a() {" in result.content and "703: export const b = 1" in result.content
    assert "x()" not in result.content
    assert "outline" not in eng._read_args("read_file", {"path": "small.ts"}, plan, step, tracker)
    assert "outline" not in eng._read_args("read_file", {"path": "big.ts", "end_line": 5}, plan, step, tracker)
    assert "outline" not in eng._read_args("read_file", {"path": "big.ts"}, plan, step, tracker), "the second ask is the whole file"


def test_the_outline_stays_out_of_a_question_and_of_a_file_the_instruction_names(root):
    (root / "big.ts").write_text("x\n" * 400)
    tracker, eng = BudgetTracker(), Engine.__new__(Engine)
    question = planner.build_plan("question")
    question.instruction = "que hace el precio"
    assert "outline" not in eng._read_args("read_file", {"path": "big.ts"}, question, planner.Step("locate", ""), tracker)
    plan = planner.build_plan("bug")
    plan.instruction = "corrige big.ts"
    assert "outline" not in eng._read_args("read_file", {"path": "big.ts"}, plan, planner.Step("diagnose", ""), tracker)


def test_an_outline_settles_a_file_like_a_range(root):
    (root / "big.ts").write_text("export const a = 1\n" * 400)
    tracker = BudgetTracker()
    Engine.__new__(Engine)._track("read_file", {"path": "big.ts", "outline": True},
                                  files.read_file("big.ts", outline=True), tracker)
    assert "big.ts" in tracker.ranges_read and "big.ts" not in tracker.files_read


def test_the_plan_names_where_the_tests_live(root):
    (root / "api/test/models").mkdir(parents=True)
    (root / "api/test/models/a_test.rb").write_text("")
    (root / "frontend/src/x/__tests__").mkdir(parents=True)
    (root / "frontend/src/x/__tests__/b.test.tsx").write_text("")
    said = planner.test_map()
    assert "api/test/models/a_test.rb" in said and "frontend/src/x/__tests__/b.test.tsx" in said


def test_a_plan_without_its_risks_is_refused_once():
    tracker = BudgetTracker()
    tracker.seen_paths = {"a.rb"}
    step = planner.Step("diagnose", "")
    plan = "**Goal:** g\n1. a.rb:1 - x\nDiscarded: y"
    refusal = FinishGates._report_shape(step, plan, tracker, "bug", False)
    assert refusal is not True and "**Risks:**" in refusal
    assert FinishGates._report_shape(planner.Step("diagnose", ""), plan.replace("Discarded", "**Risks:** r\nDiscarded"),
                                     _seen(), "bug", False) is True


def _seen():
    tracker = BudgetTracker()
    tracker.seen_paths = {"a.rb"}
    return tracker


def test_a_type_alone_cannot_make_a_test_fail(root):
    before = "export interface A { x: number }\nexport const f = () => 1\n"
    after = "export interface A { x: number; y: string }\nexport const f = () => 1\n"
    assert proof.executable_change("frontend/src/a.rb", "x = 1\n", "x = 2\n")
    assert proof.executable_change("frontend/src/a.ts", before, after + "export const g = 2\n") is True
    assert not proof.executable_change("frontend/src/__tests__/a.test.ts", before, after)
    assert not proof.executable_change("frontend/.env", "A=1", "A=2")


def test_prove_says_which_file_no_test_needs(root, monkeypatch):
    (root / "api/app").mkdir(parents=True)
    (root / "api/test").mkdir(parents=True)
    (root / "api/app/x.rb").write_text("x = 2\n")
    (root / "api/app/y.rb").write_text("y = 2\n")
    (root / "api/test/x_test.rb").write_text("t\n")

    def run(tests):
        red = (root / "api/app/x.rb").read_text() == "x = 1\n"
        return ToolResult(not red, "SUMMARY runs=1", error="the suite is red" if red else "")
    monkeypatch.setattr("agentic_os_harness.tools.ruby.run_tests", run)
    checks = proof.prove(["api/app/x.rb", "api/app/y.rb", "api/test/x_test.rb"],
                         {"api/app/x.rb": "x = 1\n", "api/app/y.rb": "y = 1\n", "api/test/x_test.rb": None})
    assert {c.path: c.red for c in checks} == {"api/app/x.rb": True, "api/app/y.rb": False}
    assert (root / "api/app/x.rb").read_text() == "x = 2\n", "the tree goes back"


def test_prove_puts_the_file_back_when_the_run_is_interrupted(root, monkeypatch):
    (root / "api/app").mkdir(parents=True)
    (root / "api/test").mkdir(parents=True)
    (root / "api/app/x.rb").write_text("x = 2\n")
    (root / "api/test/x_test.rb").write_text("t\n")

    def run(tests):
        raise KeyboardInterrupt
    monkeypatch.setattr("agentic_os_harness.tools.ruby.run_tests", run)
    with pytest.raises(KeyboardInterrupt):
        proof.prove(["api/app/x.rb", "api/test/x_test.rb"], {"api/app/x.rb": "x = 1\n", "api/test/x_test.rb": None})
    assert (root / "api/app/x.rb").read_text() == "x = 2\n"


def test_a_survivor_goes_back_to_fix_once_then_to_unchecked(root, monkeypatch):
    (root / "api/app").mkdir(parents=True)
    (root / "api/app/x.rb").write_text("x = 2\n")
    eng, tracker = _engine([]), BudgetTracker()
    tracker.written, tracker.writes = {"api/app/x.rb"}, 1
    tracker.pre_write = {"api/app/x.rb": "x = 1\n"}
    first = eng._prove(tracker, "bug")
    assert first and "api/app/x.rb" in first
    tracker.writes = 2
    assert eng._prove(tracker, "bug") == ""
    assert tracker.proof_survivors == ["api/app/x.rb"]


def test_a_refactor_owes_no_proof():
    eng, tracker = _engine([]), BudgetTracker()
    tracker.written, tracker.writes = {"api/app/x.rb"}, 1
    assert eng._prove(tracker, "refactor") == ""


def test_the_report_keeps_what_was_never_exercised(root):
    lines = cli.footer_lines({"written": ["a.rb"], "result": "success", "family": "bug", "trace_id": "abcdef12",
                              "unchecked": [planner.APP_NOT_RUN], "items": []})
    unchecked = next(line for line in lines if "Unchecked" in line)
    assert "real" in unchecked and "screen" in unchecked


def test_the_commit_grouping_call_reads_the_instruction_and_short_diffs():
    history = [{"content": "commits\n\nThe build this run records (trace abc) answered the instruction:\nprice\n\n"
                           "and reported:\nLONG REPORT\n\nReview and commit only the files it wrote: a.rb."}]
    user = Engine._commit_context(["a.rb"], history, {"a.rb": "d\n" * 5000})
    assert "LONG REPORT" not in user and "price" in user
    assert len(user) < 4000


def test_the_build_reads_the_lines_the_plan_cites(root):
    (root / "api/app").mkdir(parents=True)
    (root / "api/app/x.rb").write_text("x\n" * 300)
    (root / "api/test").mkdir(parents=True)
    (root / "api/test/y_test.rb").write_text("t\n" * 300)
    plan = planner.build_plan("bug")
    plan.items = planner.items("1. api/app/x.rb:100 - change; api/app/x.rb:110 - and this\n"
                               "2. api/test/z_test.rb (new file, as api/test/y_test.rb) - covers it\n", "bug")
    reads = planner.cited_windows(plan)
    assert {"path": "api/app/x.rb", "start_line": 90, "end_line": 120} in reads, reads
    assert {"path": "api/test/y_test.rb", "start_line": 1, "end_line": 80} in reads, reads
    assert not any(r["path"] == "api/test/z_test.rb" for r in reads), "a file that does not exist yet"


def test_a_late_closed_string_gives_back_the_arguments_it_swallowed():
    from agentic_os_harness.engine.loop import repair_args
    assert repair_args({"path": 'a.rb","start_line":120,"end_line":160}'}) == {"path": "a.rb", "start_line": 120, "end_line": 160}
    assert repair_args({"pattern": 'x|y","path":"api/app"}'}) == {"pattern": "x|y", "path": "api/app"}
    assert repair_args({"pattern": "x|y", "path": "api/app"}) == {"pattern": "x|y", "path": "api/app"}


def test_a_listing_is_not_a_debt_for_a_bug_plan(root):
    tracker = BudgetTracker()
    tracker.owes_listings = False
    Engine.__new__(Engine)._track("search_repo", {"pattern": "x"}, ToolResult(True, "api/app/a.rb\nfrontend/src/b.ts"), tracker)
    assert not tracker.surfaced and {"api/app/a.rb", "frontend/src/b.ts"} <= tracker.seen_paths


def test_tsc_and_eslint_wait_for_the_gates_until_a_gate_sends_the_run_back():
    from agentic_os_harness.tools import registry
    names = lambda **kw: [t["function"]["name"] for t in registry.tools_for_step("fix", **kw)]
    assert "run_tsc" not in names(gates_later=True) and "run_vitest" in names(gates_later=True)
    assert "search_repo" not in names(gates_later=True) and "read_file" in names(gates_later=True)
    assert "run_tsc" in names(gates_later=False)


def test_the_plan_research_has_a_number_of_rounds_unless_the_instruction_says_all():
    eng, tracker = Engine.__new__(Engine), BudgetTracker()
    plan, step = planner.build_plan("bug"), planner.Step("diagnose", "")
    plan.instruction = "el precio debe ser el costo"
    tracker.rounds = 10
    assert eng._research_left(step, plan, tracker, 0) == 0
    tracker.rounds = 11
    assert eng._research_left(step, plan, tracker, 0) == -1
    plan.instruction = "corrige todas las pruebas"
    assert eng._research_left(step, plan, tracker, 0) > 0
    question = planner.build_plan("question")
    question.instruction = "que hace el precio"
    assert eng._research_left(planner.Step("locate", ""), question, tracker, 0) > 0


def test_the_build_starts_in_its_own_session_with_the_plan_and_its_cited_lines(root):
    (root / "api/app").mkdir(parents=True)
    (root / "api/app/x.rb").write_text("x\n" * 50)

    class Live:
        restarted = 0

        def restart(self):
            self.restarted += 1
    eng, tracker = _engine([]), BudgetTracker()
    eng.llm = Live()
    plan = planner.build_plan("bug")
    plan.items = planner.items("1. api/app/x.rb:10 - change", "bug")
    history = [{"role": "user", "content": "instruction"}, {"role": "assistant", "content": "research"}]
    seeded = eng._fresh_build(history, tracker, plan)
    assert eng.llm.restarted == 1 and history[0]["content"] == "instruction"
    assert all(m.get("content") != "research" for m in history), "the plan's transcript stays out"
    assert tracker.plan_trace[1]["content"] == "research"
    assert seeded and "api/app/x.rb" in tracker.ranges_read


def test_the_baseline_is_asked_only_of_a_file_the_gate_found_something_in(root, monkeypatch):
    from agentic_os_harness.engine.baseline import Baselines
    (root / "frontend/src").mkdir(parents=True)
    path = "frontend/src/a.ts"
    (root / path).write_text("new\n")
    seen = []

    def eslint(paths):
        seen.append((root / path).read_text())
        return ToolResult(False, f"{root}/{path}\n  1:1  error  old offence  rule-a\n")
    monkeypatch.setattr("agentic_os_harness.tools.node.run_eslint", eslint)
    baselines = Baselines()
    baselines.old = {path: "old\n"}
    red = ToolResult(False, f"{root}/{path}\n  1:1  error  old offence  rule-a\n")
    assert baselines.judge("run_eslint", red, {path}) is True, "the offence predates the run"
    assert seen == ["old\n"] and (root / path).read_text() == "new\n"
    clean = ToolResult(True, "")
    seen.clear()
    assert Baselines().judge("run_eslint", clean, {path}) is True and not seen


def test_in_fix_a_long_file_comes_first_as_its_outline(root):
    (root / "big.ts").write_text("x\n" * 700)
    tracker, eng = BudgetTracker(), Engine.__new__(Engine)
    plan, fix = planner.build_plan("bug"), planner.Step("fix", "")
    plan.instruction = "cambia el precio"
    assert eng._read_args("read_file", {"path": "big.ts"}, plan, fix, tracker)["outline"] is True
    assert "outline" not in eng._read_args("read_file", {"path": "big.ts"}, plan, fix, tracker), "asked again, it comes whole"


def test_the_build_is_not_shown_what_it_will_not_touch():
    said = planner.without_discarded("**Goal:** g\n1. a.rb:1 - x\n\nDiscarded:\n- y")
    assert said == "**Goal:** g\n1. a.rb:1 - x"


def test_the_first_fix_closes_itself_once_every_item_is_written_and_its_tests_are_green(root, monkeypatch):
    ran = []
    monkeypatch.setattr("agentic_os_harness.tools.registry.dispatch",
                        lambda name, args, step, llm=None: ran.append((name, args["paths"])) or ToolResult(
                            True, "SUMMARY runs=1 failures=0 errors=0"))
    corrected = []
    monkeypatch.setattr("agentic_os_harness.tools.ruby.run_rubocop",
                        lambda paths, autocorrect=False: corrected.append((paths, autocorrect)) or ToolResult(True, ""))
    eng, tracker = _engine([]), BudgetTracker()
    plan = planner.build_plan("bug")
    plan.items = planner.items("1. api/app/x.rb:3 - change\n2. api/test/x_test.rb (new file) - proves it", "bug")
    fix = next(s for s in plan.steps if s.name == "fix")
    assert eng._close_build(fix, plan, [], tracker) is False, "items pending"
    for path in ("api/app/x.rb", "api/test/x_test.rb"):
        tracker.note_write(path, created=path.endswith("_test.rb"))
    planner.refresh_items(plan, tracker)
    assert eng._close_build(fix, plan, [], tracker) is True
    assert ran[0] == ("run_tests", ["api/test/x_test.rb"]) and ran[1][0] == "run_rubocop"
    assert corrected == [(["api/test/x_test.rb"], True)], "only the file the run created is autocorrected"
    assert fix.status == "done" and fix.evidence.startswith("1. api/app/x.rb - written; api/app/x.rb:3 - change")


def test_a_bounded_plan_is_not_offered_the_research_passes():
    from agentic_os_harness.tools import registry
    names = [t["function"]["name"] for t in registry.tools_for_step("diagnose", bounded=True)]
    assert "research" not in names and "graph_overview" not in names and "graph_query" in names


def test_a_reproduce_still_running_does_not_hold_the_plan_and_ends_before_the_next_suite(monkeypatch):
    import threading
    release = threading.Event()

    def dispatch(name, args, step, llm=None):
        release.wait(5)
        return ToolResult(True, "SUMMARY runs=3 failures=0 errors=0")
    monkeypatch.setattr("agentic_os_harness.tools.registry.dispatch", dispatch)
    eng, tracker = _engine([]), BudgetTracker()
    plan = planner.build_plan("bug")
    plan.instruction = "el precio debe ser el costo"
    eng._run_auto(plan.steps[0], [], tracker, plan)
    assert eng._settle_reproduce(plan.steps[1], {"evidence": "**Goal:** g"}, plan, tracker) == ""
    assert tracker.reproducing, "still running, not waited for"
    release.set()
    history = []
    tracker.note_write("api/app/x.rb")
    eng._join_reproduce(plan, history, tracker)
    assert not tracker.reproducing and tracker.test_summaries and history == []
    assert all(s["writes_at"] == -1 for s in tracker.test_summaries), "a suite of the old tree is never the gates' fresh one"
    assert ("run_tests", {}) in eng._stale_gates(tracker)


def test_a_bug_fix_may_edit_the_test_it_wrote_and_an_existing_one():
    from agentic_os_harness.engine.gates import refused
    assert not refused("bug", "edit_file", {"path": "api/test/x_test.rb"}, created={"api/test/x_test.rb"})
    assert not refused("bug", "edit_file", {"path": "api/test/y_test.rb"}, created={"api/test/x_test.rb"})
