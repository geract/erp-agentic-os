"""The 2026-12-02 bench against jerabot (30 ERP cases, ~/projects/erp-bench-tuning): what it found the harness doing
differently, each pinned. Seven plans closed in round 5 with the cause unproven and no diff (cases 1, 9, 12, 13, 15, 22,
29); bug runs could not write the migration or the KNOWN_BROKEN entry a fix had to change (2, 8, 26, 27)."""
from helpers import fake_root, green_tracker, shaped

from agentic_os_harness.engine import planner, replan
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.gates import refused, unavailable_gates
from agentic_os_harness.engine.loop import Engine
from agentic_os_harness.engine.rounds import PLAN_ROUNDS
from agentic_os_harness.graph import local
from agentic_os_harness.tools import files


def engine() -> Engine:
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    return eng


def test_the_plan_researches_ten_rounds():
    assert PLAN_ROUNDS == 10


def test_a_file_under_600_lines_comes_whole_while_a_plan_is_written():
    # Case 29: ExchangeRateForm.tsx (210 lines) came as an outline, the plan called the form's cause unproven.
    root = fake_root()
    (root / "form.tsx").write_text("x\n" * 300)
    assert not files.long_enough_for_outline("form.tsx")
    (root / "view.tsx").write_text("x\n" * 700)
    assert files.long_enough_for_outline("view.tsx")


def test_an_unproven_plan_is_refused_once_while_files_it_rests_on_were_only_outlined_or_left_unread():
    root = fake_root()
    for path in ("frontend/src/views/Form.tsx", "api/app/controllers/bin_stocks_controller.rb", "api/app/models/x.rb"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("x\n")
    eng, tracker, plan = engine(), BudgetTracker(), planner.build_plan("bug")
    diagnose = next(s for s in plan.steps if s.name == "diagnose")
    tracker.note_read("api/app/models/x.rb")
    tracker.outlined.add("frontend/src/views/Form.tsx")
    tracker.note_range("frontend/src/views/Form.tsx")
    tracker.surfaced = {"api/app/controllers/bin_stocks_controller.rb"}
    tracker.dismissed = {"api/app/controllers/bin_stocks_controller.rb"}  # dismissed unread, as case 9's notes did
    tracker.surfaced.add("api/app/models/unnamed.rb")  # listed, unread, and the plan never names it: not owed here
    (root / "api/app/models/unnamed.rb").write_text("x\n")
    args = {"evidence": shaped("api/app/models/x.rb:1") + "\nCause unproven: frontend/src/views/Form.tsx came as an outline.",
            "notes": "api/app/controllers/bin_stocks_controller.rb: not read"}
    first = eng._accept_finish(diagnose, args, tracker, "bug", plan)
    assert first is not True and first.startswith("the plan leaves its cause unproven"), first
    assert "frontend/src/views/Form.tsx" in first and "bin_stocks_controller.rb" in first and "unnamed.rb" not in first
    assert {r["path"] for r in tracker.owed_reads} == {"frontend/src/views/Form.tsx",
                                                     "api/app/controllers/bin_stocks_controller.rb"}
    second = eng._accept_finish(diagnose, args, tracker, "bug", plan)
    assert second is True or not str(second).startswith("the plan leaves its cause unproven"), "refused once"


def test_an_unproven_plan_after_reading_everything_is_not_refused_for_it():
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/x.rb").write_text("x\n")
    eng, tracker, plan = engine(), BudgetTracker(), planner.build_plan("bug")
    diagnose = next(s for s in plan.steps if s.name == "diagnose")
    tracker.note_read("api/app/models/x.rb")
    verdict = eng._accept_finish(diagnose, {"evidence": shaped("api/app/models/x.rb:1") + "\nCausa no demostrada."},
                                 tracker, "bug", plan)
    assert verdict is True or not str(verdict).startswith("the plan leaves its cause unproven"), verdict


def test_unproven_words_count_as_unconfirmed():
    for said in ("Cause unproven.", "causa no demostrada", "sin probar", "no probado"):
        assert planner.UNCONFIRMED.search(said), said


def test_a_bug_fix_may_create_files_and_update_an_existing_test():
    # Case 2: the fix needed a migration; cases 8, 26, 27: api_routes_sweep_test.rb:72 asks to remove a fixed route from
    # KNOWN_BROKEN, and the run paused with the suite red.
    assert refused("bug", "write_file", {"path": "api/db/migrate/20261202_add_legal_name.rb"}) == ""
    assert refused("bug", "edit_file", {"path": "api/test/integration/api_routes_sweep_test.rb"}) == ""
    assert "forbids" in refused("bug", "write_file", {"path": "api/x.rb"}, forbidden={"api/x.rb"})
    assert "api/" in refused("bug", "edit_file", {"path": "frontend/src/x.ts"}, red={"rails"})


def test_the_plan_text_keeps_every_ask_and_updates_a_known_broken_list():
    for said in ("already satisfies", "one numbered step per symptom", "known-broken", "sibling"):
        assert said in planner.PLAN_REPORT, said


def test_gates_send_a_run_back_four_times():
    assert replan.MAX_REPLANS == 4


def test_a_runner_that_exits_on_a_test_the_run_created_is_red_not_unavailable():
    # Case 5: run_vitest on the test the run had just written answered "env exited 1" and the run paused as if vitest
    # were missing; the test itself was what made vitest exit.
    fake_root()
    tracker = green_tracker(627)
    created = "frontend/src/views/inventory/__tests__/StockTable.test.tsx"
    tracker.note_write(created)
    tracker.created.add(created)
    tracker.gates["run_vitest"] = "env exited 1"
    owed = {"frontend": [created]}
    assert unavailable_gates(tracker, owed) == []
    other = green_tracker(627)
    other.note_write("frontend/src/services/X.ts")
    other.gates["run_vitest"] = "env exited 1"
    assert unavailable_gates(other, {"frontend": ["frontend/src/services/X.ts"]}) != [], "no file of its own: still down"


def test_a_query_that_names_no_node_lists_at_most_forty_similar():
    # Case 8: graph_query("frontend/src") answered 115,441 characters of similar names, twice.
    import networkx as nx
    g = nx.DiGraph()
    for n in range(500):
        g.add_node(f"frontend/src/views/V{n}.tsx", kind="file")
    real, local._graph = local._graph, g
    try:
        result = local.graph_query("frontend/src")
    finally:
        local._graph = real
    assert not result.ok and len(result.render()) < 4000 and "+460 more" in result.render()


def test_a_whole_file_read_again_unchanged_in_the_session_answers_with_a_note():
    # Delta 1: 8-15% of what the pilot's plans read were whole files already shown and unchanged (service_order.rb twice).
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    eng, tracker = engine(), BudgetTracker()
    eng._track("read_file", {"path": "api/app/models/a.rb"}, files.read_file("api/app/models/a.rb"), tracker)
    note = eng._already_whole({"path": "api/app/models/a.rb"}, tracker)
    assert note and "already" in note and "start_line" in note
    assert eng._already_whole({"path": "api/app/models/a.rb", "start_line": 1, "end_line": 2}, tracker) == ""
    tracker.shown_whole.pop("api/app/models/a.rb")  # what a write or the build's fresh session does
    assert eng._already_whole({"path": "api/app/models/a.rb"}, tracker) == ""


def test_a_write_and_the_builds_fresh_session_forget_what_was_shown_whole():
    root = fake_root()
    (root / "api/app/models").mkdir(parents=True)
    (root / "api/app/models/a.rb").write_text("class A\nend\n")
    eng, tracker = engine(), BudgetTracker()
    eng._track("read_file", {"path": "api/app/models/a.rb"}, files.read_file("api/app/models/a.rb"), tracker)
    assert "api/app/models/a.rb" in tracker.shown_whole
    tracker.note_write("api/app/models/a.rb")
    assert "api/app/models/a.rb" not in tracker.shown_whole


def test_the_build_report_prints_what_fix_did_not_the_plan_again():
    # Delta 1: the build's report repeated each plan step's text, Prior art, Risks and Discarded (case 29: 16,349 chars,
    # retyped by the skill); the plan the user approved already carries them.
    from agentic_os_harness.engine import planner as p
    fake_root()
    eng, tracker = engine(), BudgetTracker()
    plan = p.build_plan("bug")
    diagnose = next(s for s in plan.steps if s.name == "diagnose")
    diagnose.evidence = ("**Goal:** the cause\n**Prior art:** a sibling\n**Risks:** none\n"
                         "1. api/app/models/a.rb:1 - a long description of the change and its proof - gate run_tests\n"
                         "Discarded: frontend: untouched")
    plan.items = p.items(diagnose.evidence, "bug")
    tracker.note_write("api/app/models/a.rb")
    p.refresh_items(plan, tracker)
    fix = next(s for s in plan.steps if s.name == "fix")
    fix.evidence = "1. api/app/models/a.rb:1 - guard added"
    report = next(s for s in plan.steps if s.name == "report")
    eng._run_report(report, plan, tracker)
    assert "1. api/app/models/a.rb:1 - guard added" in report.evidence
    assert "long description" not in report.evidence and "Prior art" not in report.evidence
    assert "Discarded" not in report.evidence and "**Goal:** the cause" in report.evidence


def test_the_terminal_answer_carries_no_summary_block_nor_understood_line():
    from agentic_os_harness.render import render_answer
    understood = {"verb": "fix", "must_not": [], "scope": [], "all": False, "assumes": [], "asks": []}
    base = {"written": ["api/app/models/a.rb"], "understood": understood, "trace": []}
    plan = {**base, "steps": [{"name": "diagnose", "status": "done", "evidence": "**Goal:** g\n1. api/app/models/a.rb:1 - x"}]}
    built = {**base, "steps": plan["steps"] + [{"name": "report", "status": "done",
                                                 "evidence": "**Goal:** g\n1. api/app/models/a.rb:1 - done"}]}
    assert "Goal:      g" in render_answer(plan) and "**Understood:**" in render_answer(plan)
    assert "Goal:      g" not in render_answer(built) and "**Understood:**" not in render_answer(built)


def test_a_confident_no_change_is_not_refused_for_the_files_it_names():
    # Delta 3: case 14's no_change was right ("the source is already fixed") and the gate seeded 39,156 characters.
    root = fake_root()
    for path in ("api/app/models/x.rb", "frontend/src/views/Form.tsx"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("x\n")
    eng, tracker, plan = engine(), BudgetTracker(), planner.build_plan("bug")
    diagnose = next(s for s in plan.steps if s.name == "diagnose")
    tracker.note_read("api/app/models/x.rb")
    tracker.outlined.add("frontend/src/views/Form.tsx")
    args = {"evidence": shaped("api/app/models/x.rb:1"),
            "no_change": "api/app/models/x.rb:1 already sends unitCost; frontend/src/views/Form.tsx reads it"}
    verdict = eng._accept_finish(diagnose, args, tracker, "bug", plan)
    assert verdict is True or not str(verdict).startswith("the plan leaves its cause unproven"), verdict


def test_the_build_stays_in_the_plans_session_when_fresh_builds_are_off(monkeypatch):
    from agentic_os_harness.engine.loop import Run
    fake_root()
    restarted = []
    eng = engine()
    eng.llm = type("L", (), {"restart": lambda self: restarted.append(1)})()
    plan = planner.build_plan("bug")
    plan.items = planner.items("1. api/app/models/a.rb:1 - x - gate run_tests", "bug")
    tracker = BudgetTracker()
    tracker.rounds = 4
    run = Run.__new__(Run)
    run.plan, run.tracker, run.family, run.prior, run.history = plan, tracker, "bug", None, [{"role": "user", "content": "i"}]
    run.system, run.guidance, run.seeded = "system", "guidance", []
    fix = next(s for s in plan.steps if s.name == "fix")
    monkeypatch.setenv("AGENT_FRESH_BUILD", "off")
    eng._enter(run, fix)
    assert restarted == [] and run.system == "system"


def _reviewing(reply, monkeypatch):
    from agentic_os_harness.reflect import review
    bundles = []
    monkeypatch.setattr(review, "collect", lambda paths, read=(), **kw: bundles.append((paths, kw)) or "diff")
    monkeypatch.setattr(review.prompts, "get", lambda name, **variables: name)
    monkeypatch.delenv("AGENT_REVIEW", raising=False)
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    eng.llm = type("L", (), {"calls": 0, "chat": lambda self, m, tools: (setattr(self, "calls", self.calls + 1)
                                                                          or ({"content": reply}, {}))})()
    return eng, bundles


def test_an_inherited_finding_is_reported_and_does_not_send_the_run_back_to_fix(monkeypatch):
    eng, bundles = _reviewing('{"findings": [{"category": "bug_risk", "file": "app/services/s.rb", "line": 16, '
                              '"inherited": true, "description": "N+1 the change makes reachable"}]}', monkeypatch)
    plan = planner.build_plan("bug")
    tracker = green_tracker(627)
    tracker.review_at = -1
    assert eng._run_gates(plan.steps[3], plan, [], tracker) == "done"
    assert tracker.review[0]["inherited"] and not tracker.review_sent
    # a later delta review does not re-judge it
    tracker.note_write("app/models/x.rb")
    tracker.note_tests({"runs": 627, "failures": 0, "errors": 0})
    tracker.ok["run_rubocop"] = tracker.ok["self_check"] = True
    plan.steps[3].status = "pending"
    eng._run_gates(plan.steps[3], plan, [], tracker)
    assert bundles[-1][1]["earlier"] == []


def test_a_resumed_build_reviews_what_the_run_before_wrote(monkeypatch):
    eng, bundles = _reviewing('{"findings": []}', monkeypatch)
    tracker = green_tracker(627)
    tracker.review_at = -1
    tracker.written_before, tracker.written = {"app/models/x.rb"}, set()
    eng._review(tracker, "bug")
    assert bundles[0][0] == ["app/models/x.rb"] and bundles[0][1]["written"] == ["app/models/x.rb"]
    # with nothing written by either run there is no review call at all
    eng2, bundles2 = _reviewing('{"findings": []}', monkeypatch)
    empty = BudgetTracker()
    eng2._review(empty, "bug")
    assert bundles2 == [] and eng2.llm.calls == 0 and empty.review == []
