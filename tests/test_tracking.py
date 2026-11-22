"""What a tool result changes in the tracker, and the budget the tracker keeps."""
import os

from helpers import (fake_root, fake_suites, PLAN_3D14E304, PLAN_4DD8EE02)
from agentic_os_harness.tools import files, registry
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine


def test_failed_write_is_not_counted():
    fake_root()
    tracker = BudgetTracker()
    Engine.__new__(Engine)._track("write_file", {"path": "../x.rb"}, files.write_file("../x.rb", "x"), tracker)
    assert tracker.writes == 0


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


def test_hypothesis_appears_after_two_replans():
    eng = Engine.__new__(Engine)
    plan = planner.build_plan("bug")
    tracker = BudgetTracker()
    tracker.note_write("app/models/x.rb")
    assert "Hypothesis:" not in (eng._plan_state(plan, plan.steps[3], tracker) + eng._plan_status(plan, plan.steps[3], tracker))
    tracker.replans["gates"] = 2
    state = eng._plan_state(plan, plan.steps[3], tracker) + eng._plan_status(plan, plan.steps[3], tracker)
    assert "Hypothesis:" in state and "app/models/x.rb" in state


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


def test_the_step_just_finished_hands_its_evidence_over():
    from agentic_os_harness.engine.loop import Engine
    plan = planner.build_plan("add")
    plan.steps[0].status = "done"
    plan.steps[0].evidence = "MARKER conversations_controller.rb:20"
    state = object.__new__(Engine)._plan_state(plan, plan.steps[1], BudgetTracker())
    assert "MARKER" in state, "fix cannot see what locate found"


def test_the_engine_budget_default():
    os.environ.pop("AGENT_MAX_ROUNDS", None)
    assert BudgetTracker().max_rounds == 32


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
