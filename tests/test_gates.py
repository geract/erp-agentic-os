"""What finish_step must pass, and what the suites, the linters, the review and the proof decide."""
import json
import os

from helpers import (erp_prompt_source, fake_root, shaped, green_tracker, local_result, PLAN_3D14E304, _Patched, ESLINT_262,
                     PLAN_4DD8EE02, WRITTEN_4DD8EE02, RED_INVOICE, ASKS_4DD8EE02, UNCONFIRMED_STEP)
from agentic_os_harness.tools import files, registry
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine


def test_finish_step_needs_evidence_the_tools_showed():
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    tracker.seen_paths.add("test/models/token_quota_test.rb:36")
    tracker.test_summaries.append({"runs": 1, "failures": 1, "errors": 0, "writes_at": 0})
    step = planner.Step("reproduce", "x")
    assert eng._accept_finish(step, {"evidence": "stock_manager_service_test.rb:235"}, tracker) is not True
    assert eng._accept_finish(step, {"evidence": "test/models/token_quota_test.rb:36 fails"}, tracker) is True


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


def test_bug_family_writes_new_files_and_edits_tests():
    from agentic_os_harness.engine.loop import refused
    # Since the 2026-12-02 bench: a fix may need a migration (case 2) or a KNOWN_BROKEN entry taken out (cases 8, 26, 27).
    assert not refused("bug", "write_file", {"path": "api/app/models/product.rb"}), "new files in a bug fix"
    assert not refused("bug", "edit_file", {"path": "api/test/models/product_test.rb"})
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
    assert not refused("bug", "edit_file", {"path": "frontend/src/utils/hooks/__tests__/useAuthority.test.ts"})
    assert refused("refactor", "edit_file", {"path": "frontend/src/services/ApiService.test.ts"})
    assert not refused("bug", "edit_file", {"path": "frontend/src/utils/hooks/useAuthority.ts"})


def test_add_gates_need_more_runs_than_baseline():
    eng = Engine.__new__(Engine)
    assert eng._gate_verdict(green_tracker(627), "add") is not True
    assert eng._gate_verdict(green_tracker(628), "add") is True
    assert eng._gate_verdict(green_tracker(627), "bug") is True


def test_replan_returns_to_fix_four_times_then_stops():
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
    for _ in range(replan.MAX_REPLANS - 1):
        assert replan.replan(plan, gates, tracker, "gates red") == "fix"
    assert replan.replan(plan, gates, tracker, "gates red") is None
    assert replan.replan(plan, plan.steps[1], tracker, "no new evidence") is None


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


def test_eslint_is_judged_against_what_the_file_carried_before_the_run():
    # A no-unused-vars at HEAD:262 sent the build back to fix, where the model deleted a line the plan never named.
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
