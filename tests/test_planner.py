"""The plan: its templates, the reading of the instruction and the prompts it is written from."""
import json

from helpers import (erp_prompt_source, fake_root, PLAN_3D14E304, PLAN_4DD8EE02)
from agentic_os_harness.tools import registry
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.loop import Engine


def test_bug_template_order():
    plan = planner.build_plan("bug")
    assert [s.name for s in plan.steps] == ["reproduce", "diagnose", "fix", "gates", "report"]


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


def test_every_family_builds_a_plan():
    for family in planner.FAMILIES:
        assert planner.build_plan(family).steps


def test_the_gates_goal_names_the_gates_of_both_code_bases():
    # "Suite green, rubocop clean, self-check clean" was the goal shown for a frontend change.
    for family in ("bug", "add", "refactor", "delete"):
        goal = next(s for s in planner.build_plan(family).steps if s.name == "gates").goal
        assert "api/" in goal and "frontend/" in goal and "run_tsc" in goal, (family, goal)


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


def test_plan_items_never_target_a_directory():
    # Experiment 44, add_scope_product: "api/test/models/product_test.rb (new, in api/test/models)" left item 2
    # pending on the directory after the file was written.
    items = planner.items("1. api/test/models/product_test.rb (new, in api/test/models) — the scope's test\n", "add")
    assert items[0].targets == ["api/test/models/product_test.rb"]


def test_a_plan_item_closes_on_the_file_it_marks_new():
    # Experiment 46, add_scope_product: item 2 named the new test and, before the dash, the test and the factory
    # it follows; fix was refused with the item pending after the new test was written.
    line = ("2. api/test/models/product_test.rb (new), following api/test/models/product_attribute_test.rb:5-13 "
            "and api/test/factories/products.rb:4-9 — the scope's test\n")
    assert planner.items(line, "add")[0].targets == ["api/test/models/product_test.rb"]
    both = "1. api/test/models/a_test.rb and api/test/models/b_test.rb — both extended\n"
    assert planner.items(both, "add")[0].targets == ["api/test/models/a_test.rb", "api/test/models/b_test.rb"], \
        "no new mark: the tests before the dash, as before"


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


def test_the_test_map_asks_for_the_value_that_makes_the_changed_line_run():
    # Run 4dd8ee02's serializer test built BranchStock.new and asserted location_name is nil: the lookup never ran.
    root = fake_root()
    (root / "api/test/models").mkdir(parents=True)
    (root / "api/test/models/x_test.rb").write_text("class XTest\nend\n" * 40)
    assert "not only nil" in planner.test_map(), planner.test_map()
