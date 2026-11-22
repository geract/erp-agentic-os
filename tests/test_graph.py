"""The code graph: how it is assembled and refreshed, and what its tools answer."""
import json
import os
import tempfile
from pathlib import Path

from helpers import (fake_root, local_result)
from agentic_os_harness.tools import registry
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine
from agentic_os_harness.memory import working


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


def test_the_bug_plan_locates_and_diagnoses_in_one_step():
    # Chats 14-15 of the trace: diagnose restated locate's evidence in 16.4 s, as the answer step of a question did.
    plan = planner.build_plan("bug")
    assert [s.name for s in plan.steps] == ["reproduce", "diagnose", "fix", "gates", "report"]
    for tool in ("graph_query", "search_repo", "graph_impact"):
        assert tool in plan.steps[1].goal, tool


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
