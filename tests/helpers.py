"""What the tests share: the fake roots and suites, the fake engines, and the plans and outputs recorded from real runs."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Traces c531f066d6 and 2621eb4164 in the clifford-os project are this file's own spans (the harness this one was cloned from).
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from agentic_os_harness.tools import registry
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine


def erp_prompt_source() -> str:
    """The prompts the ERP reads: the source worded for any project and, over it, the ERP's own words."""
    root = Path(__file__).resolve().parents[1]
    return (root / "seed_prompts.py").read_text() + (root / "profiles" / "erp.prompts.toml").read_text()


def fake_root() -> Path:
    root = Path(tempfile.mkdtemp())
    os.environ["ERP_ROOT"] = str(root)
    return root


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


def local_result(content):
    from agentic_os_harness.tools.format import ToolResult
    return ToolResult(True, content)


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


def eval_span(name, kind, span_id, parent=None, end="2026-09-18T20:00:00+00:00", **attributes):
    return {"name": name, "span_kind": kind, "parent_id": parent, "start_time": end, "end_time": end,
            "context": {"trace_id": "t", "span_id": span_id}, "attributes": attributes}


# Need Postgres, the erp graph or recorded episodes: none of those exist on a CI runner.
ENV_ONLY = {"test_graph_tools_on_the_real_graph", "test_index_round_trip_on_the_vector_db",
            "test_semantic_memory_recalls_a_lesson_and_survives_a_dead_db", "test_fabrication_count_on_a_real_episode",
            "test_families_and_templates", "test_researcher_admits_not_found_instead_of_synthesising",
            "test_self_check_accepts_repo_relative_paths", "test_labels_cover_the_recorded_episodes",
            "test_write_file_rejects_typescript_that_does_not_parse",
            "test_graph_tools_list_every_edge_with_its_file_and_no_cap",
            "test_the_real_graph_has_no_ruby_calls_into_the_frontend_and_sees_pricing_callbacks"}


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


# Run dcc41ecc (var/run-20261108-162242.log): four files written, every suite green, and `result: stopped`.
ESLINT_262 = ("\n{root}/frontend/src/views/serviceOrders/components/ServiceOrderLinesManager.tsx\n"
              "  262:15  error    'allNonTransferable' is assigned a value but never used  @typescript-eslint/no-unused-vars\n"
              "  494:25  warning  Callbacks must be listed after all other props           react/jsx-sort-props\n\n"
              "✖ 2 problems (1 error, 1 warning)\n  0 errors and 1 warning potentially fixable with the `--fix` option.\n")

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

RED_INVOICE = ("Failure:\nInvoiceSerializerTest#test_exposes_the_supplier_name "
               "[test/serializers/invoice_serializer_test.rb:13]:\nExpected: \"Proveedora Acme\"\n  Actual: nil\n\n"
               "bin/rails test test/serializers/invoice_serializer_test.rb:10\n\n")

ASKS_4DD8EE02 = ["los filtros funcionen", "costo unitario muestre el precio", "campo con la ubicación del producto"]

# Step 5 of the plan run ad907ae9 built (var/logs/run-20261116-133844.log): the judge found its filter hides barcode matches.
UNCONFIRMED_STEP = ("5. frontend/src/views/inventory/StockTable.tsx:24 - sustituir `const filtered = data` por un filtro local "
                    "sobre searchValue. Gate: el mismo StockTable.test.tsx del punto 4. Causa sin confirmar (no se leyó "
                    "ListFilterBar.tsx). (ask 1)")
