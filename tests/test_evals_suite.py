"""Invariants of the eval suite: what keeps it from being contaminated again. No ERP, no Phoenix, no LLM."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {p.stem: tomllib.loads(p.read_text()) for p in sorted((ROOT / "evals/tasks").glob("*.toml"))}
HARNESS_FAMILIES = ("bug", "add", "delete", "refactor", "question")
# Seen by the old suite, its lessons, the harness's comments or the bench: a task on them starts half-solved.
EXCLUDED = (
    "api/app/models/product.rb", "api/app/models/product_variant.rb", "api/app/services/concerns/paginated_index.rb",
    "api/app/services/goods_receipts/index_service.rb", "api/app/services/products/index_service.rb",
    "api/app/services/users/index_service.rb", "api/app/services/stock_manager_service.rb",
    "frontend/src/utils/hooks/useAuthority.ts", "frontend/src/services/ApiService.ts",
    "api/app/commands/accounting/post_invoice.rb", "api/app/services/permission_resolver.rb",
    "api/app/models/concerns/tenant_scoped.rb", "frontend/src/store/posStore.ts",
    "frontend/src/views/products/ProductForm/components/PricingCard.tsx", "frontend/src/utils/jsonApi.ts",
    "api/app/serializers/service_order_serializer.rb", "api/app/controllers/api/v1/branch_stocks_controller.rb",
    "frontend/src/services/StockService.ts", "frontend/src/views/inventory/InventoryPage.tsx",
    "frontend/src/services/ServiceOrderService.ts",
    "frontend/src/views/serviceOrders/components/ServiceOrderLinesManager.tsx",
)


def harness_source() -> str:
    # The profiles too: the ERP's wording (tool descriptions, prompts) lives there since 2026-11-22.
    return "\n".join(p.read_text() for p in [*(ROOT / "agentic_os_harness").rglob("*.py"), ROOT / "seed_prompts.py",
                                              *(ROOT / "profiles").glob("*.toml")])


def names_of(task: dict) -> list[str]:
    """What would show the harness was tuned on a task: its file's name and its symbol, namespace kept whole
    (Positions::IndexService, not the IndexService convention every service follows)."""
    return [Path(task["target"]).name, *re.findall(r"[A-Za-z_][\w:]*[?!]?", task.get("symbol", ""))]


def leaks(source: str, tasks: dict) -> dict[str, list[str]]:
    found = {}
    for name, task in tasks.items():
        if task["split"] != "holdout":
            continue
        hits = [w for w in names_of(task) if re.search(rf"(?<![\w/:]){re.escape(w)}(?![\w])", source)]
        if hits:
            found[name] = hits
    return found


def test_the_suite_has_both_splits_of_every_family():
    assert len(TASKS) == 26, sorted(TASKS)
    for split in ("dev", "holdout"):
        families = {t["family"] for t in TASKS.values() if t["split"] == split}
        assert set(HARNESS_FAMILIES) <= families, (split, families)


def test_every_instruction_is_its_own_task():
    # Three old tasks shared one instruction; the lesson memory keyed on it treated them as one task.
    seen: dict[str, str] = {}
    for name, task in TASKS.items():
        assert task["instruction"] not in seen, (name, seen.get(task["instruction"]))
        seen[task["instruction"]] = name


def test_one_target_per_task_except_declared_twins():
    # Five old tasks graded the same file: a lesson from one solved the other four.
    by_target: dict[str, list[str]] = {}
    for name, task in TASKS.items():
        by_target.setdefault(task["target"], []).append(name)
    for target, names in by_target.items():
        if len(names) > 1:
            assert len(names) == 2 and TASKS[names[0]].get("twin") == names[1] and TASKS[names[1]].get("twin") == names[0], \
                (target, names)


def test_no_task_is_about_a_file_the_old_suite_or_the_bench_used():
    for name, task in TASKS.items():
        touched = {task["target"], *(task.get("mutation") or {}).get("file", "").split()}
        assert not touched & set(EXCLUDED), (name, touched & set(EXCLUDED))


def test_every_task_carries_what_grades_it():
    solutions, accept = ROOT / "evals/solutions", ROOT / "evals/accept"
    for name, task in TASKS.items():
        expect = task.get("expect", "success")
        if task["family"] == "question":
            assert task.get("facts") and not task["allowed"], name
        elif expect in ("no_change", "stopped"):
            assert task.get("because") and not task["allowed"], name
        else:
            assert task.get("mutation") or (solutions / f"{name}.patch").exists(), name
        if task["family"] == "add":
            assert (accept / name).is_dir(), f"{name}: an add graded on the agent's own test grades nothing"


def test_holdout_never_reached_the_harness():
    assert leaks(harness_source(), TASKS) == {}
    # The check itself: a holdout symbol written into the harness is caught.
    holdout = next(n for n, t in TASKS.items() if t["split"] == "holdout" and t.get("symbol"))
    planted = harness_source() + f"\n# trace 1234abcd: {TASKS[holdout]['symbol']}\n"
    assert holdout in leaks(planted, TASKS)


if __name__ == "__main__":
    for fn in [f for n, f in sorted(globals().items()) if n.startswith("test_")]:
        fn()
        print(f"{fn.__name__} ok")
