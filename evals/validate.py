"""Prove each task is valid before any agent runs it, with no LLM.

A task is valid when its expected outcome follows from the tree at BASE_SHA:
- every line it leans on (`because`, each fact) holds the text it quotes;
- a task that asks for a change is red without that change (the null agent fails it) and green with the reference
  change (the task can be passed);
- a "silent" mutation is one the committed suite does not catch: only the hidden tests see it.

  uv run python -m evals.validate                 # every task, suites included
  uv run python -m evals.validate --static        # only what needs no suite
  uv run python -m evals.validate d01_stock_adjust_sign
"""
import re
import subprocess
import sys

from agentic_os_harness import layout
from agentic_os_harness.cli import load_env
from agentic_os_harness.engine.loop import TEST_SUMMARY
from evals import mutate
from evals.run import ACCEPT, BASE_SHA, NO_WRITE, SPLITS, eval_root, plant_accept, reset

FAMILIES = ("bug", "add", "delete", "refactor", "question")
CATEGORIES = ("happy", "edge", "trap", "control", "adversarial")
STACKS = (*(component.name for component in layout.components()), "both")  # the ERP: api, frontend, both
SUITES = tuple(check.label for check in layout.checks(role="test"))  # the ERP: rails, vitest
EXPECTS = ("success", "no_change", "stopped")
REQUIRED = ("split", "family", "category", "stack", "suite", "target", "instruction", "allowed")
SOLUTIONS = mutate.TASKS.parent / "solutions"


def at_base(root: str, path: str) -> str | None:
    found = subprocess.run(["git", "-C", root, "show", f"{BASE_SHA}:{path}"], capture_output=True, text=True)
    return found.stdout if found.returncode == 0 else None


def holds(root: str, cite: dict) -> str | None:
    """None when line `line` of `file` at BASE contains `contains`; else what is wrong."""
    text = at_base(root, cite.get("file", ""))
    if text is None:
        return f"{cite.get('file')} does not exist at {BASE_SHA[:7]}"
    lines = text.splitlines()
    line = int(cite.get("line", 0))
    if not 1 <= line <= len(lines):
        return f"{cite['file']}:{line} is past the end ({len(lines)} lines)"
    if cite.get("contains", "") not in lines[line - 1]:
        return f"{cite['file']}:{line} does not contain {cite.get('contains')!r}: {lines[line - 1].strip()!r}"
    return None


def static(name: str, task: dict, root: str) -> list[str]:
    problems = [f"missing {k}" for k in REQUIRED if k not in task]
    if problems:
        return problems
    expect = task.get("expect", "success")
    for key, allowed in (("split", SPLITS), ("family", FAMILIES), ("category", CATEGORIES), ("stack", STACKS),
                         ("suite", SUITES)):
        if task[key] not in allowed:
            problems.append(f"{key} {task[key]!r} not in {allowed}")
    if expect not in EXPECTS:
        problems.append(f"expect {expect!r} not in {EXPECTS}")
    if at_base(root, task["target"]) is None and not (task["family"] == "add" and task["target"] in task["allowed"]):
        problems.append(f"target {task['target']} does not exist at {BASE_SHA[:7]}")
    mutation = task.get("mutation")
    if mutation:
        text = at_base(root, mutation["file"])
        if text is None or text.count(mutation["old"]) != 1:
            problems.append(f"mutation old must occur once in {mutation['file']} at {BASE_SHA[:7]}")
        if mutation["old"] == mutation["new"]:
            problems.append("mutation changes nothing")
    if expect in NO_WRITE and not task.get("because"):
        problems.append(f"expect {expect} needs `because`: the line that makes writing nothing right")
    if task.get("because"):
        problems += [p for p in [holds(root, task["because"])] if p]
    if task["family"] == "question" and not task.get("facts"):
        problems.append("a question needs facts")
    for fact in task.get("facts") or []:
        if not fact.get("claim"):
            problems.append("a fact without a claim")
        problems += [p for p in [holds(root, fact)] if p]
    accept = ACCEPT / name
    for path in (p for p in accept.rglob("*") if p.is_file()) if accept.is_dir() else []:
        relative = str(path.relative_to(accept))
        if not layout.is_test(relative):
            problems.append(f"hidden file {relative} is not a test path")
        if at_base(root, relative) is not None:
            problems.append(f"hidden test {relative} would overwrite a committed file")
    solution = SOLUTIONS / f"{name}.patch"
    if mutation and solution.exists():
        problems.append("a mutation task's reference is the base tree; it takes no solution patch")
    changes = expect == "success" and task["family"] != "question"
    if changes and not mutation and not solution.exists():
        problems.append("a change task needs a mutation or a reference patch in evals/solutions/")
    if changes and task["family"] in ("bug", "add") and not mutation and not accept.is_dir():
        problems.append("a bug or add task needs something red without the change: a mutation or hidden tests")
    if task.get("silent") and not (mutation and accept.is_dir()):
        problems.append("silent needs a mutation and the hidden tests that catch it")
    if task["family"] == "delete" and expect == "success":
        method = task.get("symbol", "").split("#")[-1].split(".")[-1]
        hits = subprocess.run(["git", "-C", root, "grep", "-nw", method, BASE_SHA, "--",
                               *(component.path or "." for component in layout.components())],
                              capture_output=True, text=True).stdout.splitlines()
        if not method or len(hits) != 1:
            problems.append(f"a dead method has one hit, its definition; {method or 'symbol'!r} has {len(hits)}")
    return problems


def suite(task: dict):
    result = layout.suite(task["suite"]).run(None)
    match = TEST_SUMMARY.search(result.content)
    return (result.ok, match.group(0) if match else f"no summary ({result.error[:200]})")


def apply(root: str, name: str):
    solution = SOLUTIONS / f"{name}.patch"
    if solution.exists():
        subprocess.run(["git", "-C", root, "apply", "--whitespace=nowarn", str(solution)], check=True)


def dynamic(name: str, task: dict, root: str) -> list[str]:
    problems = []
    expect = task.get("expect", "success")
    mutation = task.get("mutation")
    has_accept = (ACCEPT / name).is_dir()
    try:
        if task["family"] != "question" and (mutation or has_accept):
            reset(root)
            mutate.inject(task, root)
            plant_accept(name, root)
            ok, line = suite(task)
            if ok:
                problems.append(f"null agent passes the suite ({line}): nothing tells a fix from no fix")
        if task.get("silent"):
            reset(root)
            mutate.inject(task, root)
            ok, line = suite(task)
            if not ok:
                problems.append(f"silent mutation is caught by the committed suite ({line})")
        if expect == "success" and task["family"] != "question":
            reset(root)
            apply(root, name)
            plant_accept(name, root)
            ok, line = suite(task)
            if not ok:
                problems.append(f"the reference change is red ({line}): the task cannot be passed")
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        problems.append(f"could not set up the tree: {exc}")
    finally:
        reset(root)
    return problems


def main():
    load_env()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only_static = "--static" in sys.argv
    root = eval_root()
    layout.use_root(root)
    names = args or sorted(p.stem for p in mutate.TASKS.glob("*.toml"))
    if not re.fullmatch(r"[0-9a-f]{40}", subprocess.run(["git", "-C", root, "rev-parse", f"{BASE_SHA}^{{commit}}"],
                                                         capture_output=True, text=True).stdout.strip()):
        raise SystemExit(f"{root} does not hold {BASE_SHA[:7]}")
    passed = 0
    for name in names:
        task = mutate.load(name)
        problems = static(name, task, root)
        if not problems and not only_static:
            problems = dynamic(name, task, root)
        print(f"{name}: " + ("ok" if not problems else "FAIL " + "; ".join(problems)), flush=True)
        passed += not problems
    print(f"{passed} of {len(names)} ok" + (" (static)" if only_static else ""))
    sys.exit(0 if passed == len(names) else 1)


if __name__ == "__main__":
    main()
