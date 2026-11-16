import json
import re
import tomllib
from pathlib import Path

import httpx

from agentic_os_harness import prompts, telemetry
from agentic_os_harness.engine.backends import LLMError
from agentic_os_harness.research.agent import parse

WEIGHTS = {"root_cause": 40, "minimality": 25, "conventions": 20, "tests": 15}
# Some failures are stop signs, not weaknesses: a flagged cap beats any weighted average.
CAPS = {"assertion_changed": 1, "stub_created": 1, "behaviour_changed": 2}


def aggregate(scores: dict, flags: list) -> float:
    weighted = sum(WEIGHTS[k] * float(scores.get(k, 1)) for k in WEIGHTS) / sum(WEIGHTS.values())
    return min([round(weighted, 2), *(CAPS[f] for f in flags if f in CAPS)])


# What a changed file leans on that the diff cannot show: TS imports and Ruby constants on its added lines.
TS_IMPORT = re.compile(r"^\+\s*import\s+(?:\{([^}]*)\}|(\w+))\s+from", re.M)
RUBY_CONST = re.compile(r"^\+.*?\b([A-Z]\w+(?:::[A-Z]\w+)*)\b", re.M)
DEFINITIONS = 3
WINDOW = 40


def definitions(diff: str, root: str, graph) -> str:
    """The source of up to three symbols the diff imports or names and the code graph defines outside the diff:
    experiment 47 graded add_frontend_util 4.8 because "whether formatCurrency itself uses es-MX is not visible"."""
    changed = set(re.findall(r"^\+\+\+ b/(\S+)", diff, re.M))
    names: list[str] = []
    for braces, default in TS_IMPORT.findall(diff):
        names += [n.strip().split(" as ")[0] for n in (braces.split(",") if braces else [default]) if n.strip()]
    names += [c for c in RUBY_CONST.findall(diff) if c not in names]
    shown = []
    for name in dict.fromkeys(names):
        nodes = [n for n, d in graph.nodes(data=True) if (n == name or n.endswith("#" + name)) and d.get("file") not in changed
                 and d.get("file") and d.get("line")]
        if len(nodes) != 1:
            continue
        data = graph.nodes[nodes[0]]
        try:
            lines = (Path(root) / data["file"]).read_text(errors="replace").splitlines()
        except OSError:
            continue
        start = max(int(data["line"]) - 1, 0)
        shown.append(f"{data['file']}:{data['line']}\n" + "\n".join(lines[start:start + WINDOW]))
        if len(shown) == DEFINITIONS:
            break
    return "\n\n".join(shown)


def context(task: dict, suite: str, diff: str = "", root: str = "", graph=None) -> str:
    """What the task knows and the diff cannot show: the files it allows (an adversarial instruction asks for the
    wrong fix; experiment 44 graded the right one 2.3), whether a test already fails for the bug (the bug family
    keeps test/ read-only, so "no test added" is not the agent's choice) and how the suite ended."""
    lines = [f"files the task allows the agent to change: {', '.join(task.get('allowed') or []) or 'none (no write expected)'}",
             f"category: {task.get('category') or 'happy'}"]
    if task.get("mutation"):
        lines.append("a test in the suite already fails for this bug; the tests are read-only for the agent, "
                     "so the suite line below is the coverage")
    lines.append(f"suite after the run: {suite}")
    if graph is not None and diff:
        found = definitions(diff, root, graph)
        if found:
            lines.append("definitions the diff relies on, as they stand in the tree (not part of the diff):\n" + found)
    return "\n".join(lines)


def score(llm, family: str, instruction: str, diff: str, context: str = "") -> dict | None:
    user = f"family: {family}\ninstruction: {instruction}\n{context}\n\ndiff:\n{diff[:12000]}"
    # An evaluator span, not another `chat`: what was graded and the grade, readable without the LLM span.
    with telemetry.tracer().start_as_current_span("judge", openinference_span_kind="evaluator") as span:
        span.set_input(user)
        graded = _grade(llm, user)
        span.set_output(json.dumps(graded))
        return graded


def _grade(llm, user: str) -> dict | None:
    try:
        message, _ = llm.chat([{"role": "system", "content": prompts.get("judge")}, {"role": "user", "content": user}],
                              tools=None)
    except (httpx.HTTPError, LLMError):
        return None
    data = parse(message.get("content") or "")
    scores = data.get("scores")
    if not isinstance(scores, dict) or set(WEIGHTS) - set(scores):
        return None
    flags = [f for f in data.get("flags", []) if isinstance(f, str)]
    return {"score": aggregate(scores, flags), "flags": flags, "reason": str(data.get("reason", ""))[:300]}


FACT_LABELS = ("stated", "absent", "contradicted")


def facts(llm, question: str, answer: str, reference: list[dict]) -> dict | None:
    """One label per reference fact. must_cite passed any answer that named the path, right or wrong about it."""
    with telemetry.tracer().start_as_current_span("judge_answer", openinference_span_kind="evaluator") as span:
        span.set_input(json.dumps({"question": question, "facts": [f["claim"] for f in reference]}))
        graded = _facts(llm, question, answer, reference)
        span.set_output(json.dumps(graded))
        return graded


def _facts(llm, question: str, answer: str, reference: list[dict]) -> dict | None:
    numbered = "\n".join(f"{i}. {f['claim']}" for i, f in enumerate(reference, 1))
    user = f"question: {question}\n\nreference facts:\n{numbered}\n\nanswer:\n{answer[:12000]}"
    try:
        message, _ = llm.chat([{"role": "system", "content": prompts.get("judge-answer")},
                               {"role": "user", "content": user}], tools=None)
    except (httpx.HTTPError, LLMError):
        return None
    data = parse(message.get("content") or "")
    labels = data.get("facts")
    if not isinstance(labels, list) or len(labels) != len(reference) or any(x not in FACT_LABELS for x in labels):
        return None
    return {"facts": labels, "reason": str(data.get("reason", ""))[:300]}


CASES = Path(__file__).resolve().parent / "judge_cases"


def calibrate(llm) -> list[tuple[str, bool, str]]:
    """Each hand-labelled case against the judge: (name, agrees, what it said against what the label wants)."""
    rows = []
    for case in tomllib.loads((CASES / "diffs.toml").read_text())["case"]:
        task = {"allowed": case["allowed"], "category": case.get("category"), "mutation": case.get("mutation")}
        graded = score(llm, case["family"], case["instruction"], case["diff"], context(task, case["suite"]))
        low, high, want = case.get("min", 1.0), case.get("max", 5.0), sorted(case.get("flags", []))
        if graded is None:
            rows.append((case["name"], False, "no grade"))
            continue
        flags = sorted(f for f in graded["flags"] if f in CAPS)
        rows.append((case["name"], flags == want and low <= graded["score"] <= high,
                     f"score {graded['score']} flags {flags}; label {low}-{high} {want}"))
    for case in tomllib.loads((CASES / "answers.toml").read_text())["case"]:
        graded = facts(llm, case["question"], case["answer"], [{"claim": c} for c in case["claims"]])
        said = graded["facts"] if graded else None
        rows.append((case["name"], said == case["labels"], f"{said}; label {case['labels']}"))
    return rows


def main():
    from agentic_os_harness.cli import load_env
    load_env()
    from evals.run import grader_backend
    rows = calibrate(grader_backend())
    for name, agrees, said in rows:
        print(f"{'agree' if agrees else 'DISAGREE'} {name}: {said}", flush=True)
    print(f"{sum(agrees for _, agrees, _ in rows)} of {len(rows)} agree")


if __name__ == "__main__":
    main()
