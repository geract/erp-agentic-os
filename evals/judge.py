import json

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


def score(llm, family: str, instruction: str, diff: str) -> dict | None:
    user = f"family: {family}\ninstruction: {instruction}\n\ndiff:\n{diff[:12000]}"
    # An evaluator span, not another `chat`: what was graded and the grade, readable without the LLM span.
    with telemetry.tracer().start_as_current_span("judge", openinference_span_kind="evaluator") as span:
        span.set_input(user)
        graded = _grade(llm, user)
        span.set_output(json.dumps(graded))
        return graded


def _grade(llm, user: str) -> dict | None:
    try:
        message, _ = llm.chat([{"role": "system", "content": prompts.get("judge")}, {"role": "user", "content": user}], tools=None)
    except (httpx.HTTPError, LLMError):
        return None
    data = parse(message.get("content") or "")
    scores = data.get("scores")
    if not isinstance(scores, dict) or set(WEIGHTS) - set(scores):
        return None
    flags = [f for f in data.get("flags", []) if isinstance(f, str)]
    return {"score": aggregate(scores, flags), "flags": flags, "reason": str(data.get("reason", ""))[:300]}
