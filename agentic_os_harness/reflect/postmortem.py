import httpx

from agentic_os_harness import prompts, telemetry
from agentic_os_harness.engine.loop import LLMError
from agentic_os_harness.tools import registry
from agentic_os_harness.tools.format import truncate

# What a step declares it could not prove sits at its end, so a head-only cut erases exactly the
# part worth remembering: [:300] dropped 90% of trace 2ccb6c97's evidence and the postmortem
# reported a run with no blockers while its verify step had written "not covered by any automated
# test". Measured over 218 step evidences: p50 15 lines, p90 27.
HEAD, TAIL = 12, 8


def lessons(llm, episode: dict) -> str:
    # The tools each step had: the lesson of trace 6486630e asked the next run to run a test locate has
    # no tool for, recall fed it back, and the run spent rounds on a gap it could not close.
    steps = "\n".join(f"- {s['name']}: {s['status']} - {truncate(s['evidence'], HEAD, TAIL)}\n  tools: "
                      + ", ".join(t["function"]["name"] for t in registry.tools_for_step(s["name"]))
                      for s in episode["steps"])
    summary = (f"instruction: {episode['instruction']}\nresult: {episode['result']} ({episode['stop_reason']})\n"
               f"rounds: {episode['rounds']}\n{steps}")
    with telemetry.tracer().start_as_current_span("postmortem", openinference_span_kind="chain") as span:
        span.set_input(summary)
        try:
            message, _ = llm.chat([{"role": "system", "content": prompts.get("postmortem")}, {"role": "user", "content": summary}], tools=None)
        except (httpx.HTTPError, LLMError):
            return ""
        found = (message.get("content") or "").strip()
        span.set_output(found)
        return found
