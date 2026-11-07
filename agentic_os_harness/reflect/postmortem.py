import httpx

from agentic_os_harness import prompts, telemetry
from agentic_os_harness.engine.backends import LLMError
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
    # The files a step set aside moved from the tail of its evidence to its notes; the prompt still
    # asks which listed files were neither read nor dismissed.
    steps = "\n".join(f"- {s['name']}: {s['status']} - {truncate(s['evidence'], HEAD, TAIL)}\n"
                      + (f"  set aside: {truncate(s['notes'], HEAD, TAIL)}\n" if s.get("notes") else "")
                      + "  tools: " + ", ".join(t["function"]["name"] for t in registry.tools_for_step(s["name"]))
                      for s in episode["steps"])
    # Which tools the run called, counted: the prompt asks whether the graph was consulted before the
    # files, and 18 episodes' lessons never said, because nothing here showed it.
    called: dict[str, int] = {}
    for m in episode.get("trace") or []:
        for c in m.get("tool_calls") or []:
            name = c["function"]["name"]
            called[name] = called.get(name, 0) + 1
    calls = ", ".join(f"{n} {k}" for n, k in sorted(called.items(), key=lambda kv: -kv[1])) or "none"
    summary = (f"instruction: {episode['instruction']}\nresult: {episode['result']} ({episode['stop_reason']})\n"
               f"rounds: {episode['rounds']}\ntools called: {calls}\n"
               f"{steps}")
    with telemetry.tracer().start_as_current_span("postmortem", openinference_span_kind="chain") as span:
        span.set_input(summary)
        try:
            message, _ = llm.chat([{"role": "system", "content": prompts.get("postmortem")}, {"role": "user", "content": summary}], tools=None)
        except (httpx.HTTPError, LLMError):
            return ""
        found = (message.get("content") or "").strip()
        span.set_output(found)
        return found
