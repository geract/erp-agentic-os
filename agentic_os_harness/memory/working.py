KEEP_RECENT = 16
COMPACT_OVER = 1200


def compact(history: list[dict], boundary: int = 0) -> list[dict]:
    # A view for the model; history itself stays intact and goes to the episode as the trace.
    # Messages before boundary belong to finished steps: their step's evidence is in the plan
    # state every round, so their long tool output compacts even inside the recent window.
    out = []
    for i, message in enumerate(history):
        content = message.get("content") or ""
        if message.get("role") == "tool" and len(content) > COMPACT_OVER and \
                (i < boundary or i < len(history) - KEEP_RECENT):
            message = {**message, "content": f"[compacted] {content.splitlines()[0][:160]}"}
        out.append(message)
    return out
