import re

from agentic_os_harness import layout

# Rounds, not messages: a round of the question family carries about eight tool results (trace
# 4487a572: 93 calls in 11 rounds), so KEEP_RECENT = 16 messages was two rounds, and files read in
# round 10 were already compacted when round 11 wrote the answer, which then made no claim about them.
KEEP_ROUNDS = 3
COMPACT_OVER = 1200
# What a compacted result keeps: the paths and path:line cites it showed, so the model still knows which
# files it has read and can cite or re-read them, and a search's whole file list.
PATHS = re.compile(layout.path_pattern() + r"(?::\d+)?")
MAX_PATHS = 40


def summary(message: dict) -> str:
    content = message.get("content") or ""
    head = content.splitlines()[0][:160] if content else ""
    subject = message.get("subject") or ""
    label = f"[compacted] {message.get('name') or 'tool'} {subject}".rstrip()
    if message.get("name") == "search_repo":
        return f"{label}: {', '.join(content.splitlines())}"  # the listing is the result; it is short
    if message.get("name") == "read_file" and subject:
        lines = [line.split("\t", 1)[0].strip() for line in content.splitlines() if "\t" in line]
        span = f" lines {lines[0]}-{lines[-1]}" if lines else ""
        return f"{label}{span} (read this run; re-read to cite a line)"
    paths = list(dict.fromkeys(PATHS.findall(content)))
    return f"{label}: {head}" + (f"\n  showed: {', '.join(paths[:MAX_PATHS])}" if paths else "")


def recent_from(history: list[dict]) -> int:
    """The index where the last KEEP_ROUNDS rounds start: a round opens with an assistant message."""
    starts = [i for i, m in enumerate(history) if m.get("role") == "assistant"]
    return starts[-KEEP_ROUNDS] if len(starts) >= KEEP_ROUNDS else 0


def last_round(history: list[dict]) -> int:
    """The index where the round just closed starts."""
    return max((i for i, m in enumerate(history) if m.get("role") == "assistant"), default=0)


def compact(history: list[dict], boundary: int = 0) -> list[dict]:
    # A view for the model; history itself stays intact and goes to the episode as the trace.
    # Messages before boundary belong to finished steps: their step's evidence is in the plan
    # state every round, so their long tool output compacts even inside the recent window.
    recent = recent_from(history)
    out = []
    for i, message in enumerate(history):
        content = message.get("content") or ""
        if message.get("role") == "tool" and len(content) > COMPACT_OVER and (i < boundary or i < recent):
            message = {**message, "content": summary(message)}
        out.append(message)
    return out
