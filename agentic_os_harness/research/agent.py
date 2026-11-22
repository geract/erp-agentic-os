import json
import re
import time

from agentic_os_harness import layout, prompts
from agentic_os_harness.graph import local
from agentic_os_harness.research import index, web
from agentic_os_harness.tools.format import ToolResult

MAX_PASSES = 3
K = 6
# One research() is a single engine round, and the run's wall-clock is only checked between rounds:
# measured, this can reach 7 LLM passes, so without its own ceiling one tool call outlives the run.
MAX_CALLS = 7
BUDGET_SECONDS = 180
JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class Spent(Exception):
    pass


def parse(text: str) -> dict:
    match = JSON_BLOCK.search(text or "")
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def ask(llm, system: str, user: str) -> str:
    message, _ = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], tools=None)
    return message.get("content") or ""


def numbered(passages: list[dict]) -> str:
    return "\n\n".join(f"[{i}] ({p['kind']} {p['source']}) {p['content']}" for i, p in enumerate(passages, 1))


# What the corpus holds, by kind. The framework's own source comments are indexed for a Rails component alone.
KINDS = ("comment", "project_doc", "commit", "guide", "book",
         *(("rails_source",) if any(c.adapter == "ruby" for c in layout.components()) else ()), "lesson")
CORPUS_K = 8


def search_corpus(question: str, kinds: list[str] | None = None, k: int = CORPUS_K) -> ToolResult:
    """One retriever hop, no LLM: the passages nearest the question, with kind, source and score.
    The multi-pass researcher costs up to 7 LLM passes; most lookups need only this."""
    unknown = sorted(set(kinds or ()) - set(KINDS))
    if unknown:
        return ToolResult(False, error=f"unknown kinds {', '.join(unknown)}; kinds: {', '.join(KINDS)}")
    found = index.search(question, max(1, min(int(k), 30)), kinds or None)
    if not found:
        return ToolResult(True, "Nothing indexed matches.")
    lines = [f"[{i}] ({p['kind']} {p['source']} score={p['score']:.2f}) {p['content']}"
             for i, p in enumerate(found, 1)]
    return ToolResult(True, "\n\n".join(lines))


def research(question: str, llm=None) -> ToolResult:
    if llm is None:
        from agentic_os_harness.engine.backends import backend
        llm = backend()
    deadline = time.monotonic() + BUDGET_SECONDS
    spent = []

    def bounded(system: str, user: str) -> str:
        if len(spent) >= MAX_CALLS or time.monotonic() > deadline:
            raise Spent()
        spent.append(1)
        return ask(llm, system, user)

    try:
        return _research(question, bounded)
    except Spent:
        return ToolResult(True, f"The researcher stopped at its own budget ({len(spent)} passes, "
                                f"{BUDGET_SECONDS}s) without an answer. Read the files directly.")


def with_graph(useful: list[dict]) -> list[dict]:
    # Vector search found the comment; the code graph adds what it sits in and who depends on it, after
    # the critic so the traversal runs only for the passages that bear on the question.
    out, added = [], set()
    for p in useful:
        out.append(p)
        if p["kind"] == "comment":
            context = local.context_at(p["source"], p["content"].rpartition("\n")[2])
            if context and context not in added:  # two comments of one method share its node
                added.add(context)
                out.append({"id": f"graph:{p['source']}", "source": p["source"], "kind": "graph", "page": None,
                            "content": context, "score": p.get("score", 0.0)})
    return out


def _research(question: str, bounded) -> ToolResult:
    # The question itself is the first query; the planner's three run only when the corpus did not answer it
    # (trace a48bd5f3: named.rb:57 came up at the first search and the run still paid the planning pass).
    queries, planned = [question], False
    passages: list[dict] = []
    seen: dict = {}
    searched: list[str] = []
    verdict: dict = {}

    def gather(found: list[dict]):
        for p in found:
            kept = seen.get(p["id"])
            if kept is None:
                seen[p["id"]] = p
                passages.append(p)
            elif p.get("score", 0.0) > kept.get("score", 0.0):
                kept["score"] = p["score"]
        # Ranked by the best query that found each passage: first-seen order was the plan's query order.
        passages.sort(key=lambda p: p.get("score", 0.0), reverse=True)

    for _ in range(MAX_PASSES):
        for q in queries:
            searched.append(q)
            gather(index.search(q, K))
        verdict = parse(bounded(prompts.get("research-critic"),f"Question: {question}\n\n{numbered(passages)}"))
        if verdict.get("sufficient"):
            break
        if not planned:
            planned = True
            queries = [q for q in parse(bounded(prompts.get("research-plan"), question)).get("queries", [])
                       if isinstance(q, str)][:3] or [question]
        else:
            queries = [q for q in verdict.get("reformulate", []) if isinstance(q, str)][:2] or [question]
    if not verdict.get("sufficient"):
        # The corpus did not answer; one pass over the web (API docs), graded by the same critic.
        gather(web.search(searched[-1]))
        verdict = parse(bounded(prompts.get("research-critic"),f"Question: {question}\n\n{numbered(passages)}"))
    if not verdict.get("sufficient"):
        return ToolResult(True, "Not found. Searched the corpus and the web for: " + "; ".join(searched)
                          + ". Nothing retrieved answers the question; the nearest passages are not an answer.")
    useful = [passages[i - 1] for i in verdict.get("useful", []) if isinstance(i, int) and 1 <= i <= len(passages)] or passages
    useful = with_graph(useful)
    draft = bounded(prompts.get("research-write"),f"Question: {question}\n\n{numbered(useful)}")
    check = parse(bounded(prompts.get("research-check"),f"{numbered(useful)}\n\nDraft:\n{draft}"))
    body = draft + "\n\nSources:\n" + "\n".join(f"[{i}] {p['kind']} {p['source']}" for i, p in enumerate(useful, 1))
    if check and not check.get("grounded", True):
        body += "\n\nNot supported by the passages: " + "; ".join(str(i) for i in check.get("issues", []))
    return ToolResult(True, body)
