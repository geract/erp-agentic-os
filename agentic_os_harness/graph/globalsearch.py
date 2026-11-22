import hashlib
import json
import sys

import networkx as nx

from agentic_os_harness import prompts
from agentic_os_harness.graph import build, local
from agentic_os_harness.research import index
from agentic_os_harness.tools.format import ToolResult

REPORTS = build.VAR / "communities.json"
# All 93 reports were 39,232 tokens and $0.350 of trace 619dbe42 for an eight-sentence answer; a question
# touches a handful of communities, found by the same embedder recall uses.
OVERVIEW_K = 24
# What is not code in the graph: what a schema, a seed file or an import brought in. Everything else is, whatever a
# toolchain calls it (a Rails model, a TS symbol).
NOT_CODE = ("table", "column", "permission", "external", "ts_file", "file", "enum", "delegate")


def communities(graph: nx.DiGraph) -> list[list[str]]:
    code = graph.subgraph(n for n, d in graph.nodes(data=True) if d.get("kind") not in NOT_CODE).to_undirected()
    levels = list(nx.community.louvain_partitions(code, seed=1))
    # The coarsest level that still splits the repo into more than a handful of groups.
    chosen = next((level for level in reversed(levels) if len(level) >= 6), levels[-1])
    return [sorted(c) for c in chosen if len(c) > 1]


def membership(groups: list[list[str]]) -> str:
    """One hash for the whole partition: only read back from reports written before members_hash existed."""
    return hashlib.sha1("\n".join(",".join(g) for g in groups).encode()).hexdigest()[:12]


def members_hash(members: list[str]) -> str:
    """Who sits in one community: its report ages only when that set changes, not when any other does."""
    return hashlib.sha1(",".join(members).encode()).hexdigest()[:12]


def members_text(graph: nx.DiGraph, members: list[str]) -> str:
    lines = []
    for m in members[:80]:
        d = graph.nodes[m]
        edges = ", ".join(f"{v}({e['kind']})" for _, v, e in graph.out_edges(m, data=True)
                          if e["kind"] in ("backed_by", "offers", "has_many", "belongs_to", "inherits", "includes"))
        lines.append(f"{m} [{d.get('kind')}] {d.get('file', '')}" + (f" -> {edges}" if edges else ""))
    if len(members) > 80:
        lines.append(f"... {len(members) - 80} more")
    return "\n".join(lines)


def saved_reports() -> list[dict] | None:
    return json.loads(REPORTS.read_text()) if REPORTS.exists() else None


def kept_reports(saved: list[dict], groups: list[list[str]]) -> dict[str, dict]:
    """The saved reports still describing a current community, by members_hash. A file written before
    members_hash existed is adopted whole when its partition stamp still matches, so it costs no rebuild."""
    kept = {r["members_hash"]: r for r in saved if r.get("members_hash")}
    if not kept and len(saved) == len(groups) and saved[0].get("membership") == membership(groups):
        kept = {members_hash(g): {**r, "members_hash": members_hash(g)} for r, g in zip(saved, groups, strict=True)}
    return kept


def stale_reports(graph: nx.DiGraph | None = None) -> bool:
    """True when some community of the current graph has no saved report (or there are none)."""
    saved = saved_reports()
    if not saved:
        return True
    groups = communities(graph if graph is not None else local.graph())
    kept = kept_reports(saved, groups)
    return any(members_hash(g) not in kept for g in groups)


def reports(llm, graph: nx.DiGraph | None = None, build_missing: bool = False, force: bool = False) -> list[dict]:
    saved = saved_reports()
    if saved and not force and not build_missing:
        return saved
    # One report per community: measured at 47 LLM calls for this graph, inside a single engine round
    # the budget only inspects between rounds. Built offline instead, the way the corpus index is.
    if not build_missing and not force:
        raise FileNotFoundError(f"{REPORTS} is missing; build it with "
                                "`python -m agentic_os_harness.graph.globalsearch` before asking for an overview")
    graph = graph if graph is not None else local.graph()
    groups = communities(graph)
    # Only the communities whose members changed are summarised again: a full rewrite was 93 calls,
    # $2.18 on opus and $1.09 on sonnet (2026-10-29, 2026-11-04), for a partition that mostly stood.
    kept = {} if force else kept_reports(saved or [], groups)
    out = []
    for i, members in enumerate(groups):
        digest = members_hash(members)
        if digest in kept:
            out.append({**kept[digest], "id": i})
            continue
        message, _ = llm.chat([{"role": "system", "content": prompts.get("graph-report")},
                               {"role": "user", "content": members_text(graph, members)}], tools=None)
        out.append({"id": i, "size": len(members), "members": members[:20], "members_hash": digest,
                    "report": (message.get("content") or "").strip()})
    REPORTS.write_text(json.dumps(out, indent=1))
    return out


def nearest(question: str, found: list[dict]) -> list[dict]:
    if len(found) <= OVERVIEW_K:
        return found
    texts = [f"{' '.join(r.get('members') or [])}\n{r.get('report', '')}" for r in found]
    asked, *vectors = index.embed([question, *texts])

    def cosine(a, b) -> float:
        norm = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
        return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0
    ranked = sorted(zip(vectors, found, strict=True), key=lambda pair: -cosine(asked, pair[0]))
    return [r for _, r in ranked[:OVERVIEW_K]]


def graph_overview(question: str, llm=None) -> ToolResult:
    if llm is None:
        from agentic_os_harness.engine.backends import backend
        llm = backend()
    found = nearest(question, reports(llm))
    body = "\n\n".join(f"community {r['id']} ({r['size']} nodes; e.g. {', '.join(r['members'][:6])}):\n{r['report']}"
                       for r in found)
    message, _ = llm.chat([{"role": "system", "content": prompts.get("graph-overview")},
                           {"role": "user", "content": f"Question: {question}\n\n{body}"}], tools=None)
    answer = (message.get("content") or "").strip()
    if stale_reports():
        # Said, not hidden: the answer is from an older partition of the code, and graph_query is current.
        answer += ("\n\n(The community reports predate the current graph: confirm what matters with "
                   "graph_query and read_file, or rebuild them offline with "
                   "`python -m agentic_os_harness.graph.globalsearch`.)")
    return ToolResult(True, answer)


def graph_hubs(limit: int = 20) -> ToolResult:
    graph = local.graph()
    code = graph.subgraph(n for n, d in graph.nodes(data=True) if d.get("kind") not in NOT_CODE)
    rank = nx.pagerank(code)
    between = nx.betweenness_centrality(code, k=min(200, code.number_of_nodes()), seed=1)
    top = sorted(code.nodes, key=lambda n: rank[n] + between[n], reverse=True)[:limit]
    return ToolResult(True, "\n".join(
        f"{n} pagerank={rank[n]:.4f} betweenness={between[n]:.4f} {local.located(graph, n)}".rstrip() for n in top))


if __name__ == "__main__":
    from agentic_os_harness import cli
    from agentic_os_harness.engine.backends import backend
    cli.load_env()
    import os
    force = "--force" in sys.argv
    if not force and not stale_reports():
        print(f"{REPORTS} is current (same community membership); pass --force to rewrite it")
        sys.exit(0)
    # Four-sentence summaries: the light model writes them at a fraction of the main one's price.
    light = os.environ.get("AGENT_MODEL_LIGHT")
    before = {r.get("members_hash") for r in saved_reports() or []}
    built = reports(backend(light, effort="high") if light else backend(), build_missing=True, force=force)
    written = len(built) if force else sum(1 for r in built if r["members_hash"] not in before)
    print(f"{len(built)} community reports in {REPORTS}: {written} written, {len(built) - written} reused")
