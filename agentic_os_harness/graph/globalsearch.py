import json

import networkx as nx

from agentic_os_harness import prompts
from agentic_os_harness.graph import build, local
from agentic_os_harness.tools.format import ToolResult

REPORTS = build.VAR / "communities.json"
CODE_KINDS = ("class", "module", "model", "service", "command", "controller", "job", "mailer", "policy", "method", "scope",
              "ts_symbol")


def communities(graph: nx.DiGraph) -> list[list[str]]:
    code = graph.subgraph(n for n, d in graph.nodes(data=True) if d.get("kind") in CODE_KINDS).to_undirected()
    levels = list(nx.community.louvain_partitions(code, seed=1))
    # The coarsest level that still splits the repo into more than a handful of groups.
    chosen = next((level for level in reversed(levels) if len(level) >= 6), levels[-1])
    return [sorted(c) for c in chosen if len(c) > 1]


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


def reports(llm, graph: nx.DiGraph | None = None, build_missing: bool = False) -> list[dict]:
    if REPORTS.exists():
        return json.loads(REPORTS.read_text())
    # One report per community: measured at 47 LLM calls for this graph, inside a single engine round
    # the budget only inspects between rounds. Built offline instead, the way the corpus index is.
    if not build_missing:
        raise FileNotFoundError(f"{REPORTS} is missing; build it with "
                                "`python -m agentic_os_harness.graph.globalsearch` before asking for an overview")
    graph = graph or local.graph()
    out = []
    for i, members in enumerate(communities(graph)):
        message, _ = llm.chat([{"role": "system", "content": prompts.get("graph-report")},
                               {"role": "user", "content": members_text(graph, members)}], tools=None)
        out.append({"id": i, "size": len(members), "members": members[:20],
                    "report": (message.get("content") or "").strip()})
    REPORTS.write_text(json.dumps(out, indent=1))
    return out


def graph_overview(question: str, llm=None) -> ToolResult:
    if llm is None:
        from agentic_os_harness.engine.loop import backend
        llm = backend()
    body = "\n\n".join(f"community {r['id']} ({r['size']} nodes; e.g. {', '.join(r['members'][:6])}):\n{r['report']}"
                       for r in reports(llm))
    message, _ = llm.chat([{"role": "system", "content": prompts.get("graph-overview")},
                           {"role": "user", "content": f"Question: {question}\n\n{body}"}], tools=None)
    return ToolResult(True, (message.get("content") or "").strip())


def graph_hubs(limit: int = 20) -> ToolResult:
    graph = local.graph()
    code = graph.subgraph(n for n, d in graph.nodes(data=True) if d.get("kind") in CODE_KINDS)
    rank = nx.pagerank(code)
    between = nx.betweenness_centrality(code, k=min(200, code.number_of_nodes()), seed=1)
    top = sorted(code.nodes, key=lambda n: rank[n] + between[n], reverse=True)[:limit]
    return ToolResult(True, "\n".join(f"{n} pagerank={rank[n]:.4f} betweenness={between[n]:.4f}" for n in top))


if __name__ == "__main__":
    from agentic_os_harness import cli
    from agentic_os_harness.engine.loop import backend
    cli.load_env()
    built = reports(backend(), build_missing=True)
    print(f"{len(built)} community reports written to {REPORTS}")
