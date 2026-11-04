import re

import networkx as nx

from agentic_os_harness.graph import build
from agentic_os_harness.tools.format import ToolResult

MAX_LINES = 50
_graph: nx.DiGraph | None = None
DEF = re.compile(r"\s*def\s+(?:self\.)?(\w+[?!=]?)")


def graph() -> nx.DiGraph:
    global _graph
    if _graph is None:
        _graph = build.load()
    return _graph


def reload():
    global _graph
    _graph = None


def listed(lines: list[str]) -> str:
    body = "\n".join(lines[:MAX_LINES])
    if len(lines) > MAX_LINES:
        body += f"\n({len(lines) - MAX_LINES} more - narrow the query)"
    return body or "(none)"


def graph_query(name: str) -> ToolResult:
    g = graph()
    if name not in g:
        matches = sorted(n for n in g if name.lower() in n.lower())[:MAX_LINES]
        return ToolResult(False, error=f"{name} is not a node" + (f"; similar: {', '.join(matches)}" if matches else ""))
    data = g.nodes[name]
    lines = [f"{name} kind={data.get('kind')} file={data.get('file', '')}:{data.get('line', '')}"]
    lines += [f"  -> {v} ({d['kind']})" for _, v, d in g.out_edges(name, data=True)]
    lines += [f"  <- {u} ({d['kind']})" for u, _, d in g.in_edges(name, data=True)]
    return ToolResult(True, listed(lines))


def context_at(source: str, code_line: str = "") -> str | None:
    """The node a corpus comment sits in, with its edges: the comment says why, the graph says who depends on it."""
    file, _, line = source.rpartition(":")
    if not line.isdigit():
        return None
    try:
        g = graph()
    except OSError:  # no graph built on this machine: the researcher answers from the passages alone
        return None
    placed = [(d["line"], n) for n, d in g.nodes(data=True) if d.get("file") == file and d.get("line")]
    match = DEF.match(code_line)
    if match:
        # A comment above a def explains that def, 0 to 9 lines below the comment's first line in the
        # Clifford corpus (364 of 364 measured): the name is exact where a line heuristic is not.
        named = [n for _, n in placed if n.endswith(("#" + match.group(1), "." + match.group(1)))]
        if named:
            return graph_query(named[0]).content
    inside = [(l, n) for l, n in placed if l <= int(line)]
    return graph_query(max(inside)[1]).content if inside else None


def graph_impact(name: str) -> ToolResult:
    g = graph()
    if name not in g:
        return graph_query(name)
    dependents = build.impact(g, name)
    return ToolResult(True, f"{len(dependents)} dependents of {name}:\n" + listed(dependents))


def graph_schema(table: str) -> ToolResult:
    g = graph()
    node = f"table:{table}"
    if node not in g:
        return ToolResult(False, error=f"no table {table}; tables: " + ", ".join(sorted(n[6:] for n in g if n.startswith("table:"))))
    columns = [f"  {v[len(node) + 1:]} {g.nodes[v].get('type', '')}" for _, v, d in g.out_edges(node, data=True) if d["kind"] == "defines"]
    refs = [f"  -> {v[6:]}" for _, v, d in g.out_edges(node, data=True) if d["kind"] == "references"]
    return ToolResult(True, listed([table] + columns + refs))


def graph_permissions(subject: str = "") -> ToolResult:
    # 113 permissions seeded and listed() shows 50: without the filter the subjects after "pos_session" never appear.
    g = graph()
    lines = [f"{d.get('subject_class')}:{d.get('action')}:{d.get('scope')} {d.get('name')}"
             for n, d in g.nodes(data=True) if d.get("kind") == "permission" and (not subject or d.get("subject_class") == subject)]
    if not lines and subject:
        subjects = sorted({d.get("subject_class") for _, d in g.nodes(data=True) if d.get("kind") == "permission"})
        return ToolResult(False, error=f"no permissions for {subject}; subjects: " + ", ".join(subjects))
    return ToolResult(True, listed(sorted(lines)))
