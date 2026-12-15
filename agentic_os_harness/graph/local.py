import re

import networkx as nx

from agentic_os_harness.graph import build
from agentic_os_harness.tools.format import ToolResult

# No cap: listed() once cut every answer at 50 lines ("narrow the query"), and 24 nodes of the erp graph
# are bigger than that (ProductVariant: 75 dependents). A question that says "all views" needs them all.
_graph: nx.DiGraph | None = None
DEF = re.compile(r"\s*def\s+(?:self\.)?(\w+[?!=]?)")
SIMILAR = 40  # names a missed query suggests


def graph() -> nx.DiGraph:
    global _graph
    if _graph is None:
        _graph = build.load()
    return _graph


def reload():
    global _graph
    _graph = None


def listed(lines: list[str]) -> str:
    return "\n".join(lines) or "(none)"


def located(g: nx.DiGraph, node: str) -> str:
    """`path:line` of a node (`path:line-end` for a method or symbol with a known end), so every neighbour a query
    lists can be read as its own range and cited; empty for a table or column."""
    data = g.nodes[node]
    if not (data.get("file") and data.get("line")):
        return ""
    return f"{data['file']}:{data['line']}" + (f"-{data['end']}" if data.get("end") else "")


def graph_query(name: str) -> ToolResult:
    g = graph()
    if name not in g:
        matches = sorted(n for n in g if name.lower() in n.lower())
        # The neighbours stay uncapped (above); the guesses do not: graph_query("frontend/src") answered 115,441
        # characters of every node under it, twice in one run (case 8 of the 2026-12-02 bench).
        shown = ", ".join(matches[:SIMILAR]) + (f", +{len(matches) - SIMILAR} more" if len(matches) > SIMILAR else "")
        return ToolResult(False, error=f"{name} is not a node" + (f"; similar: {shown}" if matches else ""))
    data = g.nodes[name]
    lines = [f"{name} kind={data.get('kind')} file={located(g, name) or data.get('file', '') + ':'}"]
    # Each neighbour carries its own path:line: the engine surfaces those files the way it surfaces
    # search_repo's, so a node the graph points at is read or dismissed before the step finishes.
    lines += [f"  -> {v} ({d['kind']}) {located(g, v)}".rstrip() for _, v, d in g.out_edges(name, data=True)]
    lines += [f"  <- {u} ({d['kind']}) {located(g, u)}".rstrip() for u, _, d in g.in_edges(name, data=True)]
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
    return ToolResult(True, f"{len(dependents)} dependents of {name}:\n"
                      + listed([f"{d} {located(g, d)}".rstrip() for d in dependents]))


def graph_schema(table: str) -> ToolResult:
    g = graph()
    node = f"table:{table}"
    if node not in g:
        tables = ", ".join(sorted(n[6:] for n in g if n.startswith("table:")))
        return ToolResult(False, error=f"no table {table}; tables: {tables}")
    out = list(g.out_edges(node, data=True))
    columns = [f"  {v[len(node) + 1:]} {g.nodes[v].get('type', '')}" for _, v, d in out if d["kind"] == "defines"]
    refs = [f"  -> {v[6:]}" for _, v, d in out if d["kind"] == "references"]
    # The models and methods on this table: a schema question is usually a "who uses this" question.
    users = sorted({u for _, v, d in out if d["kind"] == "defines"
                    for u, _, e in g.in_edges(v, data=True) if e["kind"] in ("reads", "writes", "validates")})
    used = [f"  {u} {located(g, u)}".rstrip() for u in users]
    backed = [f"  {u} {located(g, u)}".rstrip() for u, _, d in g.in_edges(node, data=True)
              if d["kind"] == "backed_by"]
    lines = [table] + columns + refs
    if backed:
        lines += ["backed by:"] + backed
    if used:
        lines += ["columns read, written or validated by:"] + used
    return ToolResult(True, listed(lines))


def graph_permissions(subject: str = "") -> ToolResult:
    g = graph()
    lines = [f"{d.get('subject_class')}:{d.get('action')}:{d.get('scope')} {d.get('name')}"
             for n, d in g.nodes(data=True)
             if d.get("kind") == "permission" and (not subject or d.get("subject_class") == subject)]
    if not lines and subject:
        subjects = sorted({d.get("subject_class") for _, d in g.nodes(data=True) if d.get("kind") == "permission"})
        return ToolResult(False, error=f"no permissions for {subject}; subjects: " + ", ".join(subjects))
    return ToolResult(True, listed(sorted(lines)))
