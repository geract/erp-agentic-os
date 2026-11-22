import json
from pathlib import Path

import networkx as nx

from agentic_os_harness import layout

VAR = layout.state()  # the project's own directory under var/: two profiles never share a graph
ASSOCIATIONS = ("has_many", "belongs_to", "has_one", "has_and_belongs_to_many")
# before_validation :calculate_prices is a call the class makes on every save; without the edge the
# method had 0 callers (ProductVariant#calculate_prices, ProductVariant#tax_breakdown on 2026-11-04).
CALLBACKS = ("before_validation", "after_validation", "before_save", "after_save", "before_create", "after_create",
             "before_update", "after_update", "before_destroy", "after_destroy", "after_commit", "after_rollback",
             "after_initialize", "after_find", "around_save", "around_create", "around_update")
# Files on disk that are graphed: a change to any of them after the last build leaves the graph describing
# an older tree (96 files on 2026-11-04, the graph from Oct 28). Above this many, a full build is cheaper
# than one Ruby start-up per file.
FULL_BUILD_OVER = 20


def singular_class(name: str) -> str:
    # belongs_to :user / has_many :token_consumptions -> User / TokenConsumption; the naive
    # rules cover this repo (checked at build time: unresolved targets are reported).
    word = name
    if word.endswith("ies"):
        word = word[:-3] + "y"
    elif word.endswith(("sses", "xes", "ches", "shes")):
        # branches -> branch, addresses -> address; a bare "ses" rule turned warehouses into Warehous.
        word = word[:-2]
    elif word.endswith("s"):
        word = word[:-1]
    return "".join(part.capitalize() for part in word.split("_"))


def table_name(class_name: str) -> str:
    base = class_name.rsplit("::", 1)[-1]
    snake = "".join("_" + c.lower() if c.isupper() else c for c in base).lstrip("_")
    if snake.endswith("y") and snake[-2] not in "aeiou":
        return snake[:-1] + "ies"
    if snake.endswith(("s", "x", "ch", "sh")):
        return snake + "es"
    return snake + "s"


def kind_of(record: dict) -> str:
    """What a class is, as its toolchain's conventions name it (a Rails model, controller, service); else a class."""
    if record["kind"] == "module":
        return "module"
    named = layout.hook(record["file"], "kind_of")
    return named(record) if named else "class"


def modular(name: str) -> bool:
    """Whether a path or a node name belongs to a toolchain whose files are nodes of their own (TypeScript: imports are
    file-to-file, a symbol is <file>#<Name>). A Ruby node is named by its constant and belongs to none."""
    found = layout.component_of(name)
    return found is not None and getattr(layout.adapter(found), "FILE_KIND", None) is not None


def collect(root: str) -> dict:
    """Everything the graph is assembled from, keyed so one file can be re-read alone: each component's code as its
    toolchain's extractor reads it, and what the toolchain adds beside the code (Rails: the schema's tables, the seeded
    permissions). A component whose toolchain has no extractor adds nothing: its files are found by search alone."""
    source: dict = {"files": {}, "tables": [], "permissions": []}
    for component in layout.components():
        tool = layout.adapter(component)
        if not hasattr(tool, "extract") or not getattr(tool, "extractable", lambda c, r: True)(component, root):
            continue
        for d in component.source:
            if (Path(root) / component.path / d).is_dir():
                for r in tool.extract(component, root, d):
                    source["files"].setdefault(r["file"], []).append(r)
        source.update(tool.extract_extras(component, root) if hasattr(tool, "extract_extras") else {})
    return source


def build(root: str) -> tuple[nx.DiGraph, dict]:
    source = collect(root)
    (VAR / "records.json").parent.mkdir(exist_ok=True)
    (VAR / "records.json").write_text(json.dumps(source))
    return assemble(source)


def graphed_files(root: str) -> list[str]:
    """Every file on disk the graph is built from, named the way the model names them."""
    base = Path(root)
    out = []
    for component in layout.components():
        tool = layout.adapter(component)
        if not hasattr(tool, "extract"):
            continue
        out += [component.under(extra) for extra in extras(component)]
        if getattr(tool, "extractable", lambda c, r: True)(component, root):
            for d in component.source:
                out += [str(p.relative_to(base)) for p in sorted((base / component.path / d).rglob("*"))
                        if p.suffix in component.suffixes]
    return [p for p in out if (base / p).is_file()]


def extras(component: layout.Component) -> list[str]:
    """The files of a component the graph reads besides its code: the Rails schema and the seeded permissions."""
    return [component.options[key] for key in ("schema", "permissions") if component.options.get(key)]


def is_graphed(path: str) -> bool:
    """Whether the graph is built from this file: a write anywhere else leaves it as it was."""
    component = layout.component_of(path)
    if component is None or not hasattr(layout.adapter(component), "extract"):
        return False  # no component's file, or one whose toolchain has no extractor: nothing of it is in the graph
    inner = component.inside(path)
    return inner in extras(component) or (path.endswith(component.suffixes)
                                          and any(inner.startswith(d + "/") for d in component.source))


def stale(root: str) -> list[str]:
    """The graphed files changed, added or deleted since the graph was saved. Everything when there is no graph."""
    saved = VAR / "graph.json"
    manifest = VAR / "manifest.json"
    if not saved.exists() or not manifest.exists():
        return graphed_files(root)
    since = saved.stat().st_mtime
    on_disk = graphed_files(root)
    known = {f for f in json.loads(manifest.read_text()) if f.endswith(layout.suffixes())}
    changed = [p for p in on_disk if (Path(root) / p).stat().st_mtime > since or p not in known]
    deleted = sorted(known - set(on_disk))
    return changed + deleted


def refresh_stale(root: str) -> list[str]:
    """Bring var/graph.json up to the tree before a run reads it; the paths refreshed, or [] when it was current."""
    from agentic_os_harness.graph import local
    changed = stale(root)
    if not changed:
        return []
    if len(changed) > FULL_BUILD_OVER:
        graph, manifest = build(root)
        save(graph, manifest)
        local.reload()
    else:
        refresh(root, changed)
    return changed


def refresh(root: str, changed: list[str]) -> nx.DiGraph:
    """Re-read only the changed files, then assemble the whole graph again: a full rebuild (1.4 s
    measured) is mostly Ruby start-up per dump (0.33 s), and assembling from cached records is what
    keeps the incremental result identical to a rebuild when a name stops being unique repo-wide."""
    from agentic_os_harness.graph import local
    cache = VAR / "records.json"
    source = json.loads(cache.read_text()) if cache.exists() else collect(root)
    for path in changed:
        component = layout.component_of(path)
        tool = layout.adapter(component) if component else None
        if component is not None and component.inside(path) in extras(component):
            source.update(tool.extract_extras(component, root))  # the schema or the seeds: what they add, read again
        elif not (Path(root) / path).is_file():
            source["files"].pop(path, None)
        elif tool is not None and hasattr(tool, "extract"):
            source["files"][path] = tool.extract(component, root, component.inside(path))
    (VAR / "records.json").write_text(json.dumps(source))
    graph, manifest = assemble(source)
    save(graph, manifest)
    local.reload()
    return graph


def assemble(source: dict) -> tuple[nx.DiGraph, dict]:
    """The graph and its manifest (the nodes each file gave) from what collect() read: the schema's nodes, then every
    definition of the code, then the edges between them, record by record in the order the files were read."""
    graph = nx.DiGraph()
    manifest: dict[str, list[str]] = {}
    records = [r for path in sorted(source["files"]) for r in source["files"][path]]

    def add(node_id, **attrs):
        graph.add_node(node_id, **attrs)
        manifest.setdefault(attrs.get("file", ""), []).append(node_id)

    _add_schema(graph, manifest, add, source)
    for r in records:
        _add_definition(graph, add, r)
    by_name = _names(graph)
    unresolved = []
    for r in records:
        if r["kind"] == "class" and r.get("superclass"):
            graph.add_edge(r["name"], r["superclass"], kind="inherits")
            if r["superclass"] == "ApplicationRecord" and f"table:{table_name(r['name'])}" in graph:
                graph.add_edge(r["name"], f"table:{table_name(r['name'])}", kind="backed_by")
        elif r["kind"] == "dsl":
            _add_dsl(graph, add, r, unresolved)
        elif r["kind"] == "import":
            graph.add_edge(r["from"], r["to"], kind="imports")
        elif r["kind"] == "call":
            _add_call(graph, r, by_name)
    # Superclasses and mixins outside the repo (ActiveRecord::Base, RubyLLM::...) arrive only as edge ends.
    for _node, data in graph.nodes(data=True):
        data.setdefault("kind", "external")
    graph.graph["unresolved"] = unresolved
    return graph, manifest


def _add_schema(graph: nx.DiGraph, manifest: dict, add, source: dict):
    """The tables, their columns and foreign keys, and the seeded permissions; and every file read into the manifest."""
    tables = source.get("tables") or []
    permissions = source.get("permissions") or []
    # The files the tables and the permissions were read from: the Rails component's, where the profile has one.
    rails = next((c for c in layout.components() if c.options.get("schema") or c.options.get("permissions")), None)
    schema = rails.under(rails.options["schema"]) if rails and rails.options.get("schema") else ""
    seeds = rails.under(rails.options["permissions"]) if rails and rails.options.get("permissions") else ""
    # Every file read is in the manifest, nodes or not: stale() otherwise re-dumps a seeds.rb without
    # permissions, or a Ruby file without classes, before every run.
    for path in filter(None, (schema, seeds, *source["files"])):
        manifest.setdefault(path, [])
    for r in tables:
        if r["kind"] == "table":
            add(f"table:{r['name']}", kind="table", file=schema)
        elif r["kind"] == "column":
            add(f"column:{r['table']}.{r['name']}", kind="column", type=r["type"], file=schema)
            graph.add_edge(f"table:{r['table']}", f"column:{r['table']}.{r['name']}", kind="defines")
    for r in tables:
        if r["kind"] == "fk":
            graph.add_edge(f"table:{r['from']}", f"table:{r['to']}", kind="references")
    for r in permissions:
        add(f"permission:{r['subject_class']}:{r['action']}:{r['scope']}", kind="permission", file=seeds,
            subject_class=r.get("subject_class"), action=r.get("action"), scope=r.get("scope"), name=r.get("name"))


def _add_definition(graph: nx.DiGraph, add, r: dict):
    """The node a record defines: a class or module, a method under its owner, a TypeScript file and its symbols."""
    if r["kind"] in ("class", "module"):
        add(r["name"], kind=kind_of(r), file=r["file"], line=r["line"])
    elif r["kind"] == "method":
        # The last line too: a dependent the graph lists is then read as its own range, not as its whole file
        # (the cited defs were 29% of the lines question runs read whole, measured over 715 reads on 2026-11-08).
        add(r["name"], kind="method", file=r["file"], line=r["line"], **span(r))
        graph.add_edge(r["owner"], r["name"], kind="defines")
    elif r["kind"] == "file" and modular(r["file"]):
        # A TS module is a node of its own: imports are file-to-file, and its symbols hang off it.
        add(r["file"], kind=layout.hook(r["file"], "FILE_KIND"), file=r["file"], line=1)
    elif r["kind"] == "ts_symbol":
        add(r["name"], kind="ts_symbol", file=r["file"], line=r["line"], exported=r["exported"], **span(r))
        graph.add_edge(r["file"], r["name"], kind="defines")


def _names(graph: nx.DiGraph) -> dict[bool, dict[str, list[str]]]:
    """The nodes a bare name may mean, per language (True: the toolchains whose files are nodes of their own)."""
    # One name index per language: with a single one, every Ruby `.map` on a dynamic receiver resolved
    # to frontend/src/components/ui/utils/mapCloneElement.ts#map (67 edges on 2026-11-04).
    by_name: dict[bool, dict[str, list[str]]] = {True: {}, False: {}}
    for node, data in graph.nodes(data=True):
        if data.get("kind") in ("method", "scope", "enum", "delegate", "ts_symbol"):
            by_name[modular(data.get("file", ""))].setdefault(node.split("#")[-1].split(".")[-1], []).append(node)
    return by_name


def _add_dsl(graph: nx.DiGraph, add, r: dict, unresolved: list):
    """What a class-level call says of its class: a mixin, an association, a scope, an enum, a delegate, a validation,
    a callback."""
    owner, call, args, options = r["owner"], r["call"], r["args"], r["options"]
    first = args[0] if args and isinstance(args[0], str) else None
    if call in ("include", "extend") and first:
        graph.add_edge(owner, first, kind="includes")
    elif call in ASSOCIATIONS and first:
        target = options.get("class_name") or singular_class(first)
        if target in graph:
            graph.add_edge(owner, target, kind=call)
            if options.get("dependent") in ("destroy", "delete_all", "destroy_async"):
                graph.add_edge(owner, target, kind="cascades_to")
        else:
            unresolved.append([owner, call, first])  # a list: the saved graph must equal the fresh one
    elif call == "scope" and first:
        add(f"{owner}#{first}", kind="scope", file=r["file"], line=r["line"])
        graph.add_edge(owner, f"{owner}#{first}", kind="scopes")
    elif call == "enum" and (first or options):
        name = first or next(iter(options))
        add(f"{owner}#{name}", kind="enum", file=r["file"], line=r["line"])
        graph.add_edge(owner, f"{owner}#{name}", kind="enum")
    elif call == "delegate":
        for name in [a for a in args if isinstance(a, str)]:
            add(f"{owner}#{name}", kind="delegate", file=r["file"], line=r["line"], to=options.get("to"))
            graph.add_edge(owner, f"{owner}#{name}", kind="delegates")
    else:
        _add_hooks(graph, owner, call, args, options)


def _add_hooks(graph: nx.DiGraph, owner: str, call: str, args: list, options: dict):
    """The edges of a validation (to the column, or to the method it names) and of a callback (to the methods it runs)."""
    if call in ("validates", "validate"):
        for name in [a for a in args if isinstance(a, str)]:
            column = f"column:{table_name(owner)}.{name}"
            if column in graph:
                graph.add_edge(owner, column, kind="validates")
            elif call == "validate" and f"{owner}#{name}" in graph:
                graph.add_edge(owner, f"{owner}#{name}", kind="calls")  # validate :a_method
    elif call in CALLBACKS:
        # The method named, plus the ones its if:/unless: options name.
        for name in [a for a in args if isinstance(a, str)] + [options[k] for k in ("if", "unless")
                                                               if isinstance(options.get(k), str)]:
            if f"{owner}#{name}" in graph:
                graph.add_edge(owner, f"{owner}#{name}", kind="calls")


def _add_call(graph: nx.DiGraph, r: dict, by_name: dict):
    """The edge of one call: to the method it resolves to, else to the column a bare attribute of a model reads or writes."""
    owner = r["from"].split("#")[0].split(".")[0]
    frontend = modular(r["from"])
    names = by_name[frontend]
    candidates = []
    if r.get("receiver") or r.get("bare"):
        base = r.get("receiver") or owner
        candidates = [c for c in (f"{base}#{r['name']}", f"{base}.{r['name']}") if c in graph]
    # @quota.charge! or a TS member call: the receiver's class is not static, so a name defined once in
    # the repo resolves it; for TS the receiver itself (ApiService.fetchDataWithAxios) is that name.
    if not candidates and (frontend or not (r.get("receiver") or r.get("bare"))):
        for key in (r["name"], r.get("receiver")):
            if key and len(names.get(key, [])) == 1:
                candidates = names[key]
                break
    if candidates and candidates[0] != r["from"]:
        graph.add_edge(r["from"], candidates[0], kind="calls")
    elif not candidates and r.get("bare") and not frontend:
        # A bare `price_cents`, `price` (money-rails reader of price_cents) or `price=` inside a model
        # method is the column: which methods read or write a column was not in the graph before.
        column = column_of(graph, owner, r["name"])
        # A method that both reads and writes a column is a writer: the stronger dependence stays.
        if column and not (graph.has_edge(r["from"], column) and graph.edges[r["from"], column]["kind"] == "writes"):
            graph.add_edge(r["from"], column, kind="writes" if r["name"].endswith("=") else "reads")


def span(record: dict) -> dict:
    """The `end` attribute of a node whose record carries end_line; records dumped before 2026-11-08 carry none."""
    return {"end": record["end_line"]} if record.get("end_line") else {}


def column_of(graph: nx.DiGraph, owner: str, name: str) -> str | None:
    """The column node a bare attribute call on owner's table names, if the class is backed by a table."""
    backed = [v for _, v, d in graph.out_edges(owner, data=True) if d["kind"] == "backed_by"] if owner in graph else []
    if not backed:
        return None
    table = backed[0][len("table:"):]
    attribute = name.rstrip("=")
    for column in (f"column:{table}.{attribute}", f"column:{table}.{attribute}_cents"):
        if column in graph:
            return column
    return None


def save(graph: nx.DiGraph, manifest: dict):
    VAR.mkdir(exist_ok=True)
    (VAR / "graph.json").write_text(json.dumps(nx.node_link_data(graph, edges="edges")))
    (VAR / "manifest.json").write_text(json.dumps(manifest))


CODE_EDGES = ("calls", "inherits", "includes", "delegates", "imports", "reads", "writes")
ASSOCIATION_EDGES = ("has_many", "belongs_to", "has_one", "has_and_belongs_to_many")
USAGE_EDGES = CODE_EDGES + ASSOCIATION_EDGES


def impact(graph: nx.DiGraph, node: str) -> list[str]:
    """Who depends on node: transitively through code edges (calls, inherits, includes, delegates, imports, a
    column's reads and writes), plus the models associated (has_many, belongs_to, has_one) to the node or to any
    of those dependents, as a last hop. Walking on from an association made every model a dependent of every
    other (TenantScoped belongs_to Organization, Organization's methods call Product, Product has_many
    ProductVariant: 75 dependents for ProductVariant, Invoice and ServiceOrder alike, 79 for a price column).
    Structural edges (defines, scopes, backed_by) are not dependence."""
    code = graph.edge_subgraph(e for e in graph.edges if graph.edges[e]["kind"] in CODE_EDGES)
    found = set(nx.ancestors(code, node)) if node in code else set()
    found |= {u for n in found | {node} for u, _, d in graph.in_edges(n, data=True) if d["kind"] in ASSOCIATION_EDGES}
    found.discard(node)
    return sorted(found)


def load() -> nx.DiGraph:
    return nx.node_link_graph(json.loads((VAR / "graph.json").read_text()), edges="edges")


if __name__ == "__main__":
    from agentic_os_harness import cli
    cli.load_env()
    graph, manifest = build(layout.raw_root())
    save(graph, manifest)
    kinds = {}
    for _, data in graph.nodes(data=True):
        kinds[data["kind"]] = kinds.get(data["kind"], 0) + 1
    edges = {}
    for _, _, data in graph.edges(data=True):
        edges[data["kind"]] = edges.get(data["kind"], 0) + 1
    print("nodes:", kinds)
    print("edges:", edges)
    print("files in manifest:", len([f for f in manifest if f.endswith(layout.suffixes())]))
    print("unresolved associations:", graph.graph["unresolved"])
