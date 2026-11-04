import json
import os
import subprocess
from pathlib import Path

import networkx as nx

from agentic_os_harness import layout
from agentic_os_harness.tools.format import ruby_bin

EXTRACT = Path(__file__).resolve().parents[2] / "extract"
VAR = Path(__file__).resolve().parents[2] / "var"
ASSOCIATIONS = ("has_many", "belongs_to", "has_one", "has_and_belongs_to_many")
BASES = {"ApplicationRecord": "model", "ApplicationJob": "job", "ApplicationController": "controller",
         "ApplicationMailer": "mailer", "ApplicationPolicy": "policy",
         # The erp API: every controller inherits from Api::V1::BaseController, and app/commands from ApplicationCommand.
         "Api::V1::BaseController": "controller", "ApplicationCommand": "command"}


def dump(script: str, target: str, root: str) -> list[dict]:
    """Records of one Ruby extractor over target, with files prefixed the way the model names them (api/...)."""
    proc = subprocess.run([ruby_bin(), str(EXTRACT / script), target], cwd=root, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{script} failed: {proc.stderr.strip()}")
    records = [json.loads(line) for line in proc.stdout.splitlines() if line]
    for r in records:
        if "file" in r:
            r["file"] = f"{layout.API_DIR}/{r['file']}"
    return records


def dump_ts(root: str, target: str) -> list[dict]:
    """Records of the TypeScript extractor over target, relative to frontend/."""
    proc = subprocess.run(["node", str(EXTRACT / "ts_dump.mjs"), root, target, f"{layout.FRONTEND_DIR}/"],
                           capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ts_dump.mjs failed: {proc.stderr.strip()[:300]}")
    return [json.loads(line) for line in proc.stdout.splitlines() if line]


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
    if record["kind"] == "module":
        return "module"
    base = record.get("superclass") or ""
    if base in BASES:
        return BASES[base]
    if "/services/" in record["file"]:
        return "service"
    return "class"


def collect(root: str) -> dict:
    """Everything the graph is assembled from, keyed so one file can be re-read alone."""
    by_file: dict[str, list[dict]] = {}
    api, frontend = str(Path(root) / layout.API_DIR), str(Path(root) / layout.FRONTEND_DIR)
    for d in ("app", "lib"):
        if (Path(api) / d).is_dir():
            for r in dump("prism_dump.rb", d, api):
                by_file.setdefault(r["file"], []).append(r)
    # The frontend needs its own typescript (node_modules) to be read; without it the graph is the API alone.
    if (Path(frontend) / "src").is_dir() and (Path(frontend) / "node_modules" / "typescript").is_dir():
        for r in dump_ts(frontend, "src"):
            by_file.setdefault(r["file"], []).append(r)
    return {"files": by_file, "tables": dump("schema_dump.rb", "db/schema.rb", api),
            "permissions": dump("seeds_dump.rb", "db/seeds.rb", api)}


def build(root: str) -> tuple[nx.DiGraph, dict]:
    source = collect(root)
    (VAR / "records.json").parent.mkdir(exist_ok=True)
    (VAR / "records.json").write_text(json.dumps(source))
    return assemble(source)


def refresh(root: str, changed: list[str]) -> nx.DiGraph:
    """Re-read only the changed files, then assemble the whole graph again: a full rebuild (1.4 s
    measured) is mostly Ruby start-up per dump (0.33 s), and assembling from cached records is what
    keeps the incremental result identical to a rebuild when a name stops being unique repo-wide."""
    from agentic_os_harness.graph import local
    cache = VAR / "records.json"
    source = json.loads(cache.read_text()) if cache.exists() else collect(root)
    api, frontend = str(Path(root) / layout.API_DIR), str(Path(root) / layout.FRONTEND_DIR)
    for path in changed:
        if path == f"{layout.API_DIR}/db/schema.rb":
            source["tables"] = dump("schema_dump.rb", "db/schema.rb", api)
        elif path == f"{layout.API_DIR}/db/seeds.rb":
            source["permissions"] = dump("seeds_dump.rb", "db/seeds.rb", api)
        elif not (Path(root) / path).is_file():
            source["files"].pop(path, None)
        elif layout.in_frontend(path):
            source["files"][path] = dump_ts(frontend, layout.frontend_relative(path))
        else:
            source["files"][path] = dump("prism_dump.rb", layout.api_relative(path), api)
    (VAR / "records.json").write_text(json.dumps(source))
    graph, manifest = assemble(source)
    save(graph, manifest)
    local.reload()
    return graph


def assemble(source: dict) -> tuple[nx.DiGraph, dict]:
    graph = nx.DiGraph()
    manifest: dict[str, list[str]] = {}
    records = [r for path in sorted(source["files"]) for r in source["files"][path]]
    tables = source["tables"]
    permissions = source["permissions"]

    def add(node_id, **attrs):
        graph.add_node(node_id, **attrs)
        manifest.setdefault(attrs.get("file", ""), []).append(node_id)

    schema, seeds = f"{layout.API_DIR}/db/schema.rb", f"{layout.API_DIR}/db/seeds.rb"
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

    for r in records:
        if r["kind"] in ("class", "module"):
            add(r["name"], kind=kind_of(r), file=r["file"], line=r["line"])
        elif r["kind"] == "method":
            add(r["name"], kind="method", file=r["file"], line=r["line"])
            graph.add_edge(r["owner"], r["name"], kind="defines")
        elif r["kind"] == "file" and layout.in_frontend(r["file"]):
            # A TS module is a node of its own: imports are file-to-file, and its symbols hang off it.
            add(r["file"], kind="ts_file", file=r["file"], line=1)
        elif r["kind"] == "ts_symbol":
            add(r["name"], kind="ts_symbol", file=r["file"], line=r["line"], exported=r["exported"])
            graph.add_edge(r["file"], r["name"], kind="defines")
    unresolved = []
    by_name: dict[str, list[str]] = {}
    for node, data in graph.nodes(data=True):
        if data.get("kind") in ("method", "scope", "enum", "delegate", "ts_symbol"):
            by_name.setdefault(node.split("#")[-1].split(".")[-1], []).append(node)
    for r in records:
        if r["kind"] == "class" and r.get("superclass"):
            graph.add_edge(r["name"], r["superclass"], kind="inherits")
            if r["superclass"] == "ApplicationRecord" and f"table:{table_name(r['name'])}" in graph:
                graph.add_edge(r["name"], f"table:{table_name(r['name'])}", kind="backed_by")
        elif r["kind"] == "dsl":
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
            elif call in ("validates", "validate"):
                for name in [a for a in args if isinstance(a, str)]:
                    column = f"column:{table_name(owner)}.{name}"
                    if column in graph:
                        graph.add_edge(owner, column, kind="validates")
        elif r["kind"] == "import":
            graph.add_edge(r["from"], r["to"], kind="imports")
        elif r["kind"] == "call":
            owner = r["from"].split("#")[0].split(".")[0]
            candidates = []
            if r.get("receiver") or r.get("bare"):
                base = r.get("receiver") or owner
                candidates = [c for c in (f"{base}#{r['name']}", f"{base}.{r['name']}") if c in graph]
            # @quota.charge! or a TS member call: the receiver's class is not static, so a name defined once in
            # the repo resolves it; for TS the receiver itself (ApiService.fetchDataWithAxios) is that name.
            if not candidates and (layout.in_frontend(r["from"]) or not (r.get("receiver") or r.get("bare"))):
                for key in (r["name"], r.get("receiver")):
                    if key and len(by_name.get(key, [])) == 1:
                        candidates = by_name[key]
                        break
            if candidates and candidates[0] != r["from"]:
                graph.add_edge(r["from"], candidates[0], kind="calls")
    # Superclasses and mixins outside the repo (ActiveRecord::Base, RubyLLM::...) arrive only as edge ends.
    for node, data in graph.nodes(data=True):
        data.setdefault("kind", "external")
    graph.graph["unresolved"] = unresolved
    return graph, manifest


def save(graph: nx.DiGraph, manifest: dict):
    VAR.mkdir(exist_ok=True)
    (VAR / "graph.json").write_text(json.dumps(nx.node_link_data(graph, edges="edges")))
    (VAR / "manifest.json").write_text(json.dumps(manifest))


USAGE_EDGES = ("calls", "inherits", "includes", "has_many", "belongs_to", "has_one", "delegates", "imports")


def impact(graph: nx.DiGraph, node: str) -> list[str]:
    """Who depends on node through usage edges; structural edges (defines, scopes, backed_by) are not dependence."""
    usage = graph.edge_subgraph(e for e in graph.edges if graph.edges[e]["kind"] in USAGE_EDGES)
    return sorted(nx.ancestors(usage, node)) if node in usage else []


def load() -> nx.DiGraph:
    return nx.node_link_graph(json.loads((VAR / "graph.json").read_text()), edges="edges")


if __name__ == "__main__":
    from agentic_os_harness import cli
    cli.load_env()
    graph, manifest = build(os.environ["ERP_ROOT"])
    save(graph, manifest)
    kinds = {}
    for _, data in graph.nodes(data=True):
        kinds[data["kind"]] = kinds.get(data["kind"], 0) + 1
    edges = {}
    for _, _, data in graph.edges(data=True):
        edges[data["kind"]] = edges.get(data["kind"], 0) + 1
    print("nodes:", kinds)
    print("edges:", edges)
    print("files in manifest:", len([f for f in manifest if f.endswith((".rb", ".ts", ".tsx"))]))
    print("unresolved associations:", graph.graph["unresolved"])
