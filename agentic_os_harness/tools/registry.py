import os

from openinference.instrumentation import get_tool_attributes
from opentelemetry.trace import Status, StatusCode

from agentic_os_harness import telemetry
from agentic_os_harness.graph import globalsearch
from agentic_os_harness.graph import local as graph_tools
from agentic_os_harness.research import agent as researcher
from agentic_os_harness.tools import files, git, node, ruby
from agentic_os_harness.tools.format import ToolResult

SPECS = {
    "read_file": {
        "fn": files.read_file,
        "description": "Read a repository file: whole when it has 200 lines or fewer, otherwise 100 numbered lines "
                       "from start_line.",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "start_line": {"type": "integer"}},
                       "required": ["path"]},
        "steps": {"locate", "diagnose", "fix", "verify", "impact", "delete", "review"},
    },
    "git_status": {
        "fn": git.git_status,
        "description": "The changed and untracked files of the working tree (git status --short) and the size "
                       "of each change (git diff --stat).",
        "parameters": {"type": "object", "properties": {}},
        "steps": {"review"},
    },
    "git_diff": {
        "fn": git.git_diff,
        "description": "The diff of one changed file against the last commit; a new file is shown whole.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        "steps": {"review"},
    },
    "git_commit": {
        "fn": git.git_commit,
        "description": "Stage and commit only the named files with the message, on the current branch. "
                       "Nothing else is staged and nothing is pushed.",
        "parameters": {"type": "object",
                       "properties": {"message": {"type": "string"},
                                      "paths": {"type": "array", "items": {"type": "string"}}},
                       "required": ["message", "paths"]},
        "steps": {"commit"},
    },
    "edit_file": {
        "fn": files.edit_file,
        "description": "Replace one exact occurrence of old with new in a repository file. old must match "
                       "the file text exactly once, without line numbers. Ruby that does not parse is rejected.",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "old": {"type": "string"},
                                      "new": {"type": "string"}},
                       "required": ["path", "old", "new"]},
        "steps": {"fix", "verify"},
    },
    "write_file": {
        "fn": files.write_file,
        "description": "Create a new repository file. Existing files are changed with edit_file. Ruby that does not parse is rejected.",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "content": {"type": "string"}},
                       "required": ["path", "content"]},
        "steps": {"fix"},
    },
    "list_files": {
        "fn": files.list_files,
        "description": "List the entries of a repository directory.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        "steps": {"locate", "diagnose"},
    },
    "search_repo": {
        "fn": files.search_repo,
        "description": "List repository files containing the pattern (extended regex, as grep -E) - "
                       "each file once, not every match.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}},
                       "required": ["pattern"]},
        "steps": {"locate", "diagnose", "fix", "verify"},
    },
    "run_tests": {
        "fn": ruby.run_tests,
        "description": "Run the Rails API's Minitest suite (api/) and report the summary. Without paths the whole "
                       "suite runs; with paths only those files run. Pass paths that list_files or search_repo showed, "
                       "never guessed ones: tests live in api/test/models, api/test/requests, api/test/services, "
                       "api/test/integration and api/test/channels, and api/test/controllers is empty. verify needs the "
                       "whole suite.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"reproduce", "verify"},
    },
    "run_vitest": {
        "fn": node.run_vitest,
        "description": "Run the frontend's vitest suite (frontend/) and report the summary. Without paths the whole "
                       "suite runs; with paths only those files run. verify needs the whole suite.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"reproduce", "verify"},
    },
    "run_tsc": {
        "fn": node.run_tsc,
        "description": "Type-check the frontend with tsc --noEmit and report the errors in the given files. The project "
                       "has pre-existing type errors elsewhere: the bar is no error in the files you wrote.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"verify"},
    },
    "run_eslint": {
        "fn": node.run_eslint,
        "description": "Run eslint on the given frontend files.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"verify"},
    },
    "run_rubocop": {
        "fn": ruby.run_rubocop,
        "description": "Run rubocop on the Rails API (api/), optionally on specific files.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"verify"},
    },
    "graph_query": {
        "fn": graph_tools.graph_query,
        "description": "Show a code graph node (class, Owner#method, table:name, permission:subject:action:scope, "
                       "frontend/src/x.ts or frontend/src/x.ts#Symbol) with its edges in and out.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        "steps": {"locate", "diagnose", "impact"},
    },
    "graph_impact": {
        "fn": graph_tools.graph_impact,
        "description": "List everything that depends on a node (callers, subclasses, includers, associations, importers), "
                       "transitively.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        "steps": {"locate", "diagnose", "impact"},
    },
    "graph_schema": {
        "fn": graph_tools.graph_schema,
        "description": "Columns and foreign keys of a database table.",
        "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]},
        "steps": {"locate", "diagnose", "impact"},
    },
    "graph_permissions": {
        "fn": graph_tools.graph_permissions,
        "description": "The permissions seeded in api/db/seeds.rb as subject_class:action:scope with their names; "
                       "scope is all or own. Pass subject (user, invoice, warehouse, ...) to see one subject's permissions.",
        "parameters": {"type": "object", "properties": {"subject": {"type": "string"}}},
        "steps": {"locate", "diagnose", "impact"},
    },
    "graph_overview": {
        "fn": globalsearch.graph_overview,
        "description": "Answer a question about the codebase as a whole from the community reports of the code graph.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
        "steps": {"locate", "diagnose", "impact"},
        "wants_llm": True,
    },
    "graph_hubs": {
        "fn": globalsearch.graph_hubs,
        "description": "The most central classes and methods of the code graph (pagerank and betweenness).",
        "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
        "steps": {"locate", "diagnose", "impact"},
    },
    "delete_file": {
        "fn": files.delete_file,
        "description": "Delete a repository file. Refused when the code graph shows dependents outside the file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        "steps": {"delete"},
    },
    "remove_method": {
        "fn": files.remove_method,
        "description": "Remove one method (Owner#name or Owner.name) from a file. Refused when the graph shows callers.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "name": {"type": "string"}},
                       "required": ["path", "name"]},
        "steps": {"delete"},
    },
    "research": {
        "fn": researcher.research,
        "description": "Ask the researcher a question (English or Spanish): it searches the repository's own why-comments, "
                       "api/AGENTS.md, frontend/CLAUDE.md, the Cursor rules of both, docs/, the commits of both repositories, "
                       "the books in corpus/, the Rails 8.1.4 guides, the READMEs of the gems and npm packages in use and "
                       "the Rails framework's own source comments, grades what it "
                       "finds, adds the code graph's callers and callees of each useful comment, and answers with sources "
                       "or says it found nothing.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
        # Not in diagnose: one call there cost trace da08e200 a 42.7 s turn plus four internal
        # passes (51.7 s), and answered with the why-comment locate had already read.
        "steps": {"locate", "fix"},
        "wants_llm": True,
    },
    "self_check": {
        "fn": ruby.self_check,
        "description": "Check the rules of api/AGENTS.md over api/app and api/lib: concerns are included as ::Name, "
                       "never Services::X or Concerns::X; every IndexService overrides build_scope, apply_filters, "
                       "cache_key_prefix and serializer_class.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"verify"},
    },
}

FINISH_STEP = {
    "type": "function",
    "function": {
        "name": "finish_step",
        "description": "Declare the current plan step done, with the evidence that satisfies its goal.",
        "parameters": {"type": "object",
                       "properties": {"evidence": {"type": "string"}},
                       "required": ["evidence"]},
    },
}


def tools_for_step(step: str) -> list[dict]:
    off = set(filter(None, os.environ.get("AGENT_TOOLS_OFF", "").split(",")))  # the harness's control runs
    tools = [{"type": "function",
              "function": {"name": name,
                           "description": spec["description"],
                           "parameters": spec["parameters"]}}
             for name, spec in SPECS.items() if step in spec["steps"] and name not in off]
    tools.append(FINISH_STEP)
    return tools


def dispatch(name: str, args: dict, step: str, llm=None) -> ToolResult:
    with telemetry.tracer().start_as_current_span(name, openinference_span_kind="tool") as span:
        spec = SPECS.get(name)
        # The description and schema the model was offered, next to the arguments it sent.
        span.set_attributes(get_tool_attributes(name=name, description=spec["description"] if spec else None,
                                                parameters=spec["parameters"] if spec else ""))
        span.set_input(args)
        result = _call(name, args, step, llm)
        span.set_output(result.render())
        if not result.ok:
            span.set_status(Status(StatusCode.ERROR, result.error))
        return result


def _call(name: str, args: dict, step: str, llm=None) -> ToolResult:
    spec = SPECS.get(name)
    if spec is None or step not in spec["steps"]:
        return ToolResult(False, error=f"unknown tool {name} in step {step}")
    # These two run their own LLM passes. Handing them the run's backend keeps their tokens on the
    # episode's counters and their turns on the warm session, instead of a cold process per call.
    if spec.get("wants_llm") and llm is not None:
        args = {**args, "llm": llm}
    try:
        return spec["fn"](**args)
    except TypeError as exc:
        return ToolResult(False, error=f"bad arguments for {name}: {exc}")
    except Exception as exc:
        return ToolResult(False, error=f"{name} failed: {exc}")
