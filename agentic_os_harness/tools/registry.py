import os
import time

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
        "description": "Read a repository file: whole when it has 600 lines or fewer, otherwise 300 numbered lines "
                       "from start_line. With end_line, only start_line..end_line: a dependent the graph lists as "
                       "path:a-b is read as that range, and so are the lines you will edit (edit_file needs the exact "
                       "text, not the whole file); the question's own file, or one it says all/every/todas about, is "
                       "read whole. A window also closes at 40,000 characters and a line longer than 1,000 is "
                       "cut: text inside a minified or generated file is found with search_repo and its path. While a "
                       "plan is written, a file over 200 lines asked for whole answers with its outline first; asked again "
                       "it comes whole.",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "start_line": {"type": "integer"},
                                      "end_line": {"type": "integer"}},
                       "required": ["path"]},
        "steps": {"locate", "diagnose", "fix", "impact", "delete", "review", "publish"},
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
    "gh_pr_create": {
        "fn": git.gh_pr_create,
        "description": "Push the branch the harness created and open a pull request against the branch it came "
                       "from, with the title and the Markdown body. Nothing else is pushed. repo names the sibling "
                       "repository (api or frontend) and is omitted when erp/ itself is the repository.",
        "parameters": {"type": "object",
                       "properties": {"title": {"type": "string"},
                                      "body": {"type": "string"},
                                      "repo": {"type": "string"}},
                       "required": ["title", "body"]},
        "steps": {"publish"},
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
        "steps": {"fix"},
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
                       "each file once, not every match - under api/app, api/lib, api/config, api/db, api/test and "
                       "frontend/src. With path (a file or a directory anywhere in the repository: frontend/build, "
                       "frontend/.env, a bundle) it answers with the matching lines instead, as path:line and the "
                       "text around each match: that is how a build artifact or a minified file is searched.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                       "required": ["pattern"]},
        "steps": {"locate", "diagnose", "fix"},
    },
    "run_tests": {
        "fn": ruby.run_tests,
        "description": "Run the Rails API's Minitest suite (api/) and report the summary. Without paths the whole "
                       "suite runs; with paths only those files run. Pass paths that list_files or search_repo showed, "
                       "never guessed ones: tests live in api/test/models, api/test/requests, api/test/services, "
                       "api/test/integration and api/test/channels, and api/test/controllers is empty. In fix, paths are "
                       "required: the test file of the plan item you just wrote; the gates step runs the whole suite.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        # In fix too, with paths: trace 3d14e304 iterated one red test through finish → verify → whole suite →
        # replan, twice per run, and stopped "verify red" three runs in a row.
        "steps": {"reproduce", "fix", "gates"},
    },
    "run_runner": {
        "fn": ruby.run_runner,
        "description": "Run a few lines of Ruby inside the Rails API (test environment, rolled back afterwards) and read "
                       "what they print: what a serializer emits for a record (puts XSerializer.new(X.new(a: 1))."
                       "serializable_hash), what a method returns, the SQL of a scope (puts X.where(a: 1).to_sql). The "
                       "test database has no records: build them unsaved, or create them, they are rolled back. For a "
                       "cause the files suggest and only running shows: a cause you could run and did not is written "
                       "in the plan as unconfirmed.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        # Before the build only: what fix needs to run is a test, which stays in the tree.
        "steps": {"locate", "diagnose"},
    },
    "run_vitest": {
        "fn": node.run_vitest,
        "description": "Run the frontend's vitest suite (frontend/) and report the summary. Without paths the whole "
                       "suite runs; with paths only those files run. In fix, paths are required: the test file of the plan "
                       "item you just wrote; the gates step runs the whole suite.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        # In fix too, with paths, as run_tests: runs b7162acf and 80f36044 wrote a frontend test in fix, could not run
        # it there, and met its red in verify (one replan each).
        "steps": {"reproduce", "fix", "gates"},
    },
    "run_tsc": {
        "fn": node.run_tsc,
        "description": "Type-check the frontend with tsc --noEmit and report the errors in the given files. The project "
                       "has pre-existing type errors, in the files you wrote too: the bar is no new error in them, and "
                       "the result says when every error shown predates the run. In fix, paths are required: the files "
                       "you wrote; the gates step runs it over every file the run wrote.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        # In fix too, with paths: run dcc41ecc's replan asked fix to re-check tsc and eslint and fix had neither tool.
        "steps": {"fix", "gates"},
    },
    "run_eslint": {
        "fn": node.run_eslint,
        "description": "Run eslint on the given frontend files. The bar is no new error in the files you wrote: an error "
                       "they carried before the run is not yours to fix, and the result says when the gate accepts them. "
                       "In fix, paths are required: the files you wrote.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"fix", "gates"},
    },
    "run_rubocop": {
        "fn": ruby.run_rubocop,
        "description": "Run rubocop on the Rails API (api/), optionally on specific files. The bar is no new offence in "
                       "the files you wrote: an offence they carried before the run is not yours to fix.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"gates"},
    },
    "graph_query": {
        "fn": graph_tools.graph_query,
        "description": "Show a code graph node (class, Owner#method, table:name, column:table.name, "
                       "permission:subject:action:scope, frontend/src/x.ts or frontend/src/x.ts#Symbol) with every edge "
                       "in and out (defines, calls, belongs_to, has_many, includes, inherits, imports, validates, "
                       "reads, writes, backed_by) and the file:line of each neighbour. The first call for any class, "
                       "method or symbol a task names: it lists the files a text search cannot, and each one listed "
                       "under api/app, api/lib or frontend/src is read or dismissed before the step finishes.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        "steps": {"locate", "diagnose", "impact"},
    },
    "graph_impact": {
        "fn": graph_tools.graph_impact,
        "description": "List everything that depends on a node (callers, subclasses, includers, associations, importers, "
                       "and for a column the methods that read or write it), transitively, each with its file:line.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        "steps": {"locate", "diagnose", "impact"},
    },
    "graph_schema": {
        "fn": graph_tools.graph_schema,
        "description": "Columns, types and foreign keys of a database table, the model backed by it, and the methods "
                       "that read, write or validate its columns.",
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
        "description": "Answer a question about the codebase as a whole (which parts divide the work, where a concern "
                       "lives) from the community reports of the code graph. For a task that spans several areas, "
                       "before graph_query narrows it.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
        "steps": {"locate", "diagnose", "impact"},
        "wants_llm": True,
    },
    "graph_hubs": {
        "fn": globalsearch.graph_hubs,
        "description": "The most central classes, methods and frontend symbols of the code graph (pagerank and "
                       "betweenness), each with its file:line: where a change ripples furthest.",
        "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
        "steps": {"locate", "diagnose", "impact"},
    },
    "search_corpus": {
        "fn": researcher.search_corpus,
        "description": "One retrieval hop over the indexed corpus, no LLM: the why-comments of api/ and frontend/, "
                       "api/AGENTS.md, frontend/CLAUDE.md, the Cursor rules, docs/, the commits of both repositories, "
                       "the Rails guides, the gem READMEs and the Rails source comments, nearest first with a score. "
                       "kinds narrows to any of comment, project_doc, commit, guide, book, rails_source, lesson. "
                       "For the reason behind a line (its comment, the commit that made it, the convention it follows); "
                       "research is the multi-pass version with a written, graded answer.",
        "parameters": {"type": "object",
                       "properties": {"question": {"type": "string"},
                                      "kinds": {"type": "array", "items": {"type": "string"}},
                                      "k": {"type": "integer"}},
                       "required": ["question"]},
        "steps": {"locate", "diagnose", "fix"},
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
        # In diagnose again (one call there cost trace da08e200 a 42.7 s turn): a root cause that rests on
        # a convention the repository does not state is worth the turn, and search_corpus is the cheap
        # first hop for a comment locate already read.
        "steps": {"locate", "diagnose", "fix"},
        "wants_llm": True,
    },
    "self_check": {
        "fn": ruby.self_check,
        "description": "Check the rules of api/AGENTS.md over api/app and api/lib: concerns are included as ::Name, "
                       "never Services::X or Concerns::X; every IndexService overrides build_scope, apply_filters, "
                       "cache_key_prefix and serializer_class.",
        "parameters": {"type": "object",
                       "properties": {"paths": {"type": "array", "items": {"type": "string"}}}},
        "steps": {"gates"},
    },
}

FINISH_STEP = {
    "type": "function",
    "function": {
        "name": "finish_step",
        "description": "Declare the current plan step done, with the evidence that satisfies its goal. In the plan step "
                       "of a family that writes, the evidence is what the user reads (the plan state says "
                       "its shape); elsewhere it is the gate's: paths and one line per fact.",
        "parameters": {"type": "object",
                       "properties": {
                           "evidence": {"type": "string"},
                           # The gate's, not the reader's: dismissed in the evidence, the files a search
                           # listed filled 45 of the 167 lines of trace 2ab51d7e's answer.
                           "notes": {"type": "string",
                                     "description": "Files the tools listed that the evidence does not use, one per line "
                                                    "with why each does not matter; a line that opens with a glob "
                                                    "(frontend/src/services/*Service.ts: why) names a group. Kept in "
                                                    "the episode, never shown as the answer."},
                           # A bug whose cause is a stale build had no way to end but a write (trace fcbf202c).
                           "no_change": {"type": "string",
                                         "description": "Only in a bug's diagnose or fix, and only when no file the tools "
                                                        "can write holds the cause (a stale build, the environment): the "
                                                        "file that shows it, as the tools printed it, and what to run "
                                                        "instead. The plan ends there as a success; a file is never "
                                                        "written to satisfy a step."}},
                       "required": ["evidence"]},
    },
}

# After a refusal that kept the evidence: notes alone close the step, the evidence is sent only when what was read changes it.
FINISH_STEP_KEPT = {
    "type": "function",
    "function": {
        **FINISH_STEP["function"],
        "parameters": {
            **FINISH_STEP["function"]["parameters"],
            "properties": {
                **FINISH_STEP["function"]["parameters"]["properties"],
                "evidence": {"type": "string",
                             "description": "Your refused evidence is kept and stands: omit this, send notes only. Write it "
                                            "again only when what you read since changes it."}},
            "required": []},
    },
}


# The whole-codebase tools: a task understood as one area (scope [], not all) has no use for them, and graph_overview
# is an LLM pass of its own (17 s, $0.056 in run b7162acf, for a change to one screen).
WIDE_TOOLS = ("graph_overview", "graph_hubs")


def tools_for_step(step: str, kept: bool = False, one_area: bool = False, gates_later: bool = False,
                   bounded: bool = False) -> list[dict]:
    """kept: a finish was refused with its evidence kept, so the next one may carry notes alone (run b7162acf re-sent
    a 3,435-token plan after such a refusal). one_area: the instruction covers one area, no whole-codebase tools.
    gates_later: the first pass of fix builds what was approved. The gates will run tsc and eslint anyway, offered here
    they ran first (run e6ff15da: 12.8 s), and research restarted: run a4's fix spent 10 rounds and $0.45 on nine searches
    for how to build its test's data. All of them come back when a gate sends the run back."""
    off = set(filter(None, os.environ.get("AGENT_TOOLS_OFF", "").split(",")))  # the harness's control runs
    if one_area:
        off |= set(WIDE_TOOLS)
    if bounded:
        # A plan with a fixed number of rounds: research and graph_overview are LLM passes of their own. Run a6 spent its
        # first round on both, 45 s and four chats, for a one-line change.
        off |= {"research", "graph_overview", "graph_hubs"}
    if gates_later and step == "fix":
        off |= {"run_tsc", "run_eslint", "run_rubocop", "search_corpus", "research", "search_repo", "list_files"}
    tools = [{"type": "function",
              "function": {"name": name,
                           "description": spec["description"],
                           "parameters": spec["parameters"]}}
             for name, spec in SPECS.items() if step in spec["steps"] and name not in off]
    tools.append(FINISH_STEP_KEPT if kept else FINISH_STEP)
    return tools


def dispatch(name: str, args: dict, step: str, llm=None) -> ToolResult:
    with telemetry.tracer().start_as_current_span(name, openinference_span_kind="tool") as span:
        spec = SPECS.get(name)
        # The description and schema the model was offered, next to the arguments it sent.
        span.set_attributes(get_tool_attributes(name=name, description=spec["description"] if spec else None,
                                                parameters=spec["parameters"] if spec else ""))
        span.set_input(args)
        started = time.monotonic()
        result = _call(name, args, step, llm)
        if not result.duration:
            # Only run_command timed itself: the log said `graph_overview … 0.0s` of a 17 s call (run b7162acf).
            result.duration = time.monotonic() - started
        span.set_output(result.render())
        if not result.ok:
            span.set_status(Status(StatusCode.ERROR, result.error))
        return result


def _call(name: str, args: dict, step: str, llm=None) -> ToolResult:
    spec = SPECS.get(name)
    if spec is None or step not in spec["steps"]:
        return ToolResult(False, error=f"unknown tool {name} in step {step}")
    if name in ("run_tests", "run_vitest", "run_tsc", "run_eslint") and step == "fix" and not args.get("paths"):
        return ToolResult(False, error=f"in fix {name} takes the paths of the files you wrote; "
                                       "the gates step runs it over everything the run wrote")
    # These two run their own LLM passes. Handing them the run's backend keeps their tokens on the
    # episode's counters and their turns on the warm session, instead of a cold process per call.
    if spec.get("wants_llm") and llm is not None:
        args = {**args, "llm": llm}
    if name == "search_repo" and "in" in args:
        # The prompts spell the scope as `in <dir>`; experiment 46 sent it as an argument and got "bad arguments".
        args = {("path" if key == "in" else key): value for key, value in args.items()}
    try:
        return spec["fn"](**args)
    except TypeError as exc:
        return ToolResult(False, error=f"bad arguments for {name}: {exc}")
    except Exception as exc:
        return ToolResult(False, error=f"{name} failed: {exc}")
