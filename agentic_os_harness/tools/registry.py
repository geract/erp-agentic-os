import os
import time

from openinference.instrumentation import get_tool_attributes
from opentelemetry.trace import Status, StatusCode

from agentic_os_harness import layout, telemetry
from agentic_os_harness.graph import globalsearch
from agentic_os_harness.graph import local as graph_tools
from agentic_os_harness.research import agent as researcher
from agentic_os_harness.tools import files, git
from agentic_os_harness.tools.format import ToolResult



def listed(names) -> str:
    """a, b and c."""
    names = list(names)
    return ", ".join(names[:-1]) + (" and " if names[:-1] else "") + names[-1] if names else "the repository"


# The tools every project has, worded for any of them. A toolchain adds its own (the adapters' specs), and a profile's
# [tools.<name>] table rewords what only its project knows: the ERP's wording is in profiles/erp.toml, as it was here.
CORE = {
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
                       "from, with the title and the Markdown body. Nothing else is pushed. repo names the component that "
                       "is a repository of its own and is omitted when the root itself is the repository.",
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
                       "the file text exactly once, without line numbers. Code that does not parse is rejected.",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "old": {"type": "string"},
                                      "new": {"type": "string"}},
                       "required": ["path", "old", "new"]},
        "steps": {"fix"},
    },
    "write_file": {
        "fn": files.write_file,
        "description": "Create a new repository file. Existing files are changed with edit_file. Code that does not parse is rejected.",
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
                       f"each file once, not every match - under {listed(layout.dirs('search'))}. With path (a file or "
                       "a directory anywhere in the repository: a build directory, a .env, a bundle) it answers with the "
                       "matching lines instead, as path:line and the text around each match: that is how a build "
                       "artifact or a minified file is searched.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                       "required": ["pattern"]},
        "steps": {"locate", "diagnose", "fix"},
    },
    "graph_query": {
        "fn": graph_tools.graph_query,
        "description": "Show a code graph node (a class, Owner#method, a file or file#Symbol) with every edge in and out "
                       "and the file:line of each neighbour. The first call for any class, method or symbol a task "
                       "names: it lists the files a text search cannot, and each one listed under "
                       f"{listed(layout.dirs('source'))} is read or dismissed before the step finishes.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        "steps": {"locate", "diagnose", "impact"},
    },
    "graph_impact": {
        "fn": graph_tools.graph_impact,
        "description": "List everything that depends on a node (callers, subclasses, includers, importers), transitively, "
                       "each with its file:line.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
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
        "description": "The most central classes, methods and symbols of the code graph (pagerank and betweenness), each "
                       "with its file:line: where a change ripples furthest.",
        "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
        "steps": {"locate", "diagnose", "impact"},
    },
    "search_corpus": {
        "fn": researcher.search_corpus,
        "description": "One retrieval hop over the indexed corpus, no LLM: the why-comments of the code, the project's own "
                       "docs, its commits and the guides and books in corpus/, nearest first with a score. kinds narrows "
                       f"to any of {', '.join(researcher.KINDS)}. For the reason behind a line (its comment, the commit "
                       "that made it, the convention it follows); research is the multi-pass version with a written, "
                       "graded answer.",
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
    "research": {
        "fn": researcher.research,
        "description": "Ask the researcher a question: it searches the repository's own why-comments, the project's docs, "
                       "its commits and the guides and books in corpus/, grades what it finds, adds the code graph's "
                       "callers and callees of each useful comment, and answers with sources or says it found nothing.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
        # In diagnose again (one call there cost trace da08e200 a 42.7 s turn): a root cause that rests on
        # a convention the repository does not state is worth the turn, and search_corpus is the cheap
        # first hop for a comment locate already read.
        "steps": {"locate", "diagnose", "fix"},
        "wants_llm": True,
    },
}



def _specs() -> dict:
    """The registry of this process's project: the core tools, each component's toolchain's own, the profile's wording
    over both, in the order the profile lists them (the order the model reads them in)."""
    found = dict(CORE)
    for component in layout.components():
        found.update(layout.adapter(component).specs(component))
    for name, table in (layout.profile().tables.get("tools") or {}).items():
        if name in found:
            found[name] = {**found[name], **table}
    rank = {name: i for i, name in enumerate(layout.profile().project.get("tool_order") or ())}
    return dict(sorted(found.items(), key=lambda item: rank.get(item[0], len(rank))))


SPECS = _specs()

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
        off |= {check.name for check in layout.checks() if check.role != "test"}
        off |= {"search_corpus", "research", "search_repo", "list_files"}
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
    if layout.check(name) and step == "fix" and not args.get("paths"):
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
