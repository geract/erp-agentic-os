import re
from dataclasses import dataclass, field

from agentic_os_harness import prompts, telemetry

FAMILIES = ("bug", "add", "delete", "refactor", "question", "commit")

# The graph first, then the files: 18 recorded question episodes made 393 tool calls, 11 of them to the
# graph, because this text said "search and read" and nothing else. The graph names the files a search
# cannot (callers, associations, the columns a method reads), and search_repo names what the graph cannot
# (strings, locale keys, dynamic dispatch). Both, then read_file on what either listed.
MAP = ("Start from the code graph: graph_schema for each table the task names, graph_query and graph_impact for "
       "each class, method, column or frontend symbol, graph_overview or graph_hubs when it spans the codebase, "
       "graph_permissions when it concerns authorization; then search_repo for the names and strings the graph "
       "does not hold, and read_file on every file either one listed")

# The goal is what the plan state shows every round. "Suite green, rubocop clean, self-check clean" stood
# there for a change to frontend/.env, and verify ran the three Ruby gates and neither frontend one (trace b020f329).
# The user reads two things of a run that writes: the plan, before anything is written, and the report after.
# Both have jerabot's shape; the labels stay in English, the text is in the language of the instruction.
PLAN_REPORT = ("finish_step's evidence here is the plan the user approves before anything is written, in the language "
               "of the instruction: **Goal:** one line; **Prior art:** one line; numbered steps, each with its file:line, "
               "the change and the gate that will prove it; Discarded: one bullet per thing you will not touch, with why")
FINAL_REPORT = ("finish_step's evidence here is the report the user reads, in the language of the instruction: **Goal:** "
                "one line (the cause and what was done); **Prior art:** one line; numbered steps, each with its file:line, "
                "the change and the gate line that proves it; Discarded: one bullet per thing you did not touch, with why")
GATES = ("Only the gates of the code base you wrote. api/: the whole suite green, no new rubocop offence in the files "
         "you wrote, self-check clean. frontend/: run_vitest green where it is installed, run_tsc with no new type "
         "error and run_eslint on the TypeScript you wrote. Any other file you wrote is named in the evidence with "
         f"what proves it. {FINAL_REPORT}")
# The step whose finish ends the run until the user approves (cli --yes or --resume build on): the plan step.
PLAN_STEP = {"bug": "diagnose", "add": "locate", "refactor": "locate", "delete": "confirm"}
# Steps the harness runs itself, with no chat: trace 0d3684f7 spent three rounds and a 2,370-character finish_step
# on reproduce, to run two suites and copy their summary.
AUTO_STEPS = {"reproduce"}

TEMPLATES = {
    "bug": [
        ("reproduce", "Run the test suite and capture the failing output"),
        # One step, as the question's below: diagnose re-chatted the session to restate locate's evidence
        # (trace fcbf202c: 16.4 s and 1,664 output tokens for the same chain of files).
        ("diagnose", f"Name the files involved and state the root cause with file:line evidence. {MAP}; "
                     f"graph_impact tells what the fix will touch. {PLAN_REPORT}"),
        ("fix", "Apply the smallest change at the root cause"),
        ("verify", GATES),
    ],
    "add": [
        ("locate", f"Name the files the new behaviour touches. {MAP}. {PLAN_REPORT}"),
        ("fix", "Add the behaviour and its test, following the conventions of the files you read"),
        ("verify", f"More runs than the baseline: your new test. {GATES}"),
    ],
    "refactor": [
        ("reproduce", "Run the test suite and record the green baseline"),
        ("locate", f"Name the files the restructuring touches, and with graph_impact every caller of what moves. {MAP}. "
                   f"{PLAN_REPORT}"),
        ("fix", "Restructure without changing behaviour"),
        ("verify", GATES),
    ],
    "delete": [
        ("impact", "Name what is to be deleted and query the graph for its dependents"),
        ("confirm", f"Confirm there are no dependents outside what is deleted. {PLAN_REPORT}"),
        ("delete", "Delete it"),
        ("verify", GATES),
    ],
    "question": [
        # One step: the answer step re-chatted the whole session to restate locate's evidence (trace
        # 7a10ff92: 14.2 s of 50.8 s and 24% of the cost for the same claims).
        ("locate", f"Answer the question. {MAP}; search_corpus for the why-comments and docs behind a convention; "
                   "then finish_step with the explanation the family prompt describes as evidence, every fact "
                   "citing file:line; the files that do not matter go in notes"),
    ],
    "commit": [
        ("review", "Run git_status and read the diff of every changed file; name what will be committed and why"),
        ("commit", "Commit the reviewed files with a message that says what changed and why"),
    ],
}

@dataclass
class Step:
    name: str
    goal: str
    status: str = "pending"
    evidence: str = ""
    notes: str = ""  # finish_step's notes: the files the step set aside, for the gate and the postmortem
    no_change: str = ""  # finish_step's no_change: why no file is written, which ends a bug's plan at this step
    auto: bool = False  # run by the harness, no chat (AUTO_STEPS)


@dataclass
class Plan:
    family: str
    steps: list[Step] = field(default_factory=list)


def classify(llm, instruction: str) -> str | None:
    # Its own span: under the run, this chat and the postmortem's were two unnamed `chat` spans.
    with telemetry.tracer().start_as_current_span("classify", openinference_span_kind="chain") as span:
        span.set_input(instruction)
        # A haiku process costs 3.0-3.4 s whatever the effort (measured on trace 42defbbe's instruction);
        # "Question: ..." already says the family it would read.
        declared = re.match(r"\s*(\w+)\s*:", instruction)
        if declared and declared.group(1).lower() in FAMILIES:
            span.set_output(declared.group(1).lower())
            return declared.group(1).lower()

        message, _ = llm.chat([{"role": "user", "content": prompts.get("classify") + instruction}], tools=None)
        match = re.search(r'"family"\s*:\s*"(\w+)"', message.get("content") or "")
        family = match.group(1) if match and match.group(1) in FAMILIES else None
        span.set_output(family or "")
        return family


def family_for(llm, instruction: str, resume: dict | None = None) -> str | None:
    # A run that died before classify recorded no family (4 of 101 episodes carried the engine's
    # default instead): only a family the classifier produced is reused on --resume.
    if resume and resume.get("family"):
        return resume["family"]
    return classify(llm, instruction)


def build_plan(family: str) -> Plan:
    return Plan(family, [Step(name, goal, auto=name in AUTO_STEPS) for name, goal in TEMPLATES[family]])
