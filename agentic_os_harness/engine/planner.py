import re
from dataclasses import dataclass, field

from agentic_os_harness import prompts, telemetry

FAMILIES = ("bug", "add", "delete", "refactor", "question", "commit")

TEMPLATES = {
    "bug": [
        ("reproduce", "Run the test suite and capture the failing output"),
        ("locate", "Name the files involved, found through search and reading"),
        ("diagnose", "State the root cause with file:line evidence"),
        ("fix", "Apply the smallest change at the root cause"),
        ("verify", "Suite green, rubocop clean, self-check clean"),
    ],
    "add": [
        ("locate", "Name the files the new behaviour touches, found through search and reading"),
        ("fix", "Add the behaviour and its test, following the conventions of the files you read"),
        ("verify", "Suite green with more runs than the baseline, rubocop clean, self-check clean"),
    ],
    "refactor": [
        ("reproduce", "Run the test suite and record the green baseline"),
        ("locate", "Name the files the restructuring touches, found through search and reading"),
        ("fix", "Restructure without changing behaviour"),
        ("verify", "Suite green, rubocop clean, self-check clean"),
    ],
    "delete": [
        ("impact", "Name what is to be deleted and query the graph for its dependents"),
        ("confirm", "Confirm there are no dependents outside what is deleted"),
        ("delete", "Delete it"),
        ("verify", "Suite green, rubocop clean, self-check clean"),
    ],
    "question": [
        # One step: the answer step re-chatted the whole session to restate locate's evidence (trace
        # 7a10ff92: 14.2 s of 50.8 s and 24% of the cost for the same claims).
        ("locate", "Answer the question: search and read the files that settle it, then finish_step with the "
                   "answer itself, citing file:line for every claim"),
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
    return Plan(family, [Step(name, goal) for name, goal in TEMPLATES[family]])
