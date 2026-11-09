import json
import re
from dataclasses import dataclass, field

from agentic_os_harness import layout, prompts, telemetry
from agentic_os_harness.memory.working import PATHS
from agentic_os_harness.tools import files

FAMILIES = ("bug", "add", "delete", "refactor", "question", "commit")
WRITING_FAMILIES = ("bug", "add", "refactor", "delete")
# The words that answer the report's **Next:** line after a build: commits on the current branch, or a pull request.
NEXT = {"commits": False, "commit": False, "pr": True, "pull request": True}
# The numbered steps of the plan the user approves (PLAN_REPORT), and the mark a step puts on a file it creates.
NUMBERED = re.compile(r"^\s*(\d+)\.\s")
# "(nuevo", "(archivo nuevo," and "(new file)" alike: run b7162acf wrote the second and both its new tests kept the
# pattern test they followed as a second target, so the items never closed.
NEW_MARK = re.compile(r"\s*\((?:(?:archivo|file)\s+)?(?:nuevo|nueva|new)\b")
NEW_PAREN = re.compile(r"\((?:(?:archivo|file)\s+)?(?:nuevo|nueva|new)\b[^)]*\)")
# The plan shape puts the files first, then a dash, then the change: what comes after the dash cites evidence
# ("como users.rb:17-20"), not a file the step writes.
HEAD = re.compile(r"\s[—–-]\s")
# What understand reads beside the instruction: the top of each code base, so "toda la api" expands to real directories.
LISTED_DIRS = (f"{layout.API_DIR}/app", f"{layout.API_DIR}/lib", f"{layout.API_DIR}/test", f"{layout.FRONTEND_DIR}/src")

# The graph first, then the files: 18 recorded question episodes made 393 tool calls, 11 of them to the
# graph, because this text said "search and read" and nothing else. The graph names the files a search
# cannot (callers, associations, the columns a method reads), and search_repo names what the graph cannot
# (strings, locale keys, dynamic dispatch). Both, then read_file on what either listed.
MAP = ("Start from the code graph: graph_schema for each table the task names, graph_query and graph_impact for "
       "each class, method, column or frontend symbol, graph_overview or graph_hubs when it spans the codebase, "
       "graph_permissions when it concerns authorization; then search_repo for the names and strings the graph "
       "does not hold, and read_file on every file either one listed: a dependent shown as path:a-b as that range "
       "(start_line, end_line), the files the task names or will edit whole")

# The goal is what the plan state shows every round. "Suite green, rubocop clean, self-check clean" stood
# there for a change to frontend/.env, and verify ran the three Ruby gates and neither frontend one (trace b020f329).
# The user reads two things of a run that writes: the plan, before anything is written, and the report after.
# Both have jerabot's shape; the labels stay in English, the text is in the language of the instruction.
PLAN_REPORT = ("finish_step's evidence here is the plan the user approves before anything is written, in the language "
               "of the instruction: **Goal:** one line; **Prior art:** one line; numbered steps, each with its file:line, "
               "the change and the gate that will prove it; Discarded: one bullet per thing you will not touch, with why. "
               "Every area the Understood line names is a numbered step or a Discarded line")
# The fix's evidence is the report's body: run 80f36044 paid a verify step of the model (5 chats, $0.25, 63 s) to
# re-run gates by hand and write a report the harness already had the parts of.
FIX_EVIDENCE = ("finish_step's evidence: one line per plan item, `N. file:line - what changed`, in the language of the "
                "instruction; the report the user reads is composed from these lines, the gates and the review")
# The gates step runs every stale gate of the code bases the run wrote and the review of its diff; a red suite, a new
# offence or type error, a missing render test or a blocking finding sends the run back to fix with the reason in the
# transcript (replan). Verify as a model step is gone: the report is written by the harness (REPORT_RUN).
GATES_RUN = ("Run by the harness after fix: every stale gate of the code base the run wrote (api/: the suite, run_rubocop "
             "and self_check; frontend/: run_vitest, run_tsc and run_eslint) and the review of its diff; a red gate or a "
             "blocking finding returns the run to fix with the reason")
REPORT_RUN = "Written by the harness: the approved plan's items with what fix did to each, the gates' lines and the review"
# The step whose finish ends the run until the user approves (cli --yes or --resume build on): the plan step.
PLAN_STEP = {"bug": "diagnose", "add": "locate", "refactor": "locate", "delete": "confirm"}
# Steps the harness runs itself, with no chat: trace 0d3684f7 spent three rounds and a 2,370-character finish_step
# on reproduce, to run two suites and copy their summary; run b7162acf's verify made 12 gate calls in 7 rounds; run
# 80f36044's commit family spent 5 rounds and $0.14 on three commits whose groups one call names (commit).
AUTO_STEPS = {"reproduce", "branch", "gates", "report", "review", "commit"}
# The steps a replan returns to and the ones it reopens after them.
BUILD_STEPS = ("fix", "delete")
REOPENED_STEPS = ("fix", "delete", "gates", "report")

TEMPLATES = {
    "bug": [
        ("reproduce", "Run the test suite and capture the failing output"),
        # One step, as the question's below: diagnose re-chatted the session to restate locate's evidence
        # (trace fcbf202c: 16.4 s and 1,664 output tokens for the same chain of files).
        ("diagnose", f"Name the files involved and state the root cause with file:line evidence. {MAP}; "
                     f"graph_impact tells what the fix will touch. {PLAN_REPORT}"),
        ("fix", f"Apply the smallest change at the root cause. {FIX_EVIDENCE}"),
        ("gates", GATES_RUN),
        ("report", REPORT_RUN),
    ],
    "add": [
        ("locate", f"Name the files the new behaviour touches. {MAP}. {PLAN_REPORT}"),
        ("fix", f"Add the behaviour and its test, following the conventions of the files you read. {FIX_EVIDENCE}"),
        ("gates", GATES_RUN),
        ("report", REPORT_RUN),
    ],
    "refactor": [
        ("reproduce", "Run the test suite and record the green baseline"),
        ("locate", f"Name the files the restructuring touches, and with graph_impact every caller of what moves. {MAP}. "
                   f"{PLAN_REPORT}"),
        ("fix", f"Restructure without changing behaviour. {FIX_EVIDENCE}"),
        ("gates", GATES_RUN),
        ("report", REPORT_RUN),
    ],
    "delete": [
        ("impact", "Name what is to be deleted and query the graph for its dependents"),
        ("confirm", f"Confirm there are no dependents outside what is deleted. {PLAN_REPORT}"),
        ("delete", f"Delete it. {FIX_EVIDENCE}"),
        ("gates", GATES_RUN),
        ("report", REPORT_RUN),
    ],
    "question": [
        # One step: the answer step re-chatted the whole session to restate locate's evidence (trace
        # 7a10ff92: 14.2 s of 50.8 s and 24% of the cost for the same claims).
        # `research` once, never search_corpus hops: trace a48bd5f3 spent its first turn on search_corpus (score .66,
        # relation.rb#blank?) and research found named.rb:57 next turn; the repetition that skipped it passed the cap.
        ("locate", f"Answer the question. {MAP}; research, once, for a framework fact the files do not state; "
                   "then finish_step with the explanation the family prompt describes as evidence, every fact "
                   "citing file:line; the files that do not matter go in notes"),
    ],
    "commit": [
        ("review", "Run by the harness: git_status and the diff of every file in scope, into the transcript"),
        ("commit", "Run by the harness: one call names the logical units and their messages, one git_commit per unit"),
    ],
}
# The same, opened as a pull request: the harness branches before the commits, the model publishes after them.
TEMPLATES["commit_pr"] = [
    TEMPLATES["commit"][0],
    ("branch", "Create the branch the pull request is opened from"),
    TEMPLATES["commit"][1],
    ("publish", "gh_pr_create: push the branch and open the pull request with a title and a body that teach the "
                "problem, the goal and the changes"),
]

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
class PlanItem:
    """One numbered step of the approved plan. The engine's plan has three template steps; the user's has
    fourteen (trace 3d14e304), and fix was accepted with five of them written and its evidence saying
    "NOT DONE … for lack of rounds". Tracked here, a pending item keeps fix open and --resume returns to it."""
    n: int
    text: str
    targets: list[str] = field(default_factory=list)  # the files whose write completes the item
    status: str = "pending"  # pending | done | deferred | skipped (no_change) | gate (names no file: the closing suite run)
    reason: str = ""  # why it was deferred, from finish_step's notes ("item 6: …")
    follows: list[str] = field(default_factory=list)  # existing files the item cites with a line: the pattern it follows


@dataclass
class Plan:
    family: str
    steps: list[Step] = field(default_factory=list)
    items: list[PlanItem] = field(default_factory=list)
    understood: dict | None = None  # understand()'s reading of the instruction: verb, must_not, scope, all, assumes
    pr: bool = False  # commit family: the commits go to a new branch and a pull request (TEMPLATES["commit_pr"])
    branch: str = ""  # the name of that branch, from the instruction the build answered
    instruction: str = ""  # the words the run answers: gates read the nodes and paths they name without an LLM
    forbidden: set[str] = field(default_factory=set)  # the paths the instruction forbids writing (forbidden_paths)


# The families whose gates refuse every write to a test (gates.refused): a plan item that targets one there can
# never be done, and fix closed with it pending (experiment 44, mutation_variant_taxes: result "stopped").
TESTS_READ_ONLY = ("bug", "refactor")


def items(evidence: str, family: str = "") -> list[PlanItem]:
    """The numbered steps of a plan, each with the files that complete it: the test files named before the dash,
    the files marked new anywhere, else the first file it names. A step without a file is a gate (the closing
    suite run) and never pending."""
    found = []
    for line in evidence.splitlines():
        match = NUMBERED.match(line)
        if not match:
            continue
        head = HEAD.split(line, 1)[0]
        # What sits inside the parenthesis that marks a file new is its pattern, not a file the step writes: run
        # b7162acf's "(archivo nuevo, patrón de ApiService.test.ts con vi.mock)" made the pattern a second target.
        patterned = [m.span() for m in NEW_PAREN.finditer(line)]
        paths, targets, new, lined = [], [], [], set()
        for hit in PATHS.finditer(line):
            path = re.sub(r":\d+$", "", hit.group(0)).rstrip(".,;")
            if path != hit.group(0).rstrip(".,;"):
                lined.add(path)  # cited with a line: an existing file the step follows, not one it creates
            # A directory (api/test/models, named beside the new test in experiment 44's add_scope_product plan)
            # is never written, and the item that targets it never closes.
            if (family in TESTS_READ_ONLY and layout.is_test(path)) or "." not in path.rsplit("/", 1)[-1]:
                continue
            if path not in paths:
                paths.append(path)
            if path not in new and NEW_MARK.match(line, hit.end()):
                new.append(path)
            inside = any(start < hit.start() < end for start, end in patterned)
            if path not in targets and not inside and \
                    (NEW_MARK.match(line, hit.end()) or (hit.end() <= len(head) and layout.is_test(path))):
                targets.append(path)
        # Beside a file marked new, a test cited with its lines is what the new one follows (experiment 46,
        # add_scope_product: item 2 stayed pending on product_attribute_test.rb:5-13 and factories/products.rb:4-9).
        if new:
            targets = [path for path in targets if path in new or path not in lined]
        targets = targets or paths[:1]
        found.append(PlanItem(int(match.group(1)), line[match.end():].strip(), targets,
                              status="pending" if targets else "gate",
                              follows=[path for path in paths if path not in targets]))
    return found


def refresh_items(plan: Plan, tracker):
    """An item is done once every target was written this episode (or by the run it resumes); the next pending one
    starts its round count. A deferred one too: its files written, the model's reason no longer holds (run b7162acf
    deferred item 3 as "the counter kept it pending" after writing it and running it green four times)."""
    written = tracker.written | tracker.written_before
    for item in plan.items:
        if item.status in ("pending", "deferred") and all(t in written for t in item.targets):
            item.status = "done"
            tracker.item_started_at = tracker.rounds


def defer_items(plan: Plan, notes: str):
    """`item 6: why` lines in finish_step's notes defer the pending items they name."""
    for match in re.finditer(r"^\s*item\s+(\d+)\s*:\s*(.+)$", notes, re.M | re.I):
        for item in plan.items:
            if item.n == int(match.group(1)) and item.status == "pending":
                item.status, item.reason = "deferred", match.group(2).strip()


def pending_items(plan: Plan) -> list[PlanItem]:
    return [i for i in plan.items if i.status == "pending"]


def items_line(plan: Plan) -> str:
    """`done 5/13 · pending: 6, 8 · deferred: 3`, for the plan state and the report."""
    counted = [i for i in plan.items if i.status not in ("gate", "skipped")]
    if not counted:
        return ""
    done = sum(1 for i in counted if i.status == "done")
    parts = [f"done {done}/{len(counted)}"]
    for status in ("pending", "deferred"):
        named = [str(i.n) for i in counted if i.status == status]
        if named:
            parts.append(f"{status}: {', '.join(named)}")
    return " · ".join(parts)


def understand(llm, instruction: str) -> dict | None:
    """What the instruction asks, read before any file: its verb, its negations, the areas it covers expanded
    against the real directories, and what it assumes exists. Plan 49125e2c discarded forty controllers of an
    instruction that said "toda la api"; nothing had named the areas the plan had to cover or discard."""
    with telemetry.tracer().start_as_current_span("understand", openinference_span_kind="chain") as span:
        span.set_input(instruction)
        listing = "\n".join(f"{d}: {', '.join(files.list_files(d).content.split())}" for d in LISTED_DIRS
                            if files.list_files(d).ok)
        message, _ = llm.chat([{"role": "user", "content": prompts.get("understand") + instruction
                                + "\n\nDirectories:\n" + listing}], tools=None)
        match = re.search(r"\{.*\}", message.get("content") or "", re.S)
        try:
            found = json.loads(match.group(0)) if match else None
        except ValueError:
            found = None
        if not isinstance(found, dict):
            span.set_output("")
            return None
        found = {"verb": str(found.get("verb") or ""),
                 "must_not": [str(x) for x in found.get("must_not") or []],
                 "scope": [str(x) for x in found.get("scope") or []],
                 "all": bool(found.get("all")),
                 "assumes": [str(x) for x in found.get("assumes") or []]}
        span.set_output(json.dumps(found))
        return found


# A negation and the clause it governs, up to the sentence's end: "do not modify api/app/x.rb", "sin tocar a ni b".
NEGATED = re.compile(r"\b(?:do not|don't|never|without|no|nunca|sin)\s+"
                     r"(?:modif\w*|touch\w*|chang\w*|edit\w*|alter\w*|writ\w*|toques|tocar|cambies|cambiar|edites|editar)"
                     r"\s+([^;\n]+?)(?=\.(?:\s|$)|;|\n|$)", re.I)  # paths carry dots: the clause ends at ". ", not "."


def forbidden_paths(understood: dict | None, instruction: str = "") -> set[str]:
    """The files the instruction's negations name ("do not modify api/app/models/product_variant.rb"): read off the
    instruction itself and off understand()'s must_not. The regex holds when the LLM reading is absent or misses
    (trace 3a54c670 depended on it alone); a negation is a hard constraint, not a reading."""
    texts = list((understood or {}).get("must_not") or []) + [clause for clause in NEGATED.findall(instruction or "")]
    return {re.sub(r":\d+$", "", hit.group(0)).rstrip(".,;") for text in texts for hit in PATHS.finditer(text)}


def understood_line(understood: dict | None) -> str:
    if not understood:
        return ""
    return (f"verb: {understood['verb'] or '?'}; must not: {', '.join(understood['must_not']) or 'none'}; "
            f"scope: {', '.join(understood['scope']) or 'what the instruction names'}"
            f"{' (all of it)' if understood['all'] else ''}; assumes: {', '.join(understood['assumes']) or 'nothing'}")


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


def commit_groups(data, scope: list[str]) -> tuple[list[dict] | None, str]:
    """The commit units a grouping reply names, checked: {"groups": [{"message", "paths"}]} with every file of the
    scope in exactly one group and nothing outside it. (groups, "") or (None, why it was rejected)."""
    groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(groups, list) or not groups:
        return None, "no groups list"
    seen: list[str] = []
    out: list[dict] = []
    for group in groups:
        if not isinstance(group, dict):
            return None, "a group is not an object"
        message = str(group.get("message") or "").strip()
        paths = group.get("paths")
        if not message:
            return None, "a group has no message"
        if not isinstance(paths, list) or not paths:
            return None, f"group '{message}' names no paths"
        for path in map(str, paths):
            if path not in scope:
                return None, f"{path} is not among the files to commit"
            if path in seen:
                return None, f"{path} appears in two groups"
            seen.append(path)
        out.append({"message": message, "paths": [str(p) for p in paths]})
    missing = [path for path in scope if path not in seen]
    if missing:
        return None, "in no group: " + ", ".join(missing)
    return out, ""


def follows_build(instruction: str, resume: dict | None) -> bool | None:
    """True or False when the instruction is a NEXT word typed on a finished build (--resume <trace> pr|commits):
    True for a pull request, False for commits on the current branch. None for anything else."""
    if not (resume and resume.get("result") == "success" and resume.get("family") in WRITING_FAMILIES
            and resume.get("written")):
        return None
    return NEXT.get(instruction.strip().lower().rstrip(". "))


def wants_pr(instruction: str, resume: dict | None) -> bool:
    """A pull request: "pr" after a build, or an instruction declared as `PR: …` on the tree as it is."""
    return follows_build(instruction, resume) is True or instruction.lstrip().lower().startswith("pr:")


def branch_name(instruction: str, trace_id: str) -> str:
    """agent/<the instruction as a slug>-<trace>: the instruction the build answered, not the word that asked for the PR."""
    slug = re.sub(r"[^a-z0-9]+", "-", instruction.lower()).strip("-")[:40].rstrip("-") or "change"
    return f"agent/{slug}-{trace_id[:8]}"


def family_for(llm, instruction: str, resume: dict | None = None) -> str | None:
    # pr/commits after a build, or `PR: …`, record the tree: the commit family, whatever the build's was.
    if follows_build(instruction, resume) is not None or wants_pr(instruction, resume):
        return "commit"
    # A run that died before classify recorded no family (4 of 101 episodes carried the engine's
    # default instead): only a family the classifier produced is reused on --resume.
    if resume and resume.get("family"):
        return resume["family"]
    return classify(llm, instruction)


def build_plan(family: str, pr: bool = False) -> Plan:
    template = TEMPLATES["commit_pr" if family == "commit" and pr else family]
    return Plan(family, [Step(name, goal, auto=name in AUTO_STEPS) for name, goal in template], pr=pr)
