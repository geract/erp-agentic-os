import json
import re
from dataclasses import dataclass, field
from pathlib import Path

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
# How a step that only checks opens ("14. Cierre: run_tests de toda la suite", "Run the suite"). A step that names no
# file and opens any other way is work: run 4dd8ee02's "4. Filtros: … corregir el parámetro que no filtre" was read as
# a closing check, nobody opened the controller and the report said "done 3/3".
# A step the plan itself calls a guess. The prompts tell the model to write the word (run_runner's description, family-bug);
# run ad907ae9 wrote "Causa sin confirmar (no se leyó ListFilterBar.tsx)", the step was built like any other and its
# client-side filter hid the rows the server had matched by barcode.
UNCONFIRMED = re.compile(r"sin confirmar|no confirmad[ao]|unconfirmed|not confirmed", re.I)
UNCONFIRMED_REASON = "the plan calls its cause unconfirmed: not built until it is confirmed"
CLOSING = re.compile(r"(?:cierre|closing|close|final\w*|verif\w*|check|corre\w*|ejecuta\w*|run|gates?|suite|run_\w+|"
                     r"rubocop|tsc|eslint|vitest|self_check)\b", re.I)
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
# What a plan says of tests. Experiment 31: "new tests, … so that every file … fails one when put back" was read as "always
# a new test". Four bug plans added one beside a test already red for the bug (the judge: "which the fix did not need"; d15
# spent four rounds fixing its own) and a refactor wrote two, read 30 files to learn how and cost $0.70 of the run's $3.02.
PROVING_TESTS = ("every file whose behaviour changes fails a test when put back: a test already red for the change is that "
                 "test and the plan adds none beside it; otherwise a new test, its path marked (new file): a frontend test "
                 "feeds the API's JSON through the real parser, so one test proves both")
NO_NEW_TESTS = ("a file a step creates is marked (new file); no new test: behaviour does not change, so the suite as it "
                "stands is the gate")
PLAN_REPORT = ("finish_step's evidence here is the plan the user approves before anything is written, in the language "
               "of the instruction: **Goal:** one line; **Prior art:** one line; numbered steps, each with its file:line, "
               "the change and the gate that will prove it; a step whose cause you could not confirm says `unconfirmed` and "
               "is not built: confirm it first (read the file, run_runner) or leave it to a Discarded line; {tests}; "
               "**Risks:** one line: what the change does "
               "when a value it starts reading is 0, nil or absent, responses cached before it included; what leaves an "
               "ask unmet for some value (a price that still shows nothing at 0) is a step, not a risk; Discarded: one "
               "bullet per thing you will not touch, with why. Every area the Understood line names is a numbered step or a "
               "Discarded line. Every ask the Understood line numbers is answered: the step that answers it, or the "
               "Discarded line that says why nothing changes for it, ends with (ask N)")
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
                     f"graph_impact tells what the fix will touch. {PLAN_REPORT.format(tests=PROVING_TESTS)}"),
        ("fix", f"Apply the smallest change at the root cause. {FIX_EVIDENCE}"),
        ("gates", GATES_RUN),
        ("report", REPORT_RUN),
    ],
    "add": [
        ("locate", f"Name the files the new behaviour touches. {MAP}. {PLAN_REPORT.format(tests=PROVING_TESTS)}"),
        ("fix", f"Add the behaviour and its test, following the conventions of the files you read. {FIX_EVIDENCE}"),
        ("gates", GATES_RUN),
        ("report", REPORT_RUN),
    ],
    "refactor": [
        ("reproduce", "Run the test suite and record the green baseline"),
        ("locate", f"Name the files the restructuring touches, and with graph_impact every caller of what moves. {MAP}. "
                   f"{PLAN_REPORT.format(tests=NO_NEW_TESTS)}"),
        ("fix", f"Restructure without changing behaviour. {FIX_EVIDENCE}"),
        ("gates", GATES_RUN),
        ("report", REPORT_RUN),
    ],
    "delete": [
        ("impact", "Name what is to be deleted and query the graph for its dependents"),
        ("confirm", f"Confirm there are no dependents outside what is deleted. "
                    f"{PLAN_REPORT.format(tests=NO_NEW_TESTS)}"),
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
    # pending | done | deferred | skipped (no_change) | gate (a closing check: the suite run, or the red test that is the
    # step's gate). Pending with no targets is an open item: work that named no file, closed by close_open_items.
    status: str = "pending"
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
    the files marked new anywhere, else the first file it names. A step without a file to write is a gate when it is a
    closing check (CLOSING) or opens with the read-only test that is its gate; otherwise it stays pending, open."""
    found = []
    for line in evidence.splitlines():
        match = NUMBERED.match(line)
        if not match:
            continue
        head = HEAD.split(line, 1)[0]
        # What sits inside the parenthesis that marks a file new is its pattern, not a file the step writes: run
        # b7162acf's "(archivo nuevo, patrón de ApiService.test.ts con vi.mock)" made the pattern a second target.
        patterned = [m.span() for m in NEW_PAREN.finditer(line)]
        paths, targets, new, lined, examples = [], [], [], set(), []
        for hit in PATHS.finditer(line):
            path = re.sub(r":\d+$", "", hit.group(0)).rstrip(".,;")
            if path != hit.group(0).rstrip(".,;"):
                lined.add(path)  # cited with a line: an existing file the step follows, not one it creates
            # A directory (api/test/models, named beside the new test in experiment 44's add_scope_product plan)
            # is never written, and the item that targets it never closes.
            # A new test is writable in every family (gates.refused); run ef572e63's plan listed five steps, tracked four,
            # and its report never mentioned the test the fix wrote.
            read_only = family in TESTS_READ_ONLY and layout.is_test(path) and not NEW_MARK.match(line, hit.end())
            if read_only and "." in path.rsplit("/", 1)[-1] and path not in examples:
                examples.append(path)  # never a target here, still the test the step follows
            if read_only or "." not in path.rsplit("/", 1)[-1]:
                continue
            if path not in paths:
                paths.append(path)
            if path not in new and NEW_MARK.match(line, hit.end()):
                new.append(path)
            inside = any(start < hit.start() < end for start, end in patterned)
            # The file that opens the line, cited with the line it edits (the plan prompt's `file:line, the change`),
            # is written by the step: run b1a595b7's item 1 opened with the serializer and closed on its new test alone,
            # and the report said the serializer changed while git showed it untouched.
            edited = len(paths) == 1 and path in lined and not layout.is_test(path)
            if path not in targets and not inside and \
                    (NEW_MARK.match(line, hit.end()) or edited or (hit.end() <= len(head) and layout.is_test(path))):
                targets.append(path)
        # Beside a file marked new, a test cited with its lines is what the new one follows (experiment 46,
        # add_scope_product: item 2 stayed pending on product_attribute_test.rb:5-13 and factories/products.rb:4-9).
        if new:
            targets = [path for path in targets if path in new or path not in lined or not layout.is_test(path)]
        targets = targets or paths[:1]
        opens = line[match.end():].lstrip(" `[*")
        closing = any(opens.startswith(path) for path in examples) if examples else bool(CLOSING.match(opens))
        unconfirmed = bool(UNCONFIRMED.search(line)) and (bool(targets) or not closing)
        found.append(PlanItem(int(match.group(1)), line[match.end():].strip(), targets,
                              status="deferred" if unconfirmed else "pending" if targets or not closing else "gate",
                              reason=UNCONFIRMED_REASON if unconfirmed else "",
                              follows=[path for path in paths if path not in targets] + examples))
    return found


def refresh_items(plan: Plan, tracker):
    """An item is done once every target was written this episode (or by the run it resumes); the next pending one
    starts its round count. A deferred one too: its files written, the model's reason no longer holds (run b7162acf
    deferred item 3 as "the counter kept it pending" after writing it and running it green four times)."""
    written = tracker.written | tracker.written_before
    for item in plan.items:
        # Not an unconfirmed one: its file is often another item's too (run ad907ae9's steps 4 and 5 both edit StockTable.tsx).
        if item.status in ("pending", "deferred") and item.reason != UNCONFIRMED_REASON and item.targets \
                and all(t in written for t in item.targets):
            item.status = "done"
            tracker.item_started_at = tracker.rounds


def defer_items(plan: Plan, notes: str):
    """`item 6: why` lines in finish_step's notes defer the pending items they name."""
    for match in re.finditer(r"^\s*item\s+(\d+)\s*:\s*(.+)$", notes, re.M | re.I):
        for item in plan.items:
            if item.n == int(match.group(1)) and item.status == "pending":
                item.status, item.reason = "deferred", match.group(2).strip()


def close_open_items(plan: Plan, evidence: str, written: set[str]):
    """An item that named no file closes on the build's own line for it, `N. file:line - what changed`, once that file
    was written; a line that names a file the run never wrote closes nothing."""
    said = {int(m.group(1)): line for line in evidence.splitlines() if (m := NUMBERED.match(line))}
    for item in plan.items:
        if item.status == "pending" and not item.targets and any(
                re.sub(r":\d+$", "", hit.group(0)).rstrip(".,;") in written for hit in PATHS.finditer(said.get(item.n, ""))):
            item.status = "done"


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


ALL_OF_IT = re.compile(r"\b(?:all|every|everywhere|todas?|todos?|cada)\b", re.I)  # the instruction wants the whole of it
# Words that say the instruction starts from something already red. Without one, reproduce has nothing to show diagnose:
# run ef572e63 blocked 42.5 s on two green suites for a behaviour no test described.
FAILURE = re.compile(r"\b(?:tests?|specs?|suite|fail\w*|falla\w*|fallo|error\w*|exception\w*|excepci\w+|stack ?trace|traceback|"
                     r"crash\w*|rojo|roto|rota|broken|regres\w+|[45]\d\d)\b", re.I)


def names_failure(instruction: str) -> bool:
    return bool(FAILURE.search(instruction))


TEST_EXAMPLE_MIN = 400  # bytes below which a test file teaches nothing
CITE_MARGIN = 10  # lines around a line the plan cites: what edit_file needs to match it exactly once
UNCITED_LINES = 80  # of a file the plan names with no line: enough of a test to follow it


def without_discarded(evidence: str) -> str:
    lines = evidence.splitlines()
    cut = next((i for i, line in enumerate(lines) if re.match(r"^\W*Discarded", line)), len(lines))
    return "\n".join(lines[:cut]).rstrip()


def cited_windows(plan: Plan) -> list[dict]:
    """read_file arguments for what the pending items cite: the build needs those lines, not the files. Overlapping
    windows of a file become one."""
    windows: dict[str, list[list[int]]] = {}
    for item in pending_items(plan):
        for path in item.targets + item.follows:
            target = files.resolve(path)
            if target is None or not target.is_file():
                continue
            cites = [(int(a), int(b or a)) for a, b in re.findall(re.escape(path) + r":(\d+)(?:-(\d+))?", item.text)]
            spans = [[max(1, a - CITE_MARGIN), b + CITE_MARGIN] for a, b in cites] or [[1, UNCITED_LINES]]
            windows.setdefault(path, []).extend(spans)
    reads = []
    for path, spans in windows.items():
        merged: list[list[int]] = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        reads += [{"path": path, "start_line": start, "end_line": end} for start, end in merged]
    return reads


APP_NOT_RUN = "the app was not run: only the test suites exercised this, with no screen in a browser and no real records"


def test_map() -> str:
    """Where the tests of each code base live, read off the tree. Run ef572e63 spent nine calls of its plan finding out
    that vitest and testing-library exist and how a test is written here."""
    root = files.root()
    api_tests = root / layout.API_DIR / "test"
    frontend = root / layout.FRONTEND_DIR / "src"
    said = []

    def shortest(found) -> Path | None:
        # The cheapest one to follow, past the stubs: run a3 and a4 each read a long auth test to learn how a test looks.
        real = [p for p in found if p.stat().st_size > TEST_EXAMPLE_MIN]
        return min(real or found, key=lambda p: p.stat().st_size, default=None)
    if api_tests.is_dir():
        dirs = sorted(p.name for p in api_tests.iterdir() if p.is_dir())
        example = shortest(list(api_tests.glob("models/*_test.rb"))) or shortest(list(api_tests.rglob("*_test.rb")))
        said.append(f"{layout.API_DIR}/: Minitest under {layout.API_DIR}/test ({', '.join(dirs)})"
                    + (f", as {example.relative_to(root)}" if example else ""))
    if frontend.is_dir():
        example = shortest(list(frontend.rglob("__tests__/*.test.tsx")))
        if example:
            said.append(f"{layout.FRONTEND_DIR}/: vitest with @testing-library/react, as {example.relative_to(root)}")
    # Run a7 planned a request test through routes, an organization, a user and four factories for one serializer line: the
    # build spent 9 rounds and $0.30 finding how to build them; runs a5 and a6 called the method with a Struct in one round.
    return ("Tests, so the plan does not search for how they are written: " + "; ".join(said) + ". A new test calls the "
            "unit whose behaviour changed, directly: a serializer's or a model's method on a Struct or an unsaved record, "
            "a parser on a JSON literal, a component rendered with the props the change feeds it. It feeds the value that "
            "makes the changed line run (a record that has the location, a cost above zero), not only nil or an empty "
            "record. Through a request, routes "
            "and database records only when the change is in a route, a controller or a query. The step names the example "
            "it follows; the build reads no further.") if said else ""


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
                 "assumes": [str(x) for x in found.get("assumes") or []],
                 # Each separate thing asked: run 4dd8ee02 was asked three, planned two and a half, and nothing said so.
                 "asks": [str(x) for x in found.get("asks") or []]}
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
            f"{' (all of it)' if understood['all'] else ''}; assumes: {', '.join(understood['assumes']) or 'nothing'}"
            # .get: an episode recorded before asks existed is resumed with the reading it has.
            + ("; asks: " + "; ".join(f"({n}) {ask}" for n, ask in enumerate(understood["asks"], 1))
               if understood.get("asks") else ""))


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
