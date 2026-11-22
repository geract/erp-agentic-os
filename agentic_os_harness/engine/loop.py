import contextvars
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import httpx
from opentelemetry import trace
from opentelemetry.trace import format_span_id, format_trace_id
from phoenix.otel import using_session

from agentic_os_harness import layout, prompts, telemetry
from agentic_os_harness.engine import planner, proof, replan
from agentic_os_harness.engine.backends import (CALL_RULE, LLM, RESULT_LABEL, ClaudeCLI, LLMError, Router, backend,
                                                cli_prompt, cut_fabricated, result_line, traced_chat)
from agentic_os_harness.engine.budget import ROUNDS_PER_ITEM, BudgetTracker
from agentic_os_harness.engine.gates import FinishGates, red_suites, refused, unchecked_writes  # noqa: F401 - re-exported
from agentic_os_harness.graph import local as graph_local
from agentic_os_harness.engine.tracking import (GRAPHED, PATH_LINE, STAT_PATH, SURFACED, TEST_SUMMARY, WRITING_FAMILIES,
                                                Tracking)
from agentic_os_harness.memory import episodic, semantic, working
from agentic_os_harness.reflect import hypothesis, postmortem
from agentic_os_harness.research.agent import parse
from agentic_os_harness.tools import files, git, node, registry, ruby

# The backends, the finish gates and the tool tracking lived in this file until 2026-11-06; the tests and
# the evals still import them from here.
__all__ = ["CALL_RULE", "GRAPHED", "LLM", "PATH_LINE", "RESULT_LABEL", "STAT_PATH", "SURFACED", "TEST_SUMMARY",
           "TAG_CALL", "TEXT_CALL", "ClaudeCLI", "Engine", "LLMError", "Router", "backend", "cli_prompt", "cut_fabricated",
           "refused", "result_line", "subject_of", "text_calls", "traced_chat", "unchecked_writes"]

# The line a lesson cites travels with the path: `jsonApi.ts:676-681` seeds the window that holds 676, not 1-100.
LESSON_PATH = re.compile(r"\b((?:api|frontend)/[\w./-]+\.\w+)(?::(\d+))?")
# Llama sometimes writes the call as text instead of a structured tool_call.
TEXT_CALL = re.compile(r"<function=(\w+)>?(\{.*?\})>?</function>", re.DOTALL)
# A reply with no call this long, in a step whose evidence is prose, is the evidence: trace ae0fdf38 R6 (4,581
# characters of answer) and 3a54c670 R12/R15 each paid a round for the nudge and then sent the same text as finish_step.
PROSE_ANSWER = 400
# What a question names that the graph may hold: a constant (TenantScoped, Accounting::PostInvoice), optionally with
# its method (Product.recent, Product#recent), and repository paths. Resolved against the graph before round 1.
NAMED = re.compile(r"\b[A-Z]\w+(?:::[A-Z]\w+)*(?:[#.]\w+[?!]?)?|\b(?:api|frontend)/[\w./-]+\.\w+")
SEEDS = 4  # nodes seeded at most: more is a map, not a question


def prose_finish(step, family: str, content: str) -> list | None:
    """The finish_step call a long prose reply stands for, in the plan step of a writing family and in a
    question's locate; None when the reply is short or carries a broken call (the nudge then says which)."""
    if "<function=" in content or len(content) < PROSE_ANSWER:
        return None
    if step.name != planner.PLAN_STEP.get(family) and (family, step.name) != ("question", "locate"):
        return None
    return [{"id": "text_0", "type": "function",
             "function": {"name": "finish_step", "arguments": json.dumps({"evidence": content})}}]


def seed_targets(instruction: str, graph) -> list[tuple[str, str]]:
    """The graph nodes the instruction names, each with its file: read before round 1 so the first reply can be the
    answer (question_tenant_scoping spent rounds 1-3 reading tenant_scoped.rb and its callers). Product.recent is
    looked up as written and as Owner#method; a word that is no node (Question, Current.organization) is skipped."""
    found: list[tuple[str, str]] = []
    # "Question: …" and "Family: question" are the harness's labels, not names the question asks about.
    for word in NAMED.findall(re.sub(r"^\s*\w+:\s*", "", instruction)):
        # Current.organization is no node; Current is: the owner stands when the member does not resolve.
        for candidate in dict.fromkeys((word, word.replace(".", "#", 1), re.split(r"[#.]", word)[0])):
            data = graph.nodes.get(candidate)
            if data and data.get("file") and candidate not in [n for n, _ in found]:
                found.append((candidate, data["file"]))
                break
        if len(found) == SEEDS:
            break
    return found


FAILING_TESTS = 2  # red test files seeded at most: the first two name the bug, the rest its ripples
# What the commit grouping call reads of each file's diff: the unit and the message need the gist. Whole diffs and the
# build's report were 7,129 new tokens of run ef572e63's last call, for two groups.
COMMIT_FILE_DIFF = 600
SUITES = ("run_tests", "run_vitest")
FRONTEND_GATES = ("run_vitest", "run_tsc", "run_eslint")
# The families whose change a test can tell from the code before it: a refactor keeps behaviour, a delete leaves no file.
PROVEN_FAMILIES = ("bug", "add")
PLAN_WINDOW = 60  # lines of a read from start_line while a plan is written, when it names no end_line
# Rounds of research before a bug's or an add's plan is written, unless the instruction says all/every. The plan's cost is
# rounds times context: control run 66208fe5 and run fcde00df wrote the same plan after 12 rounds, and the files it
# rests on were all read by round 6 (run fcde00df: $0.38, 372,220 cached).
PLAN_ROUNDS = 5
# The model sometimes closes a string argument late: {"path": "a.rb\",\"start_line\":120}. Run e6ff15da lost two rounds.
SPILLED = re.compile(r'^(.*?)","(\w+)":(.*)$', re.S)
PLAN_SEEDS = 12  # files of the approved plan read before the build's first reply; a plan past that reads as it goes
# The live CLI session can be rebased on the compacted transcript before a step (ClaudeCLI.rebase). No step asks for it
# now: in run 80f36044 the replay cost 23.4k cache-write tokens and three re-reads, more than the cache reads it saved.
REBASE_STEPS: tuple[str, ...] = ()
RELATIVE_IMPORT = re.compile(r"""from\s+['"](\.{1,2}/[\w./-]+)['"]""")
RUBY_CONSTANT = re.compile(r"\b[A-Z]\w+(?:::[A-Z]\w+)*")
TEST_CLASS = re.compile(r"^class (\w+)Test\b", re.M)


def subject_of_test(test: str, graph) -> str | None:
    """The file a red test exercises: the module it imports from its own tree (TS), or the class its name carries,
    else the first constant it names that the code graph defines (Ruby). Trace 04f033ff reached useAuthority.ts in
    round 12; the test named it on line 2."""
    target = files.resolve(test)
    if target is None or not target.is_file():
        return None
    text = target.read_text(errors="replace")
    if layout.in_frontend(test):
        for rel in RELATIVE_IMPORT.findall(text):
            base = os.path.normpath(os.path.join(os.path.dirname(test), rel))
            for candidate in (f"{base}.ts", f"{base}.tsx", f"{base}/index.ts", f"{base}/index.tsx"):
                found = files.resolve(candidate)
                if found is not None and found.is_file():
                    return candidate
        return None
    if graph is None:
        return None
    for constant in TEST_CLASS.findall(text) + RUBY_CONSTANT.findall(text):
        data = graph.nodes.get(constant)
        if data and data.get("file") and not constant.endswith("Test"):
            return data["file"]
    return None
# Sonnet on the claude CLI (no native tools) falls back to its own syntax: <invoke name="x"><parameter name="k">v
# </parameter></invoke>, or <function=x> with the same <parameter> tags. Trace 0d3684f7 wrote 8 of its 28 rounds
# that way; none was executed, each was answered with a nudge and re-read 34-69k cached tokens.
TAG_CALL = re.compile(r'<(?:invoke name="|function=)(\w+)"?>(.*?)</(?:invoke|function)>', re.DOTALL)
PARAMETER = re.compile(r'<parameter name="(\w+)">(.*?)</parameter>', re.DOTALL)
# And the cross of both: `<function=finish_step{"evidence":"…"</parameter><parameter name="notes">…</parameter></function>`
# (round 7 of the same trace, a 4,524-character diagnosis written twice).
HYBRID_CALL = re.compile(r'<function=(\w+)\{"(\w+)":\s*"(.*?)"?\s*</parameter>(.*?)</(?:invoke|function)>', re.DOTALL)
# And as an XML tag with attributes: `<function=read_file path="api/x.rb" start_line="170"></function>` (trace 27223ec6
# wrote fifteen calls that way in one round; none was executed).
ATTR_CALL = re.compile(r'<function=(\w+)((?:\s+\w+="(?:[^"\\]|\\.)*")+)\s*>\s*</function>')
ATTRIBUTE = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def text_calls(content: str) -> list[tuple[str, str]]:
    """(name, json arguments) of every call written as text, in either syntax the model uses."""
    calls = TEXT_CALL.findall(content)
    if calls:
        return calls
    # d06 of experiment 32 wrote the arguments as a JSON object inside the tag: no <parameter> to find, and list_files
    # ran four times with no path before the run stopped for lack of evidence.
    tagged = [(name, PARAMETER.findall(body) or list(json_object(body).items())) for name, body in TAG_CALL.findall(content)]
    for name, key, value, body in HYBRID_CALL.findall(content):
        try:
            value = json.loads(f'"{value}"')  # the first value was started as a JSON string: \n is a newline
        except ValueError:
            pass
        tagged.append((name, [(key, value)] + PARAMETER.findall(body)))
    tagged += [(name, ATTRIBUTE.findall(attributes)) for name, attributes in ATTR_CALL.findall(content)]
    for name, parameters in tagged:
        schema = (registry.SPECS.get(name) or registry.FINISH_STEP["function"]).get("parameters", {})
        # `<function=run_vitest></function>` is the whole call of a tool that takes nothing: four episodes of
        # experiment 49 lost a round each when it was dropped as broken and the model saw "no result came back".
        if not parameters and (schema.get("required") or name not in registry.SPECS):
            continue
        spec = schema.get("properties", {})
        args = {}
        for key, value in parameters:
            kind = (spec.get(key) or {}).get("type")
            try:
                args[key] = (value if not isinstance(value, str) else int(value) if kind == "integer"
                             else json.loads(value) if kind == "array" else value)
            except ValueError:
                args[key] = value
        calls.append((name, json.dumps(args)))
    return calls


def json_object(body: str) -> dict:
    """The body of a tagged call when it is a JSON object, else {}."""
    try:
        found = json.loads(body.strip())
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def repair_args(args):
    """The arguments a late-closed string swallowed, put back where they belong; anything else as it came."""
    if not isinstance(args, dict):
        return args
    for key, value in args.items():
        spilled = SPILLED.match(value) if isinstance(value, str) else None
        if spilled:
            tail = spilled.group(3).rstrip().removesuffix("}")
            try:
                return {**args, key: spilled.group(1), **json.loads(f'{{"{spilled.group(2)}":{tail}}}')}
            except ValueError:
                return args
    return args


def subject_of(args: dict) -> str:
    """What a call was about, for the event line and the compacted view: the first argument that names a thing."""
    if args.get("pattern") and args.get("path"):
        # search_repo with a path: the path alone printed eight searches of run 089f42c5 without what they looked for.
        return f"{args['pattern']} in {args['path']}"
    return next((str(args[k]) for k in ("path", "pattern", "name", "question", "table", "subject", "paths")
                 if args.get(k)), "")


class Engine(FinishGates, Tracking):
    defer_postmortem = False
    pending = None  # the thread closing the last deferred episode

    def __init__(self, on_event=None, defer_postmortem=False):
        self.defer_postmortem = defer_postmortem
        self.llm = backend()
        light = os.environ.get("AGENT_MODEL_LIGHT")
        # classify, understand, the commit groups and postmortem are one line to three; the judge and researcher keep the main
        # model. Fixed, not AGENT_EFFORT: that is the experiment's arm and must not move them. Low: understand wrote 556
        # tokens and took 9 s of run a3 for one line of JSON, with every run waiting for it.
        self.light = backend(light, effort="low") if light else self.llm
        self.on_event = on_event or (lambda kind, text: None)
        self.session = str(uuid.uuid4())  # the REPL reuses one Engine: its episodes share a session

    def run(self, instruction: str, resume: dict | None = None, approve: bool = True, approval=None, on_planned=None) -> dict:
        """approve=False stops a writing family after its plan step (planner.PLAN_STEP) with result `planned`: the user
        reads the plan and builds on with --resume. With `approval` (a callable taking the trace id) the run instead
        records the planned episode, hands it to `on_planned` and waits: "ok" builds on in the same session, other words
        revise the plan, None ends the run as planned. The REPL and the evals keep the default and run through."""
        # The approval (--resume, same instruction) continues the run it approves: one trace in Phoenix and one
        # trace id in the log. Run 4dff51e8 planned and run 6f26f9ac built, and the user read two of each.
        parent = None
        # A revised plan (new words on a planned episode) stays on the plan's trace too, and so do the commits or
        # the pull request typed after its build: one lineage per task.
        if resume and resume.get("span_id") and (instruction == resume["instruction"] or resume.get("result") == "planned"
                                                 or planner.follows_build(instruction, resume) is not None):
            parent = trace.set_span_in_context(trace.NonRecordingSpan(trace.SpanContext(
                int(resume["trace_id"], 16), int(resume["span_id"], 16), is_remote=True,
                trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED))))
        with using_session(self.session), telemetry.tracer().start_as_current_span(
                "run", context=parent, openinference_span_kind="agent") as span:
            span.set_input(instruction)
            try:
                episode = self._run(instruction, resume, approve, approval, on_planned)
            except KeyboardInterrupt:
                # _run records the episode and re-raises, so without this the span carries no
                # attribute at all and an interrupted run reads exactly like a crashed one (239d70be).
                span.set_output("stopped (interrupted)")
                span.set_attribute("stop_reason", "interrupted")
                raise
            span.set_output(f"{episode['result']} ({episode['stop_reason']})")
            span.set_attributes({"family": episode["family"], "rounds": episode["rounds"],
                                 "stop_reason": episode["stop_reason"],
                                 "unchecked": json.dumps(episode["unchecked"])})
            return episode

    def _run(self, instruction: str, resume: dict | None = None, approve: bool = True, approval=None, on_planned=None) -> dict:
        started = time.monotonic()
        tracker = BudgetTracker()
        history = [{"role": "user", "content": instruction}]
        family, steps, recalled, plan = "", [], [], None
        # The same instruction again (the approval, or a retry after the budget) continues the recorded episode.
        # New words on a planned episode of a writing family revise its plan on the same trace (revising): plans
        # 49125e2c, 8ed23ed6 and 3d14e304 were three runs from zero for one task, 38, 56 and 82 files read.
        revising = bool(resume) and instruction != resume["instruction"] and resume.get("result") == "planned" \
            and resume.get("family") in WRITING_FAMILIES
        # "pr" or "commits" typed on a finished build (the report's Next line): the commit family over what it wrote.
        after_build = planner.follows_build(instruction, resume)
        prior = resume if resume and (instruction == resume["instruction"] or revising or after_build is not None) else None
        try:
            system = prompts.get("system", ERP_ROOT=os.environ["ERP_ROOT"])
            # classify waits ~3 s on its own process (trace 6486630e: 3.64 s, then recall 1.68 s, then the
            # session boot inside chat 1): recall, the boot and the graph check need no family, so they run under it.
            # understand() reads the instruction alone, so it runs beside classify instead of after it (6.7 s in series
            # in run 80f36044); its reading is used only when the family writes, and discarded otherwise.
            declared = re.match(r"\s*(\w+)\s*:", instruction)
            fresh_task = (not resume and planner.follows_build(instruction, resume) is None
                          and not planner.wants_pr(instruction, resume)
                          and not (declared and declared.group(1).lower() in planner.FAMILIES
                                   and declared.group(1).lower() not in WRITING_FAMILIES))
            with ThreadPoolExecutor(3) as pool:
                pending = pool.submit(contextvars.copy_context().run, semantic.recall, instruction)
                freshness = pool.submit(contextvars.copy_context().run, self._refresh_stale_graph)
                reading = pool.submit(contextvars.copy_context().run, planner.understand, self.light, instruction) \
                    if fresh_task else None
                if hasattr(self.llm, "warm"):
                    self.llm.warm(system)
                family = planner.family_for(self.light, instruction, resume)
            recalled = pending.result()
            self.on_event("note", freshness.result())
            self._start_corpus_refresh()
            if family is None:
                family = "bug"
                self.on_event("note", "classifier reply unparseable; assuming family=bug")
            plan = planner.build_plan(family, pr=planner.wants_pr(instruction, resume))
            steps = plan.steps
            plan.instruction = tracker.instruction = instruction
            if plan.pr:
                source = resume["instruction"] if after_build is not None else re.sub(r"^\s*pr:\s*", "", instruction, flags=re.I)
                plan.branch = planner.branch_name(source, (prior or {}).get("trace_id") or format_trace_id(
                    trace.get_current_span().get_span_context().trace_id))
            if family in WRITING_FAMILIES and reading is not None:
                try:
                    plan.understood = reading.result()
                except (httpx.HTTPError, LLMError):
                    plan.understood = None  # the reading helps the plan; the run answers without it
                self.on_event("note", "understood: " + (planner.understood_line(plan.understood) or "unparseable; skipped"))
            plan.forbidden = planner.forbidden_paths(plan.understood, instruction)
            if plan.forbidden:
                self.on_event("note", "forbidden by the instruction: " + ", ".join(sorted(plan.forbidden)))
            if after_build is not None:
                # The build's report is the context the commits and the pull request are written from; its files
                # are the scope, so the user's own changes in the tree stay out of every commit.
                written = resume.get("written") or []
                report = next((s["evidence"] for s in reversed(resume["steps"]) if s["status"] == "done" and s["evidence"]), "")
                history[0]["content"] = (f"{instruction}\n\nThe build this run records (trace {resume['trace_id'][:8]}) "
                                         f"answered the instruction:\n{resume['instruction']}\n\nand reported:\n{report}\n\n"
                                         f"Review and commit only the files it wrote: {', '.join(written)}.")
                tracker.commit_scope = set(written)
                tracker.written_before = set(written)
            elif prior and not revising:
                # A run that spent its budget leaves its finished steps' evidence in the episode; the
                # next attempt starts where it stopped instead of paying for locate twice (878d3cd9: 31 rounds).
                done = {s["name"]: s["evidence"] for s in resume["steps"] if s["status"] == "done"}
                for step in plan.steps:
                    if step.name in done:
                        step.status, step.evidence = "done", done[step.name]
                # Run 20261107-123610: item 11 could not close because two of its three files were written by the
                # run before; the earlier writes complete items, the gates still judge only this run's.
                tracker.written_before = set(resume.get("written") or [])
                if resume.get("items") is None:
                    # An episode recorded before items existed (3d14e304): its plan is the plan step's evidence, and
                    # what it wrote says which items are done.
                    plan.items = planner.items(done.get(planner.PLAN_STEP.get(family, ""), ""), family)
                else:
                    plan.items = [planner.PlanItem(**i) for i in resume["items"]]
                planner.refresh_items(plan, tracker)
                plan.understood = resume.get("understood")
                # What the plan run read: the review's neighbours come from it; an edit still needs its own read.
                tracker.read_before = set(resume.get("files_read") or []) | set(resume.get("ranges_read") or [])
                if planner.pending_items(plan):
                    # The build stopped with plan items unwritten: it continues at them, not at the report.
                    for step in plan.steps:
                        if step.name in planner.REOPENED_STEPS:
                            step.status = "pending"
            elif revising:
                earlier = "\n".join(s["evidence"] for s in resume["steps"] if s["status"] == "done" and s["evidence"])
                history[0]["content"] = (f"{instruction}\n\nThe plan an earlier run (trace {resume['trace_id'][:8]}) wrote "
                                         f"for a related instruction:\n{earlier}\nRevise it for the instruction above: keep "
                                         "the steps that stand, add what it names, keep the Discarded lines that still "
                                         "hold, and write the whole revised plan as this step's evidence.")
                plan.understood = resume.get("understood")
                # Its files are read already: owed again, the gate would have them re-read for nothing.
                tracker.files_read.update(resume.get("files_read") or [])
                tracker.ranges_read.update(resume.get("ranges_read") or [])
                tracker.seen_paths.update(resume.get("files_read") or [])
            elif resume:
                # A new instruction on an old trace continues the answer, not the plan: with every step
                # marked done, trace 2be4e835 re-printed the old evidence after 0 rounds.
                earlier = "\n".join(s["evidence"] for s in resume["steps"] if s["status"] == "done" and s["evidence"])
                history[0]["content"] = (f"{instruction}\n\nAn earlier episode (trace {resume['trace_id'][:8]}) answered "
                                         f"a related question with:\n{earlier}\nExtend it: do not repeat its claims; "
                                         "read and cite the files it did not.")
            for step in plan.steps:
                self.on_event("plan", f"{step.name}: {step.goal}")
            if family in WRITING_FAMILIES:
                tracker.baselines.start_tsc()
                if plan.items:
                    tracker.size_for(len(planner.pending_items(plan)))
                    tracker.item_started_at = tracker.rounds
                    self.on_event("note", f"plan items: {planner.items_line(plan)}; budget {tracker.rounds_left()} more rounds")

            guidance = prompts.get(f"family-{family}")
            if family in PROVEN_FAMILIES and not resume:
                guidance += "\n\n" + planner.test_map()
                tracker.owes_listings = False
            if recalled:
                guidance += "\n\nLessons from earlier episodes (nearest first):\n" + "\n".join(
                    f"- {r['content']} ({r['source']})" for r in recalled)
                self.on_event("note", f"recalled {len(recalled)} lessons")
            # Trace c615c360: the lesson named the one file the answer cited, and reading it cost a
            # round (1.81 s chat + 0.66 s tools, and 8k tokens re-sent in the next).
            seeded = self._seed_question(instruction, recalled, history, tracker) if family == "question" and not resume else []
            if seeded:
                guidance += ("\n\nRun for you before your first reply, because the question or a lesson names them, in this "
                             "order: " + ", ".join(seeded) + ". Their results follow the question; do not read them again. "
                             "When they answer the question, finish_step in your first reply; otherwise they are where "
                             "to start, not the whole answer: search for what the question names beyond them.")
            elif prior and not revising and after_build is None and planner.pending_items(plan):
                # The approved plan names the files the build edits and the patterns it follows; the plan run read them
                # all, and the build of run b7162acf read 48k of those 54k characters again over 17 rounds.
                seeded = self._seed_plan(history, tracker, plan)
                if seeded:
                    guidance += ("\n\nRun for you before your first reply, because the approved plan names them: "
                                 + ", ".join(seeded) + ". Their results follow the instruction; do not read them again: "
                                 "edit what the plan says and write what it marks new.")
            stop_reason = "completed"
            replanned = False
            i = next((k for k, s in enumerate(plan.steps) if s.status != "done"), len(plan.steps))
            while i < len(plan.steps):
                step = plan.steps[i]
                if step.name in planner.BUILD_STEPS and (missing := self._tooling_missing(plan)):
                    # --resume of such a plan with the tooling still absent: the same stop, before a round is spent.
                    tracker.blocked = missing
                    self.on_event("note", f"plan ready, not built: {missing}")
                    stop_reason = "awaiting approval"
                    break
                step.status = "running"
                self.on_event("step", f"-> {step.name}")
                if step.name == "fix" and family in PROVEN_FAMILIES and tracker.rounds and not tracker.plan_trace \
                        and not prior and hasattr(self.llm, "restart") and planner.pending_items(plan):
                    seeded = self._fresh_build(history, tracker, plan)
                    system = prompts.get("build", ERP_ROOT=os.environ["ERP_ROOT"])
                    guidance = ("The lines the plan cites are read below: do not read them again. There is no search here."
                                + (" The existing tests are read-only for a bug; the only new file you may create is a test."
                                   if family == "bug" else ""))
                if step.name in REBASE_STEPS and hasattr(self.llm, "rebase"):
                    # Run b7162acf's verify ran 7 chats at 108-117k tokens each on a session that held every file read
                    # and every edit of the build; the report needs the gates' lines, which the plan state carries.
                    rebased = self.llm.rebase(history, step.name)
                    if rebased:
                        self.on_event("note", f"session rebased at {step.name}: {rebased[0]} → {rebased[1]} chars")
                with telemetry.tracer().start_as_current_span(step.name, openinference_span_kind="chain") as span:
                    span.set_input(step.goal)
                    if step.auto:
                        outcome = self._run_auto(step, history, tracker, plan)
                    else:
                        boundary, replanned = self._boundary(history, seeded, replanned), False
                        outcome = self._run_step(step, plan, history, tracker, system, guidance, boundary)
                        seeded = []
                    span.set_output(outcome)
                if outcome == "done":
                    if step.auto and step.name == "reproduce" and family == "bug" and not resume and tracker.failing_tests:
                        # The red test and the file it exercises are in the transcript before diagnose's first reply.
                        seeded = self._seed_bug(history, tracker)
                        if seeded:
                            guidance += ("\n\nRun for you after reproduce, because the failing test names them: "
                                         + ", ".join(seeded) + ". Their results follow the suite output; do not read them "
                                         "again. The cause is in the file the test exercises unless what you read says "
                                         "otherwise: start there, not at the suite's other files.")
                    if step.no_change:
                        # No file the tools can write holds the cause: nothing is left to fix or to verify.
                        for rest in plan.steps[i + 1:]:
                            rest.status = "skipped"
                        for item in planner.pending_items(plan):
                            item.status, item.reason = "skipped", "no source change"
                        self.on_event("note", "no source change: " + ", ".join(s.name for s in plan.steps[i + 1:])
                                      + " skipped")
                        break
                    if step.name == planner.PLAN_STEP.get(plan.family) and (missing := self._tooling_missing(plan)):
                        # The plan is the answer, unbuilt: run 4dd8ee02 built on ($0.24 more) to pause at gates that could
                        # never run, as preflight had said in its first line.
                        tracker.blocked = missing
                        self.on_event("note", f"plan ready, not built: {missing}")
                        stop_reason = "awaiting approval"
                        break
                    if not approve and (resume is None or revising) and step.name == planner.PLAN_STEP.get(plan.family):
                        # The plan is written; nothing is until the user says so. With an approval callable the run
                        # waits here and builds on in the same session (run 80f36044's build, a second process, re-read
                        # 10 of the plan's files over 7 rounds); without one it ends and --resume <trace> builds on.
                        answer, waited, planned = self._await_approval(instruction, family, plan, tracker, started, history,
                                                                       recalled, prior, approval, on_planned)
                        started += waited
                        if answer is None:
                            if planned is not None:
                                return planned  # recorded already while the run waited; nothing changed since
                            stop_reason = "awaiting approval"
                            break
                        if answer != "ok":
                            # New words on the plan: revise it in the same session, then wait again.
                            history.append({"role": "user", "content": (
                                f"Revise the plan: {answer}\nKeep the steps that stand, add what it names, keep the "
                                "Discarded lines that still hold, and write the whole revised plan as this step's evidence.")})
                            step.status = "pending"
                            revising = True
                            self.on_event("note", "plan revision requested: " + answer[:120])
                            continue
                    i += 1
                    continue
                step.status = "failed"
                if step.name in ("fix", "delete") and "budget spent" in outcome and plan.items:
                    # The budget ran out mid-build (items unwritten, or a replanned fix of the red suite): not a
                    # failure, a pause. The episode keeps the items' state and --resume continues at fix.
                    step.status = "pending"
                    stop_reason = f"paused ({outcome}; {planner.items_line(plan)})"
                    trace_id = (prior or {}).get("trace_id") or format_trace_id(
                        trace.get_current_span().get_span_context().trace_id)
                    self.on_event("note", f"paused: {planner.items_line(plan)}; continue with --resume {trace_id[:8]}")
                    break
                # A gate that cannot run, or a reviewer that cannot answer, is not fixed by another fix pass.
                target = None if outcome.startswith(("gates unavailable", "review unavailable")) \
                    else replan.replan(plan, step, tracker, outcome, history)
                if target is None and step.name == "gates":
                    trace_id = (prior or {}).get("trace_id") or format_trace_id(
                        trace.get_current_span().get_span_context().trace_id)
                    stop_reason = self._pause_gates(step, plan, tracker, outcome, trace_id)
                    break
                if target is None:
                    stop_reason = outcome
                    break
                self.on_event("plan", f"replan {tracker.replans[step.name]}: back to {target}")
                replanned = True
                i = next(k for k, s in enumerate(plan.steps) if s.name == target)
        except (httpx.HTTPError, LLMError) as exc:
            # The episode is the only record of the run; a provider error must not lose it.
            return self._episode(instruction, family, steps, "llm error", tracker, started, history, str(exc), recalled, prior,
                                 plan=plan)
        except KeyboardInterrupt:
            # Ctrl+C, and SIGHUP/SIGTERM through cli.interrupt_on_signals: record the run, then unwind.
            self._episode(instruction, family, steps, "interrupted", tracker, started, history, recalled=recalled, prior=prior,
                          plan=plan)
            raise
        finally:
            for backend_ in {id(self.llm): self.llm, id(self.light): self.light}.values():
                if hasattr(backend_, "close"):
                    backend_.close()
        return self._episode(instruction, family, plan.steps, stop_reason, tracker, started, history, recalled=recalled,
                             prior=prior, plan=plan)

    @staticmethod
    def _tooling_missing(plan) -> str:
        """Why the plan cannot be built yet, or "": it writes under frontend/ and the frontend that declares its tooling
        (package.json) has none installed, so tsc, eslint and vitest could only answer "not installed" and the gates
        would pause the build after it was paid for. A plan that writes only api/ owes no frontend gate."""
        targets = [target for item in plan.items for target in item.targets if layout.in_frontend(target)]
        if not targets or node.tsc_installed() or not (files.frontend_root() / "package.json").is_file():
            return ""
        return (f"{layout.FRONTEND_DIR}/ has no node_modules/.bin/tsc and the plan writes {targets[0]}: tsc, eslint and "
                f"vitest cannot judge it. Run npm ci in {os.path.join(os.environ.get('ERP_ROOT', ''), layout.FRONTEND_DIR)}, "
                "then --resume")

    def _pause_gates(self, step, plan, tracker, outcome: str, trace_id: str) -> str:
        """The gates still refuse after the replans: the run pauses at them, like a budget spent in fix (--resume runs
        them again). Until 2026-11-16 the step was marked done and the episode "success" with the suite red: run
        b1a595b7 ended `result: success`, offered commits, and its report carried "ruby exited 1" as a footnote."""
        step.status = "pending"
        items = planner.items_line(plan)
        self.on_event("note", f"paused: {outcome}; continue with --resume {trace_id[:8]}")
        return f"paused (gates: {outcome}" + (f"; {items})" if items else ")")

    def _run_step(self, step, plan, history, tracker, system, guidance, boundary=0) -> str:
        rejected, refusals = "", []
        began = tracker.rounds
        while True:
            reason = tracker.exhausted()
            if reason:
                return reason
            tracker.start_round()
            # Trace 878d3cd9 spent 31 of 40 rounds in locate: nothing the model saw said how many it had.
            # Apart from the plan block, which the CLI backend holds back while it is unchanged.
            # Guidance (the family prompt and the lessons) never changes in a run; the status does with every step.
            # One block, the status change re-sent the guidance each time (four times in trace 0d3684f7).
            messages = [{"role": "system", "content": system},
                        {"role": "system", "content": guidance},
                        {"role": "system", "content": self._plan_state(plan, step, tracker)},
                        {"role": "system", "content": f"Round {tracker.rounds} of {tracker.max_rounds}."
                         + self._research_line(self._research_left(step, plan, tracker, began))
                         + self._plan_status(plan, step, tracker)}]
            messages.extend(working.compact(history, boundary))
            research_over = self._research_left(step, plan, tracker, began) < 0
            offered = registry.tools_for_step(step.name, kept=step.name in tracker.kept_evidence, one_area=self._one_area(plan),
                                              gates_later=not tracker.replans,
                                              bounded=self._research_left(step, plan, tracker, began) < PLAN_ROUNDS + 1)
            message, _ = self.llm.chat(messages, [t for t in offered if t["function"]["name"] == "finish_step"]
                                       if research_over else offered)
            calls = message.get("tool_calls") or []
            if not calls:
                calls = [{"id": f"text_{i}", "type": "function",
                          "function": {"name": name, "arguments": arguments}}
                         for i, (name, arguments) in enumerate(text_calls(message.get("content") or ""))]
            if not calls:
                calls = prose_finish(step, plan.family, message.get("content") or "") or []
                if calls:
                    self.on_event("note", "prose reply taken as finish_step")
            if not calls:
                content = message.get("content") or ""
                # A block whose JSON never closed parses as no call at all, and the generic nudge sent
                # the model hunting for the wrong mistake: round 38 of trace 878d3cd9 was spent this way.
                nudge = ("A <function=...> block was there but no arguments could be read from it: the JSON "
                         "must open and close on the same block. Write the call again."
                         if "<function=" in content else
                         "Use one of the provided tools, or finish_step when the goal is met.")
                history.append({"role": "assistant", "content": content})
                history.append({"role": "user", "content": nudge})
                tracker.end_round()
                continue
            # The same call twice in one reply (experiment 46, add_scope_product: four pairs in its first reply)
            # would put its result in the transcript twice; the first copy stands for both.
            calls = list({(c["function"]["name"], c["function"]["arguments"]): c for c in reversed(calls)}.values())[::-1]
            history.append({"role": "assistant", "content": message.get("content") or "",
                            "tool_calls": calls})
            done = False
            blocked = False
            repeated = False
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = repair_args(json.loads(call["function"]["arguments"] or "{}"))
                except json.JSONDecodeError:
                    args = None
                if name == "finish_step":
                    args = args or {}
                    verdict = (self._settle_reproduce(step, args, plan, tracker)
                               or self._accept_finish(step, args, tracker, plan.family, plan))
                    if verdict is True:
                        step.status = "done"
                        step.evidence = self._final_evidence(step, args, tracker)
                        step.notes = args.get("notes") or ""
                        step.no_change = (args.get("no_change") or "").strip()
                        if step.no_change:
                            step.evidence += "\n\n" + step.no_change  # what to run instead is part of the answer
                        if step.name == planner.PLAN_STEP.get(plan.family):
                            # The approved plan as data: the build is accounted item by item from here on.
                            plan.items = planner.items(step.evidence, plan.family)
                            tracker.size_for(len(planner.pending_items(plan)))
                            tracker.item_started_at = tracker.rounds
                            if plan.items:
                                self.on_event("note", f"plan items: {planner.items_line(plan)}; "
                                                      f"budget {tracker.rounds_left()} more rounds")
                        tracker.note_step_done()
                        done = True
                        # A confirm closed with no_change names a caller the graph missed: the same stop as impact's.
                        blocked = blocked or (step.name == "confirm" and bool(step.no_change))
                        if blocked:
                            # The plan this confirm wrote is not built: its items are not pending work (trace db2c2052).
                            for item in planner.pending_items(plan):
                                item.status, item.reason = "skipped", "dependents found"
                        content = "Step accepted."
                        self.on_event("step", f"<- {step.name} done")
                    else:
                        content = f"Step not accepted yet: {verdict}"
                        self.on_event("note", f"{step.name} not accepted: {verdict}")
                        refusals.append(verdict)
                        tracker.rejections.append(verdict)  # the episode's record: the postmortem judges from it
                        # evals/traces.py reads the rejections back from here. It cannot read them off
                        # the chat spans: the CLI backend records what it sent, which is plain text and
                        # only the round's delta, so earlier rounds' rejections are not in the last one.
                        trace.get_current_span().set_attribute("finish_rejected", json.dumps(refusals))
                        # 62 episodes: after a rejection the model called a tool 13 times and repeated
                        # the same rejection twice; neither repeat was ever accepted afterwards.
                        repeated = verdict == rejected
                        rejected = verdict
                        # Dependents are a fact of the graph, not something more rounds can change.
                        blocked = step.name == "confirm" and bool(self.target_impact(tracker, plan))
                elif args is None:
                    content = "ERROR: the arguments were not valid JSON"
                elif research_over:
                    content = "ERROR: research is over: write the plan with finish_step, and name what you did not read in Discarded"
                elif why := refused(plan.family, name, args, plan.forbidden, red_suites(tracker), tracker.created):
                    content = f"ERROR: {why}"
                elif name == "edit_file" and args.get("path") not in tracker.files_read | tracker.ranges_read:
                    # The finish gates check reads after the fact; this stops the blind edit itself. A range read
                    # counts: edit_file matches `old` exactly once or refuses, and run dcc41ecc read jsonApi.ts
                    # (1,930 lines) in 7 windows for one edit after diagnose had shown the lines.
                    content = (f"ERROR: read {args.get('path')} with read_file before editing it; "
                               "edits to files this run has not read are refused")
                else:
                    surfaced = set(tracker.surfaced)
                    args = self._read_args(name, args, plan, step, tracker)
                    if name in SUITES:
                        self._join_reproduce(plan, history, tracker)
                    if name in ("edit_file", "write_file", "remove_method"):
                        self._keep_before(args.get("path", ""), tracker)
                    result = registry.dispatch(name, args, step.name, llm=self._backend_for(name))
                    rejected = ""  # a tool ran: the next rejection is a fresh one, not a repeat
                    self._track(name, args, result, tracker)
                    planner.refresh_items(plan, tracker)
                    # Green, a suite's output is its count: run a5's two new tests sent back 6,538 tokens of log.
                    green = TEST_SUMMARY.search(result.content) if name in SUITES and result.ok else None
                    content = (green.group(0) if green else result.render() + self._owed_note(step, tracker, surfaced)
                               + self._baseline_note(name, result, tracker))
                    # Without the subject, sixteen distinct reads in one step print as the same line
                    # and exploration is indistinguishable from a stuck loop (run 20260920-203815).
                    self.on_event("tool", self._tool_line(name, args, result, tracker))
                history.append({"role": "tool", "tool_call_id": call.get("id", name),
                                "name": name, "subject": subject_of(args or {}), "content": content})
            if tracker.owed_reads:
                self._read_owed(history, tracker)
            tracker.end_round()
            if not done and self._close_build(step, plan, history, tracker):
                return "done"
            if blocked:
                return "dependents found"
            if done:
                return "done"
            if repeated:
                return f"finish rejected twice: {rejected}"

    def _close_build(self, step, plan, history, tracker) -> bool:
        """The first pass of a bug's or an add's fix closes itself once every item is written: the harness runs the new
        tests and, green, writes fix's evidence from the items. Run a5 paid two rounds after its last write to run two tests
        and restate the plan. A red test stays in the transcript and the model goes on."""
        if (step.name not in planner.BUILD_STEPS or plan.family not in PROVEN_FAMILIES or tracker.replans or not plan.items
                or planner.pending_items(plan)):
            return False
        tests = sorted(p for p in tracker.written if layout.is_test(p))
        runs = [(name, {"paths": paths}) for name, paths in
                (("run_tests", [p for p in tests if layout.in_api(p)]), ("run_vitest", [p for p in tests if layout.in_frontend(p)]))
                if paths]
        if not runs:
            return False
        # The checks the gates would send back, beside the tests: run a9's gates found a type the build had not changed
        # and the replan cost a second fix and gates pass (38 s). Accepted here, the gates do not run them again.
        ts_files = sorted(p for p in tracker.written if layout.in_frontend(p) and p.endswith((".ts", ".tsx")))
        ruby_files, _ = self._ruby_files(tracker)
        new_ruby = [p for p in ruby_files if p in tracker.created]
        if new_ruby and not tracker.rubocop_ok:
            # Style in a file the run created is the project's to settle, not a round's: run a10 spent two replans on the
            # quotes of its new test. Only safe corrections (-a), only files nobody else wrote.
            ruby.run_rubocop(new_ruby, autocorrect=True)
        checks = ([("run_tsc", {"paths": ts_files})] if ts_files and not tracker.tsc_ok and node.tsc_installed() else []) \
            + ([("run_eslint", {"paths": ts_files})] if ts_files and not tracker.eslint_ok else []) \
            + ([("run_rubocop", {"paths": ruby_files})] if ruby_files and not tracker.rubocop_ok else [])
        self._join_reproduce(plan, history, tracker)
        results = self._dispatch_gates(runs + checks, history, tracker, "gates", parallel=True)
        accepted = {"run_tsc": tracker.tsc_ok, "run_eslint": tracker.eslint_ok, "run_rubocop": tracker.rubocop_ok}
        if not all(result.ok or accepted.get(name) for (name, _), result in zip(runs + checks, results, strict=True)):
            history.append({"role": "user", "content": "The checks above are red: fix what they name in the files you "
                                                       "wrote; they run again when your next reply ends."})
            return False
        step.status = "done"
        step.evidence = "\n".join(f"{item.n}. {', '.join(item.targets)} - written; " + item.text
                                   for item in plan.items if item.status == "done")
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done: every item written, its new tests green")
        return True

    @staticmethod
    def _research_left(step, plan, tracker, began: int) -> int:
        """Rounds of research left to this plan step, this one not counted; past the last it is negative."""
        understood = plan.understood or {}
        if plan.family not in PROVEN_FAMILIES or step.name != planner.PLAN_STEP.get(plan.family) or understood.get("all") \
                or planner.ALL_OF_IT.search(plan.instruction or ""):
            return PLAN_ROUNDS
        return PLAN_ROUNDS - (tracker.rounds - began)

    @staticmethod
    def _research_line(left: int) -> str:
        if left > 1:
            return ""
        return (" Last round of research: ask for everything still missing in this one reply." if left == 1
                else " Research is over: this reply is finish_step with the plan.")

    @staticmethod
    def _read_args(name, args, plan, step, tracker) -> dict:
        """A long file the plan step or a bug's fix asks for whole answers first with its outline; asked again, it comes
        whole. Not in a question: its answer stands on what it read. Run a3 read a 750-line view in fix to edit one line."""
        outlined_here = step.name == planner.PLAN_STEP.get(plan.family) or (step.name == "fix" and plan.family in PROVEN_FAMILIES)
        if name != "read_file" or plan.family not in WRITING_FAMILIES or not outlined_here:
            return args
        path = args.get("path", "")
        start = int(args.get("start_line") or 1)
        if start > 1 and not args.get("end_line"):
            return {**args, "end_line": start + PLAN_WINDOW - 1}
        if (args.get("end_line") or path in tracker.outlined or layout.is_test(path)
                or path.rsplit("/", 1)[-1] in plan.instruction or not files.long_enough_for_outline(path)):
            return args
        tracker.outlined.add(path)
        return {**args, "outline": True}

    def _fresh_build(self, history, tracker, plan) -> list[str]:
        """The plan is the build's context: a new session with the instruction, the approved plan and the lines it cites.
        Run e6ff15da's build sent 580,000 cached tokens over five rounds, nearly all of them what the plan had read to
        decide. REBASE_STEPS replayed that transcript compacted and cost more than it saved (run 80f36044); this drops it."""
        tracker.plan_trace = list(history)
        del history[1:]
        tracker.outlined.clear()  # the session that saw those outlines is gone
        self.llm.restart()
        self.on_event("note", "build in a session of its own")
        return self._seed(history, tracker, [("read_file", args) for args in planner.cited_windows(plan)[:PLAN_SEEDS]],
                          "cited by the approved plan")

    @staticmethod
    @staticmethod
    def _keep_before(path: str, tracker):
        """The file as it was before the run's first write: what proof puts back. HEAD is not it on a tree already dirty,
        as an eval's injected mutation."""
        if path not in tracker.pre_write:
            target = files.resolve(path)
            tracker.pre_write[path] = target.read_text(errors="replace") if target is not None and target.is_file() else None

    def _prove(self, tracker, family: str) -> str:
        """Every executable file the run wrote is put back, and a test must notice (engine/proof.py). The first time one
        does not, fix hears it; after that it is the report's: a line no test can reach is not worth a third pass."""
        if family not in PROVEN_FAMILIES or os.environ.get("AGENT_PROOF", "on") == "off" or tracker.proof_at == tracker.writes:
            return ""
        tracker.proof_at = tracker.writes
        before = {path: tracker.pre_write[path] if path in tracker.pre_write else proof.text_at(path)
                  for path in tracker.written}
        # A test red before the run cannot tell that a file is needed: among the known tests it made every file
        # "fail a test when put back" (gates._judge_red accepts such a red; the proof must not lean on it).
        predates = {test for s in tracker.test_summaries for test in s.get("predates") or ()}
        checks = proof.prove(sorted(tracker.written), before,
                             tuple(test for test in tracker.failing_tests if test not in predates))
        for check in checks:
            self.on_event("note", f"proof: {check.path} red without the change ({check.said})" if check.red
                          else f"proof: {check.path} no test fails without it ({check.said})")
        tracker.proof_survivors = [check.path for check in checks if not check.red]
        if checks:
            tracker.gates["proof"] = f"{len(checks) - len(tracker.proof_survivors)} of {len(checks)} files fail a test when put back"
        if not tracker.proof_survivors or tracker.proof_nudged:
            return ""
        tracker.proof_nudged = True
        return ("proof: every test stays green with these files put back as they were: " + ", ".join(tracker.proof_survivors)
                + ". write_file a new test for each that fails without its change and exercises the real code, not a value a "
                "fixture injects; or finish_step with a notes line `gates: <why>` when no test can reach it")

    def _start_reproduce(self, step, tracker) -> str:
        """Both suites behind the plan: nothing the instruction says is red, so diagnose has nothing to wait for. A red
        one reopens the plan at its finish (_settle_reproduce)."""
        pool = ThreadPoolExecutor(len(SUITES))
        tracker.reproducing = [(name, pool.submit(contextvars.copy_context().run, registry.dispatch, name, {}, step.name))
                               for name in SUITES]
        pool.shutdown(wait=False)
        step.status, step.evidence = "done", "both suites are running behind the plan; a red one reopens it"
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} behind the plan")
        return "done"

    def _settle_reproduce(self, step, args, plan, tracker) -> str:
        """Before the plan closes: what the suites behind it said. Green is a line in reproduce's evidence, with nothing in
        the transcript; red refuses the plan once, with the failing tests read for the model."""
        if not tracker.reproducing or step.name != planner.PLAN_STEP.get(plan.family):
            return ""
        if not all(future.done() for _, future in tracker.reproducing):
            # Still running: the plan is not held for it (run 9e6bcfde waited 48 s). It is joined before the next suite
            # starts, since two Rails runs share the test databases (_join_reproduce).
            return ""
        outcomes = self._reproduced(plan, tracker)
        red = [result for _, result in outcomes if result.error == "the suite is red"]
        if not red:
            return ""
        tracker.kept_evidence[step.name] = (args.get("evidence") or "").strip()
        tracker.owed_reads += [{"path": path} for path in tracker.failing_tests[:FAILING_TESTS]
                               if (target := files.resolve(path)) is not None and target.is_file()]
        return ("the suites running behind the plan came back red: " + (tracker.last_failure or "a suite is red")
                + ". The failing tests are read for you below. A red test your fix turns green is its gate: rewrite the "
                "plan without a new test for that file. A red this task did not name is the project's: say so in notes "
                "and reply with finish_step; if it changes the cause, rewrite the plan. Your evidence is kept")

    def _reproduced(self, plan, tracker) -> list:
        """Join the suites behind the plan and track what they said; reproduce's evidence is their SUMMARY lines."""
        outcomes = [(name, future.result()) for name, future in tracker.reproducing]
        tracker.reproducing = []
        known = len(tracker.test_summaries)
        for name, result in outcomes:
            self._track(name, {}, result, tracker)
            self.on_event("tool", f"{name} ok={result.ok} {result.duration:.1f}s {result.error}".replace("  ", " "))
        for summary in tracker.test_summaries[known:]:
            # They ran on the tree before any write: never the gates' fresh suite. Run a10's gates took this 71 s run, joined
            # after the build's edits, for the suite of the new code and never ran it.
            summary["writes_at"] = -1
            summary["before_run"] = True
        lines = [f"{s.get('suite', 'rails')}: SUMMARY runs={s['runs']} failures={s['failures']} errors={s['errors']}"
                 for s in tracker.test_summaries if s.get("before_run")] + [
            f"{name}: {why}" for name, why in tracker.runner_errors.items()]
        next(s for s in plan.steps if s.name == "reproduce").evidence = "\n".join(lines)
        return outcomes

    def _join_reproduce(self, plan, history, tracker):
        """Before any suite runs after the plan: the suites behind it end first. A red one is the project's unless the
        build's tests say otherwise; the model hears it once, as a message."""
        if not tracker.reproducing:
            return
        outcomes = self._reproduced(plan, tracker)
        red = [name for name, result in outcomes if result.error == "the suite is red"]
        if red:
            history.append({"role": "user", "content": (
                "Before this change the suites were already red (" + ", ".join(red) + "): " + (tracker.last_failure or "")
                + ". A red the task did not name is the project's: when the gates report it, finish_step with a notes line "
                "`gates: <why>`.")})

    def _read_owed(self, history, tracker) -> list[str]:
        """The files a coverage refusal named, read into the transcript as a round the model asked for."""
        # Not owed a listing, the plan is owed the shape of what the graph says depends on it, not its text.
        seeds = [("read_file", {**args, "outline": True} if not tracker.owes_listings and not args.get("end_line")
                  and files.long_enough_for_outline(args["path"]) else args) for args in tracker.owed_reads]
        tracker.owed_reads = []
        return self._seed(history, tracker, seeds, "listed and left unread")

    @staticmethod
    def _one_area(plan) -> bool:
        """The instruction covers one area (understood: scope [], not all): the whole-codebase tools stay out."""
        understood = plan.understood
        return bool(understood) and not understood["scope"] and not understood["all"]

    def _backend_for(self, tool: str):
        # graph_overview writes eight sentences from the community reports: on the main model that one-shot
        # was 39,232 tokens and $0.350 of trace 619dbe42's $1.94. research keeps the main model (its critic).
        return self.light if tool == "graph_overview" else self.llm

    def _run_auto(self, step, history, tracker, plan=None) -> str:
        """reproduce, run by the harness: both suites, no chat. Their output enters the transcript as tool results, so
        diagnose reads the failures; the SUMMARY lines are the step's evidence. Neither suite starting ends the run."""
        if step.name == "branch":
            return self._run_branch(step, plan, history, tracker)
        if step.name == "gates":
            return self._run_gates(step, plan, history, tracker)
        if step.name == "report":
            return self._run_report(step, plan, tracker)
        if step.name == "review":
            return self._run_commit_review(step, history, tracker)
        if step.name == "commit":
            return self._run_commit(step, plan, history, tracker)
        if step.name == "reproduce" and plan is not None and plan.family == "bug" and not planner.names_failure(plan.instruction):
            return self._start_reproduce(step, tracker)
        calls, results = [], []
        for i, name in enumerate(SUITES):
            result = registry.dispatch(name, {}, step.name)
            self._track(name, {}, result, tracker)
            self.on_event("tool", f"{name} ok={result.ok} {result.duration:.1f}s {result.error}".replace("  ", " "))
            calls.append({"id": f"auto_{i}", "type": "function", "function": {"name": name, "arguments": "{}"}})
            results.append({"role": "tool", "tool_call_id": f"auto_{i}", "name": name, "subject": "", "content": result.render()})
        if not tracker.test_summaries:
            return "test runner could not start: " + "; ".join(tracker.runner_errors.values())
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        history.extend(results)
        lines = [f"{s.get('suite', 'rails')}: SUMMARY runs={s['runs']} failures={s['failures']} errors={s['errors']}"
                 for s in tracker.test_summaries]
        lines += [f"{name}: {why}" for name, why in tracker.runner_errors.items()]
        if tracker.last_failure:
            lines.append(f"first failure: {tracker.last_failure}")
        step.status, step.evidence = "done", "\n".join(lines)
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"

    def _run_gates(self, step, plan, history, tracker) -> str:
        """gates, run by the harness after fix: every stale gate of the code bases the run wrote, on every file it
        wrote, then the review of the diff, and the verdict the model's verify step used to be refused with. Run
        b7162acf's verify had the model make 12 gate calls in two passes; run 80f36044's second pass re-ran the whole
        Rails suite for frontend-only edits and reviewed the same 60k-character bundle twice. A red suite, a new
        offence or type error, a missing render test or a blocking finding is the step's verdict: replan returns to fix."""
        self._join_reproduce(plan, history, tracker)
        self._dispatch_gates(self._stale_gates(tracker), history, tracker, step.name, parallel=True)
        self._judge_red(tracker, plan)
        lines = [f"{s.get('suite', 'rails')}: SUMMARY runs={s['runs']} failures={s['failures']} errors={s['errors']}"
                 for s in tracker.test_summaries if s["writes_at"] == tracker.writes_for(s.get("suite", "rails"))
                 and not s.get("paths")]
        lines += [f"{name}: {said}" for name, said in tracker.gates.items() if name not in ("run_tests", "run_vitest")]
        lines += [f"{name}: {why}" for name, why in tracker.runner_errors.items()]
        if tracker.last_failure:
            lines.append(f"first failure: {tracker.last_failure}")
        step.evidence = "\n".join(lines)
        verdict = self._gate_verdict(tracker, plan.family)
        if verdict is not True:
            return verdict
        unproved = {}

        def prove():
            unproved["said"] = self._prove(tracker, plan.family)
        if os.environ.get("AGENT_REVIEW", "on") == "off":
            prove()
        else:
            if tracker.review_at != tracker.writes or tracker.review is None:
                # the proof's reverts take as long as the review reads
                self._review(tracker, plan.family, beside=prove, asked=self._asked(tracker, plan))
            else:
                prove()
            lines.append(f"review: unavailable ({tracker.review_error})" if tracker.review is None
                         else f"review: {len(tracker.review)} findings"
                         + "".join(f"\n  [{f['category']}] {f['file']}:{f['line']} - {f['description']}" for f in tracker.review))
            step.evidence = "\n".join(lines)
            if tracker.review is None:
                # No reviewer read the diff: the gates are not green, whatever the suites said (147 of 154 recorded
                # builds passed here with "Review: unavailable"). The run pauses; --resume asks again.
                return f"review unavailable: {tracker.review_error}"
            blocking = [f for f in tracker.review or [] if f["category"] in ("critical", "bug_risk")]
            if blocking:
                tracker.review_sent += blocking
                return ("review findings: " + "; ".join(f"[{f['category']}] {f['file']}:{f['line']} - {f['description']}"
                                                        for f in blocking[:3])
                        + (f"; {unproved['said']}" if unproved.get("said") else ""))
        if unproved.get("said"):
            return unproved["said"]
        step.status = "done"
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"

    def _run_report(self, step, plan, tracker) -> str:
        """report, written by the harness: the approved plan's Goal and Prior art, its items with the line fix wrote
        for each, the review and the plan's Discarded block. Run 80f36044's verify step wrote this with the model in
        2 chats and 1,799 output tokens, after re-running rubocop by hand."""
        plan_step = next((s for s in plan.steps if s.name == planner.PLAN_STEP.get(plan.family)), None)
        plan_text = plan_step.evidence if plan_step else ""
        build = next((s for s in plan.steps if s.name in planner.BUILD_STEPS), None)
        done_lines: dict[int, str] = {}
        for line in (build.evidence if build else "").splitlines():
            match = planner.NUMBERED.match(line)
            if match:
                done_lines[int(match.group(1))] = line[match.end():].strip()  # the latest line for an item stands

        def labelled(label: str) -> str:
            return next((line.strip() for line in plan_text.splitlines() if f"**{label}:**" in line), "")
        lines = [labelled("Goal") or f"**Goal:** {plan.instruction}", labelled("Prior art") or "**Prior art:** none"]
        lines += [labelled("Risks")] if labelled("Risks") else []
        counted = [i for i in plan.items if i.status != "gate"]
        written = tracker.written | tracker.written_before
        for item in counted:
            what = done_lines.get(item.n)
            if what:
                # The model's line stands, with the files of the item it names but never wrote beside it: run
                # b1a595b7's report said "unit_cost ahora sale como decimal" of a serializer git showed untouched.
                claimed = [p for p in dict.fromkeys(re.sub(r":\d+$", "", m.group(0)).rstrip(".,;")
                                                    for m in planner.PATHS.finditer(what))
                           if p in item.targets + item.follows and p not in written and not layout.is_test(p)]
                if claimed:
                    what += f" [not written: {', '.join(claimed)}]"
            tail = {"done": f" - done: {what}" if what else " - done", "deferred": f" - deferred: {item.reason}",
                    "skipped": f" - skipped: {item.reason}"}.get(item.status, " - pending")
            lines.append(f"{item.n}. {item.text}{tail}")
        if not counted and build:
            lines += [line for line in build.evidence.splitlines() if planner.NUMBERED.match(line)]
        if os.environ.get("AGENT_REVIEW", "on") != "off":
            found = tracker.review

            def listed(findings) -> str:
                return "".join(f"; [{f['category']}] {f['file']}:{f['line']} - {f['description']}" for f in findings)
            stale = tracker.review_at != tracker.writes  # the last fix was never reviewed: the replans ran out before
            lines.append(f"Review: unavailable ({tracker.review_error})" if found is None else
                         f"Review: {len(tracker.review_sent)} finding(s) sent back to fix{listed(tracker.review_sent)}"
                         + (f"; the fix after them was not reviewed again" if stale
                            else f"; last pass {len(found)} finding(s){listed(found)}"))
        unchecked = unchecked_writes(tracker)
        if unchecked:
            lines.append("Unchecked by the gates: " + ", ".join(unchecked))
        if tracker.gates_outcome:
            lines.append(f"Disputed by the build (notes `gates:`): {tracker.gates_outcome}")
        discarded = next((k for k, line in enumerate(plan_text.splitlines()) if re.match(r"^\W*Discarded", line)), None)
        if discarded is not None:
            lines += [""] + plan_text.splitlines()[discarded:]
        step.status, step.evidence = "done", "\n".join(lines).rstrip()
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"

    def _run_commit_review(self, step, history, tracker) -> str:
        """review of the commit family, run by the harness: git_status and the diff of every file in scope into the
        transcript, kept for the grouping call. Run 80f36044 spent 2 chats and $0.07 asking the model to make these calls."""
        scope = sorted(tracker.commit_scope) or git.changed_paths()
        if not scope:
            return "nothing to commit: the working tree is clean"
        tracker.commit_scope = set(scope)
        runs = [("git_status", {})] + [("git_diff", {"path": path}) for path in scope]
        results = self._dispatch_gates(runs, history, tracker, step.name)
        for (name, args), result in zip(runs, results, strict=True):
            if name == "git_diff" and result.ok:
                tracker.commit_diffs[args["path"]] = result.content
        step.status = "done"
        step.evidence = "\n".join(f"{path}: {len(tracker.commit_diffs.get(path, '').splitlines())} diff lines" for path in scope)
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"

    def _run_commit(self, step, plan, history, tracker) -> str:
        """commit, run by the harness: one call names the logical units and their messages (planner.commit_groups
        checks every file lands in exactly one), then one git_commit per unit. The model's commit step of run 80f36044
        took 3 rounds for the same three groups; a reply that fails the check is asked once more, then the units are
        the code bases."""
        scope = sorted(tracker.commit_scope or tracker.status_paths)
        user = self._commit_context(scope, history, tracker.commit_diffs)
        groups, error = None, ""
        for _attempt in range(2):
            message, _ = self.light.chat([{"role": "system", "content": prompts.get("commit-groups")},
                                          {"role": "user", "content": user + (f"\n\nYour previous answer was rejected: "
                                                                               f"{error}. Answer again." if error else "")}],
                                         tools=None)
            groups, error = planner.commit_groups(parse(message.get("content") or ""), scope)
            if groups:
                break
            self.on_event("note", f"commit groups rejected: {error}")
        if not groups:
            goal = next((line.split("**Goal:**", 1)[1].strip() for line in history[0]["content"].splitlines()
                         if "**Goal:**" in line), plan.instruction)
            by_side: dict[str, list[str]] = {}
            for path in scope:
                by_side.setdefault(BudgetTracker.side_of(path) or "repo", []).append(path)
            groups = [{"message": goal[:100], "paths": paths} for paths in by_side.values()]
            self.on_event("note", f"commit groups: one per code base ({len(groups)})")
        runs = [("git_commit", {"message": g["message"], "paths": g["paths"]}) for g in groups]
        results = self._dispatch_gates(runs, history, tracker, step.name)
        failed = next((r for r in results if not r.ok), None)
        step.evidence = "\n".join(f"{r.content.splitlines()[0] if r.content else r.error} - {', '.join(args['paths'])}"
                                  for (_, args), r in zip(runs, results, strict=True))
        if failed is not None:
            return f"git_commit failed: {failed.error}"
        step.status = "done"
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"

    @staticmethod
    def _commit_context(scope: list[str], history, diffs: dict[str, str]) -> str:
        """What the grouping call reads: the files, what was asked, and the head of each diff, without the build's report."""
        asked = history[0]["content"].split("\n\nand reported:", 1)[0]
        shown = "\n".join(f"## diff {path}\n{text[:COMMIT_FILE_DIFF]}" for path, text in diffs.items())
        return "Files to commit, each in exactly one group:\n" + "\n".join(scope) + "\n\nContext:\n" + asked + "\n\n" + shown

    def _await_approval(self, instruction, family, plan, tracker, started, history, recalled, prior, approval, on_planned):
        """The plan is written: record it as the planned episode, hand it to the caller and wait for the user's word.
        Returns (answer, seconds waited, the planned episode or None); the wait is not the run's time. None: the run
        ends as planned (--resume builds on), as it did when the plan and the build were two processes."""
        trace_id = (prior or {}).get("trace_id") or format_trace_id(trace.get_current_span().get_span_context().trace_id)
        if approval is None:
            self.on_event("note", f"plan ready: nothing written; approve with --resume {trace_id[:8]}")
            return None, 0.0, None
        episode = self._episode(instruction, family, plan.steps, "awaiting approval", tracker, started, history,
                                recalled=recalled, prior=prior, plan=plan)
        self.wait()
        if on_planned is not None:
            on_planned(episode)
        self.on_event("note", f"plan ready: waiting for approval of trace {trace_id[:8]} (ok, new words, or no); "
                              f"--resume {trace_id[:8]} builds on if this process ends first")
        waiting = time.monotonic()
        answer = approval(trace_id)
        waited = time.monotonic() - waiting
        tracker.started += waited
        self.on_event("note", "approved: building on in the same session" if answer == "ok"
                      else "no approval: the run ends as planned" if answer is None else "plan revision requested")
        return answer, waited, episode

    @staticmethod
    def _ruby_files(tracker) -> tuple[list[str], list[str]]:
        """The Ruby files the run wrote (rubocop's paths) and those under app/ and lib/ (self_check's)."""
        ruby_files = sorted(p for p in tracker.written if layout.in_api(p) and p.endswith(".rb"))
        return ruby_files, [p for p in ruby_files if p.startswith((f"{layout.API_DIR}/app/", f"{layout.API_DIR}/lib/"))]

    def _dispatch_gates(self, runs, history, tracker, step_name: str, parallel: bool = False) -> list:
        """Run the named tools and put them in the transcript as a round the model asked for; their results, in order.
        parallel: the gates only read the tree, so none waits for another; what they said is tracked here, in order."""
        if not runs:
            return []
        ran = None
        if parallel:
            # One code base at a time: run a3's Rails suite took 37.9 s beside tsc against 7.7 s alone. Inside one, side by side.
            ran = [None] * len(runs)
            for inside in (layout.API_DIR, layout.FRONTEND_DIR):
                batch = [i for i, (name, _) in enumerate(runs) if (name in FRONTEND_GATES) == (inside == layout.FRONTEND_DIR)]
                if not batch:
                    continue
                with ThreadPoolExecutor(len(batch)) as pool:
                    said = {i: pool.submit(contextvars.copy_context().run, registry.dispatch, runs[i][0], runs[i][1], step_name)
                            for i in batch}
                for i, future in said.items():
                    ran[i] = future.result()
        calls, results, outcomes = [], [], []
        for i, (name, args) in enumerate(runs):
            result = ran[i] if ran is not None else registry.dispatch(name, args, step_name)
            self._track(name, args, result, tracker)
            self.on_event("tool", self._tool_line(name, args, result, tracker))
            calls.append({"id": f"gate_{tracker.rounds}_{i}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}})
            # With the gate's verdict on pre-existing offences: run 827f6a25's verify re-ran rubocop by hand over
            # routes.rb's three old offences before anything else.
            results.append({"role": "tool", "tool_call_id": f"gate_{tracker.rounds}_{i}", "name": name,
                            "subject": subject_of(args), "content": result.render() + self._baseline_note(name, result, tracker)})
            outcomes.append(result)
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        history.extend(results)
        return outcomes

    def _stale_gates(self, tracker) -> list[tuple[str, dict]]:
        """The gates of the code bases the run wrote whose last verdict a write made stale: the first pass runs them all,
        a pass after a fix of frontend files runs the frontend's only (run 80f36044's second pass re-ran the Rails suite,
        rubocop and self_check, 10.4 s, with no Ruby file changed)."""
        rails, ts_files = self._owes(tracker)
        ts_files = sorted(p for p in ts_files if p.endswith((".ts", ".tsx")))
        ruby_files, app_files = self._ruby_files(tracker)

        def fresh(suite: str) -> bool:
            return any(s.get("suite", "rails") == suite and not s.get("paths")
                       and s["writes_at"] == tracker.writes_for(suite) for s in tracker.test_summaries)
        runs: list[tuple[str, dict]] = []
        if rails:
            if not fresh("rails"):
                runs.append(("run_tests", {}))
            if ruby_files and not tracker.rubocop_ok:
                runs.append(("run_rubocop", {"paths": ruby_files}))
            if not tracker.selfcheck_ok:
                runs.append(("self_check", {"paths": app_files} if app_files else {}))
        if ts_files:
            if node.vitest_installed() and not fresh("vitest"):
                runs.append(("run_vitest", {}))
            if not tracker.tsc_ok:
                runs.append(("run_tsc", {"paths": ts_files}))
            if not tracker.eslint_ok:
                runs.append(("run_eslint", {"paths": ts_files}))
        return runs

    def _run_branch(self, step, plan, history, tracker) -> str:
        """branch, run by the harness: plan.branch from the current branch of every repository the commits will
        touch. The model never names a branch; the (base, name) pairs are what publish opens the PR against."""
        scope = tracker.commit_scope or tracker.status_paths
        touched = sorted({found[0] for found in map(git.repo_for, scope) if found})
        if not touched:
            return "nothing to branch for: no changed file sits in a repository"
        calls, results = [], []
        for i, prefix in enumerate(touched):
            result = git.git_branch(prefix, plan.branch)
            self.on_event("tool", f"git_branch {prefix or '.'} {plan.branch} ok={result.ok} {result.error}".rstrip())
            if not result.ok:
                return f"git_branch failed in {prefix or 'the repository'}: {result.error}"
            tracker.branches[prefix] = (result.content, plan.branch)
            calls.append({"id": f"auto_branch_{i}", "type": "function",
                          "function": {"name": "git_branch", "arguments": json.dumps({"repo": prefix, "name": plan.branch})}})
            results.append({"role": "tool", "tool_call_id": f"auto_branch_{i}", "name": "git_branch", "subject": "",
                            "content": f"{result.content} -> {plan.branch}"})
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        history.extend(results)
        step.status = "done"
        step.evidence = "\n".join(f"{prefix or '.'}: {base} -> {name}" for prefix, (base, name) in tracker.branches.items())
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"

    @staticmethod
    def _baseline_note(name, result, tracker) -> str:
        # The tool says red; the gate, which knows what the file carried before the run, says green: the model
        # must hear the gate, or it fixes what the task did not name (rounds 19-28 of trace 0d3684f7).
        if tracker.baselines.accepted(name, result, tracker):
            return ("\n(the offences above predate this run or sit in files you did not write: the gate accepts them; "
                    "fix only what the task names)")
        return ""

    @staticmethod
    def _tool_line(name, args, result, tracker) -> str:
        # The log line of a call. `ok=False` alone read as a red gate in run dcc41ecc's log while the gate had accepted
        # the pre-existing offences: the verdict travels with it.
        line = f"{name} {subject_of(args)} ok={result.ok} {result.duration:.1f}s {result.error}".replace("  ", " ")
        return line + " (gate: accepted, nothing new)" if tracker.baselines.accepted(name, result, tracker) else line

    @staticmethod
    def _owed_note(step, tracker, before: set) -> str:
        # The list of owed files arrived only with the refusal, after a whole finish_step had been
        # written: 13.5 s in locate and 29.0 s in diagnose of trace b020f329. The refusal stays as the backstop.
        new = tracker.surfaced - before - tracker.files_read - tracker.ranges_read
        if not new or step.name not in ("locate", "diagnose"):
            return ""
        return (f"\n({len(new)} of these files are now owed: read each, or name it in finish_step notes "
                "with why it does not matter)")

    @staticmethod
    def _boundary(history, seeded, replanned: bool) -> int:
        # The seeded reads sit before the step boundary; they must not compact away. Nor may the round
        # that turned verify red: behind the boundary it was compacted before the session received it,
        # and the fix it was sent back to read "[compacted]" where the failures were (trace b020f329).
        if replanned:
            return working.last_round(history)
        return len(history) - (len(seeded) + 1 if seeded else 0)

    def _plan_state(self, plan, current, tracker) -> str:
        lines = [f"Current plan (family: {plan.family}):"]
        for step in plan.steps:
            marker = "running" if step is current else step.status
            lines.append(f"  [{marker}] {step.name} - {step.goal}")
        lines.append(f"Current step: {current.name}. Goal: {current.goal}. "
                     "Only this step's tools are available.")
        # Without it the finished step's findings live only in the transcript: round 33 of trace
        # 878d3cd9 spent 8k output tokens re-deriving the plan the previous round had just written.
        # Only the step just finished, because this block is re-sent whenever it changes.
        done = [s for s in plan.steps if s.status == "done" and s.evidence]
        if done:
            # What the build will not touch was for the person who approved it.
            shown = planner.without_discarded(done[-1].evidence) if tracker.plan_trace else done[-1].evidence
            lines.append(f"Evidence from {done[-1].name}:\n{shown}")
        if plan.understood and current.name == planner.PLAN_STEP.get(plan.family):
            lines.append("Understood (the instruction, read before the files; every scope area is a numbered step or a "
                         "Discarded line of the plan): " + planner.understood_line(plan.understood))
            if plan.understood["assumes"]:
                # Run b7162acf assumed "stock al inicio" was the initial-stock field and read five ProductForm files
                # (40% of its plan's reading) before finding the Inventory screen the instruction meant.
                lines.append("Assumes: " + ", ".join(plan.understood["assumes"]) + " — settle which reading is right "
                             "with search_repo, list_files and the graph before the first read_file; the Goal names "
                             "the reading chosen")
        return "\n".join(lines)

    @staticmethod
    def _plan_status(plan, current, tracker) -> str:
        """What changes from round to round, kept out of the plan block: the CLI session re-sends that block whenever it
        changes, and with the item counter inside it run a11's build re-sent the whole approved plan on every round."""
        lines = []
        if plan.items and current.name in ("fix", "delete"):
            lines.append(f"Plan items: {planner.items_line(plan)}")
            # The approved plan's text still shows the step: said here, the build does not write a guess.
            lines += [f"Do not build item {i.n}: {i.reason}" for i in plan.items
                      if i.status == "deferred" and i.reason == planner.UNCONFIRMED_REASON]
            pending = planner.pending_items(plan)
            if pending:
                item = pending[0]
                spent = tracker.rounds - tracker.item_started_at - 1  # the round being written is not spent yet
                lines.append(f"Current item {item.n} ({spent} rounds so far): {item.text}")
                if spent > 2 * ROUNDS_PER_ITEM:
                    # Trace 3d14e304 spent 44 rounds over two runs on one red sign-out test while six items waited.
                    lines.append(f"Item {item.n} has taken {spent} rounds: finish it now, or defer it with a notes line "
                                 f"`item {item.n}: why` and move on to the next")
        hypothesis_line = hypothesis.line(tracker)
        if hypothesis_line:
            lines.append(hypothesis_line)
        return "".join("\n" + line for line in lines)

    def _seed_question(self, instruction, recalled, history, tracker) -> list[str]:
        """Before round 1: graph_query and read_file of every node the question names, then the files its lessons
        name. The same transcript shape as a round the model asked for, so the gates count them as read."""
        seeds: list[tuple[str, dict]] = []
        try:
            targets = seed_targets(instruction, graph_local.graph())
        except OSError:  # no graph on this machine: the lessons alone seed, as before
            targets = []
        for named, path in targets:
            seeds.append(("graph_query", {"name": named}))
            if path not in [a.get("path") for _, a in seeds] and files.resolve(path) is not None:
                seeds.append(("read_file", {"path": path}))
        reads: dict[str, dict] = {}
        for r in recalled:
            for path, line in LESSON_PATH.findall(r["content"]):
                target = files.resolve(path)
                # Locales are never owed (SURFACED skips them, _track drops them): trace 619dbe42 seeded
                # en.json and es.json lines 1-100 and carried them for fourteen turns.
                if path in reads or "/locales/" in path or target is None or not target.is_file() \
                        or path in [a.get("path") for _, a in seeds]:
                    continue
                reads[path] = {"path": path, "start_line": int(line)} if line else {"path": path}
        seeds += [("read_file", args) for args in reads.values()]
        return self._seed(history, tracker, seeds, "named by the question or a lesson")

    def _seed_plan(self, history, tracker, plan) -> list[str]:
        """Before fix's first reply on --resume: read_file of every existing file the pending items write or follow."""
        paths: list[str] = []
        for item in planner.pending_items(plan):
            for path in item.targets + item.follows:
                target = files.resolve(path)
                if path not in paths and target is not None and target.is_file():
                    paths.append(path)
        return self._seed(history, tracker, [("read_file", {"path": path}) for path in paths[:PLAN_SEEDS]],
                          "named by the approved plan")

    def _seed_bug(self, history, tracker) -> list[str]:
        """After reproduce, in bug: read_file of each red test (two at most) and of the file it exercises, before
        diagnose's first reply. Trace 04f033ff (23 rounds, 1.6M tokens) read 30 files before useAuthority.ts; the
        repetition whose lesson named it took 10 rounds."""
        try:
            graph = graph_local.graph()
        except OSError:
            graph = None
        seeds: list[tuple[str, dict]] = []
        for test in tracker.failing_tests[:FAILING_TESTS]:
            for path in (test, subject_of_test(test, graph)):
                if path and path not in [a["path"] for _, a in seeds] and files.resolve(path) is not None:
                    seeds.append(("read_file", {"path": path}))
        return self._seed(history, tracker, seeds, "named by the failing test")

    def _seed(self, history, tracker, seeds: list[tuple[str, dict]], why: str) -> list[str]:
        """Run the seeds and append them to the transcript as a round the model asked for: the gates count them as read."""
        if not seeds:
            return []
        calls = [{"id": f"seed_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                 for i, (name, args) in enumerate(seeds)]
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call, (name, args) in zip(calls, seeds, strict=True):
            result = registry.dispatch(name, args, "locate", llm=self.llm)
            self._track(name, args, result, tracker)
            history.append({"role": "tool", "tool_call_id": call["id"], "name": name, "subject": subject_of(args),
                            "content": result.render()})
            self.on_event("tool", f"{name} {subject_of(args)} ok={result.ok} ({why})")
        return [f"{name} {subject_of(args)}" for name, args in seeds]

    def _episode(self, instruction, family, steps, stop_reason, tracker, started, history, error="", recalled=(), prior=None,
                 plan=None):
        context = trace.get_current_span().get_span_context()
        # The episode this run continues (run(): same instruction): its trace id, and its counts under this run's.
        prior = prior or {}
        items = plan.items if plan is not None else []
        if stop_reason == "completed" and any(i.status == "pending" for i in items):
            # Fix closed with items pending (the second finish goes through, gates._accept_finish): the build is
            # not done, it is paused at them, never "stopped (completed)".
            stop_reason = f"paused (items pending; {planner.items_line(plan)})"
        episode = {
            "trace_id": prior.get("trace_id") or format_trace_id(context.trace_id),
            "span_id": format_span_id(context.span_id),
            "instruction": instruction,
            "family": family,
            "steps": [asdict(step) for step in steps],
            # The approved plan's items and the reading of the instruction travel with the episode: --resume
            # continues at the pending items, and the report says which they are.
            "items": [asdict(item) for item in items],
            "understood": plan.understood if plan is not None else None,
            "result": ("planned" if stop_reason == "awaiting approval"
                       else "paused" if stop_reason.startswith("paused")
                       else "success" if steps and all(s.status in ("done", "skipped") for s in steps)
                       and not any(i.status == "pending" for i in items) else "stopped"),
            "stop_reason": stop_reason,
            "rounds": tracker.rounds + prior.get("rounds", 0),
            "duration": round(time.monotonic() - started + prior.get("duration", 0), 1),
            "error": error,
            "replans": tracker.replans,
            "rejections": list(tracker.rejections),
            # What no gate exercised, kept from the build into the report of its commits: run ef572e63 closed with
            # `Unchecked: none` having run neither the serializer on a real record nor the screen.
            "unchecked": list(dict.fromkeys(
                unchecked_writes(tracker) + [f"no test fails without {path}" for path in tracker.proof_survivors]
                + ([planner.APP_NOT_RUN] if tracker.written else [])
                + [f"the suite was already red before this run: {', '.join(s['predates'])}"
                   for s in tracker.test_summaries if s.get("predates")] + list(prior.get("unchecked") or []))),
            # Why a plan was not built (_tooling_missing): this run's only, so a later --resume does not repeat it.
            "blocked": tracker.blocked,
            "review": tracker.review,
            "hypothesis": hypothesis.line(tracker),
            # Which lessons guided the run: without it, whether recall helps is not in the record (101 episodes, 0 said).
            "recalled": [r["source"] for r in recalled],
            # Whether the graph was consulted, countable without re-reading the trace (18 episodes, 11 calls).
            "graph_calls": tracker.graph_calls + prior.get("graph_calls", 0),
            # What the printed report is built from (cli.render_answer): the files, and what each gate last said.
            # The gates are this run's only: the plan's reproduce said "the suite is red" of errors the fix never touched.
            "written": sorted(tracker.written | set(prior.get("written") or [])),
            "created": sorted(tracker.created | set(prior.get("created") or [])),
            # The commits the task made, in order: once they exist the Rollback line is a revert, not a checkout.
            "commits": list(prior.get("commits") or []) + tracker.commit_shas,
            "render_tested": tracker.render_tested,
            "files_read": sorted(tracker.files_read | set(prior.get("files_read") or [])),
            "ranges_read": sorted(tracker.ranges_read | set(prior.get("ranges_read") or [])),
            "gates": dict(tracker.gates),
            "trace": tracker.plan_trace + history,
        }
        # The postmortem is the run's last LLM call; deferred, it overlaps the eval's suite run
        # (evals/run.py) instead of adding its 5.5 s to it. An interrupted run skips it anyway.
        if self.defer_postmortem and stop_reason != "interrupted":
            self.pending = threading.Thread(target=contextvars.copy_context().run,
                                            args=(self._close_episode, episode, instruction, context, prior))
            self.pending.start()
        else:
            self._close_episode(episode, instruction, context, prior)
        return episode

    def wait(self):
        """Block until the deferred postmortem of the last run has recorded its episode."""
        if self.pending is not None:
            self.pending.join()
            self.pending = None

    def _close_episode(self, episode, instruction, context, prior=None):
        stop_reason = episode["stop_reason"]
        prior = prior or {}
        # An interrupted run has no terminal left to wait on it: the postmortem is one more LLM call of up to 300 s.
        # A run stopped at its plan has done nothing to learn from yet; the build it resumes into writes the lesson.
        # Nor the commit family: its lesson is the build's, already written (run b7162acf: 9.6 s for "Nothing failed").
        # Nor a success: its lesson restated the plan (run 80f36044: $0.045 and 14.2 s for "what worked: reusing …").
        episode["lessons"] = ("" if stop_reason in ("interrupted", "awaiting approval") or episode.get("family") == "commit"
                              or episode.get("result") == "success" else postmortem.lessons(self.light, episode))
        # Counted after the postmortem, which is the run's last call: before it, the episode of trace
        # 98fa6cf0 was 2,972 tokens short of its own spans.
        light = self.light if self.light is not self.llm else None
        # Plus the bill of the episode this run continues: the result line is the task's, plan and build together.
        episode["tokens_in"] = self.llm.tokens_in + (light.tokens_in if light else 0) + prior.get("tokens_in", 0)
        episode["tokens_cached"] = (sum(getattr(b, "tokens_cached", 0) for b in (self.llm, light) if b)
                                    + prior.get("tokens_cached", 0))
        episode["tokens_out"] = self.llm.tokens_out + (light.tokens_out if light else 0) + prior.get("tokens_out", 0)
        costs = [getattr(b, "cost_usd", None) for b in (self.llm, light) if b] + [prior.get("cost_usd")]
        known = [c for c in costs if c is not None]
        episode["cost_usd"] = sum(known) if known else None
        episodic.record(episode)
        semantic.remember(episode["lessons"], f"trace:{episode['trace_id']}", instruction)
        if episode["lessons"]:
            try:
                telemetry.client().spans.add_span_annotation(
                    annotation_name="lessons", annotator_kind="LLM",
                    span_id=format_span_id(context.span_id), explanation=episode["lessons"])
            except Exception:  # the annotation decorates the trace; the jsonl line is the record
                pass
        # No "episode recorded" note here: cli.closing_lines prints it beside the result line, and run dcc41ecc's log
        # carried this one before "answer ready" at the plan and twice at the end.
