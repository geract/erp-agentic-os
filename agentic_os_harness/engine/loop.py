import contextvars
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import httpx
from opentelemetry import trace
from opentelemetry.trace import format_trace_id
from phoenix.otel import using_session

from agentic_os_harness import layout, prompts, telemetry
from agentic_os_harness.engine import planner, replan
from agentic_os_harness.engine.backends import (CALL_RULE, LLM, RESULT_LABEL, ClaudeCLI, LLMError, Router, backend,
                                                cli_prompt, cut_fabricated, result_line, traced_chat)
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.calls import (ATTR_CALL, ATTRIBUTE, HYBRID_CALL, PARAMETER, PROSE_ANSWER,  # noqa: F401 - re-exported
                                             SPILLED, TAG_CALL, TEXT_CALL, json_object, prose_finish, repair_args,
                                             subject_of, text_calls)
from agentic_os_harness.engine.gates import FinishGates, red_suites, refused, suite_of, unchecked_writes  # noqa: F401 - re-exported
from agentic_os_harness.engine.commit import COMMIT_FILE_DIFF, CommitSteps  # noqa: F401 - re-exported
from agentic_os_harness.engine.episode import Episodes
from agentic_os_harness.engine.gatestep import PROVEN_FAMILIES, GateStep
from agentic_os_harness.engine.report import Report
from agentic_os_harness.engine.reproduce import SUITES, Reproduce  # noqa: F401 - re-exported
from agentic_os_harness.engine.resume import carry_over, modes
from agentic_os_harness.engine.rounds import PLAN_ROUNDS, PLAN_WINDOW, Rounds, StepState  # noqa: F401 - re-exported
from agentic_os_harness.engine.seeding import (FAILING_TESTS, LESSON_PATH, NAMED, PLAN_SEEDS, SEEDS, Seeding,  # noqa: F401 - re-exported
                                               seed_targets, subject_of_test)
from agentic_os_harness.graph import local as graph_local  # noqa: F401 - the tests reach the graph through here
from agentic_os_harness.engine.tracking import PATH_LINE, STAT_PATH, TEST_SUMMARY, WRITING_FAMILIES, Tracking
from agentic_os_harness.memory import semantic, working

# The backends, the finish gates and the tool tracking lived in this file until 2026-11-06, and what reads a call
# written as text (engine/calls.py) until 2026-11-22; the tests and the evals still import them from here.
__all__ = ["CALL_RULE", "LLM", "PATH_LINE", "RESULT_LABEL", "STAT_PATH", "TEST_SUMMARY",
           "TAG_CALL", "TEXT_CALL", "ClaudeCLI", "Engine", "LLMError", "Router", "backend", "cli_prompt", "cut_fabricated",
           "refused", "result_line", "subject_of", "text_calls", "traced_chat", "unchecked_writes"]

# The live CLI session can be rebased on the compacted transcript before a step (ClaudeCLI.rebase). No step asks for it
# now: in run 80f36044 the replay cost 23.4k cache-write tokens and three re-reads, more than the cache reads it saved.
REBASE_STEPS: tuple[str, ...] = ()


# The steps the harness runs itself, by name: a new one is a line here and the method that runs it.
AUTO = {
    "branch": lambda engine, step, plan, history, tracker: engine._run_branch(step, plan, history, tracker),
    "gates": lambda engine, step, plan, history, tracker: engine._run_gates(step, plan, history, tracker),
    "report": lambda engine, step, plan, history, tracker: engine._run_report(step, plan, tracker),
    "review": lambda engine, step, plan, history, tracker: engine._run_commit_review(step, history, tracker),
    "commit": lambda engine, step, plan, history, tracker: engine._run_commit(step, plan, history, tracker),
}


@dataclass
class Run:
    """What one run carries from step to step: what was asked and how, the episode it continues, and what the steps
    change. The episode is written from it whichever way the run ends, so every field holds from the first line."""
    instruction: str
    resume: dict | None
    approve: bool
    approval: object
    on_planned: object
    started: float
    tracker: BudgetTracker
    history: list
    family: str = ""
    steps: list = field(default_factory=list)
    recalled: list = field(default_factory=list)
    plan: planner.Plan | None = None
    prior: dict | None = None  # the episode continued on the same trace (resume.modes)
    revising: bool = False
    after_build: bool | None = None
    system: str = ""
    guidance: str = ""
    seeded: list = field(default_factory=list)  # what was read for the model before the step's first reply
    stop_reason: str = "completed"
    replanned: bool = False
    planned: dict | None = None  # the planned episode recorded while the run waited, when it ends there


class Engine(FinishGates, Tracking, Seeding, Reproduce, GateStep, CommitSteps, Report, Episodes, Rounds):
    defer_postmortem = False
    pending = None  # the thread closing the last deferred episode

    def __init__(self, on_event=None, defer_postmortem=False, llm=None, light=None):
        """llm, light: the backends to use instead of the ones the environment names (backend()). A test or an embedding
        caller hands its own; until 2026-11-22 the only way past this constructor was Engine.__new__."""
        self.defer_postmortem = defer_postmortem
        self.llm = llm or backend()
        named = os.environ.get("AGENT_MODEL_LIGHT")
        # classify, understand, the commit groups and postmortem are one line to three; the judge and researcher keep the main
        # model. Fixed, not AGENT_EFFORT: that is the experiment's arm and must not move them. Low: understand wrote 556
        # tokens and took 9 s of run a3 for one line of JSON, with every run waiting for it.
        self.light = light or (backend(named, effort="low") if named else self.llm)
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
        run = Run(instruction, resume, approve, approval, on_planned, time.monotonic(), BudgetTracker(),
                  [{"role": "user", "content": instruction}])
        run.prior, run.revising, run.after_build = modes(instruction, resume)
        try:
            self._open(run)
            self._run_steps(run)
            if run.planned is not None:
                return run.planned  # recorded already while the run waited; nothing changed since
        except (httpx.HTTPError, LLMError) as exc:
            # The episode is the only record of the run; a provider error must not lose it.
            return self._episode(instruction, run.family, run.steps, "llm error", run.tracker, run.started, run.history,
                                 str(exc), run.recalled, run.prior, plan=run.plan)
        except KeyboardInterrupt:
            # Ctrl+C, and SIGHUP/SIGTERM through cli.interrupt_on_signals: record the run, then unwind.
            self._episode(instruction, run.family, run.steps, "interrupted", run.tracker, run.started, run.history,
                          recalled=run.recalled, prior=run.prior, plan=run.plan)
            raise
        finally:
            for backend_ in {id(self.llm): self.llm, id(self.light): self.light}.values():
                if hasattr(backend_, "close"):
                    backend_.close()
        return self._episode(instruction, run.family, run.plan.steps, run.stop_reason, run.tracker, run.started, run.history,
                             recalled=run.recalled, prior=run.prior, plan=run.plan)

    def _open(self, run):
        """Everything before the first step: the family, the plan, what the resumed episode hands over, the budget the
        plan's items size, and the guidance with what is read for the model before its first reply."""
        run.system = prompts.get("system")
        reading = self._classify(run)
        self._plan(run, reading)
        plan, tracker = run.plan, run.tracker
        carry_over(plan, tracker, run.history, run.instruction, run.resume, run.prior, run.revising, run.after_build)
        for step in plan.steps:
            self.on_event("plan", f"{step.name}: {step.goal}")
        if run.family in WRITING_FAMILIES:
            tracker.baselines.start_whole()
            if plan.items:
                tracker.size_for(len(planner.pending_items(plan)))
                tracker.item_started_at = tracker.rounds
                self.on_event("note", f"plan items: {planner.items_line(plan)}; budget {tracker.rounds_left()} more rounds")
        self._guide(run)

    def _classify(self, run):
        """The family of the run, with what needs none of it running beside the classifier. Returns understand()'s
        pending reading of the instruction, or None when the run is not a fresh task."""
        instruction, resume = run.instruction, run.resume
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
                self.llm.warm(run.system)
            run.family = planner.family_for(self.light, instruction, resume)
        run.recalled = pending.result()
        self.on_event("note", freshness.result())
        self._start_corpus_refresh()
        if run.family is None:
            run.family = "bug"
            self.on_event("note", "classifier reply unparseable; assuming family=bug")
        return reading

    def _plan(self, run, reading):
        """The family's plan, with the branch a pull request needs and the reading of the instruction a writing family
        plans from: what it asks, and the paths it forbids."""
        instruction, resume = run.instruction, run.resume
        plan = run.plan = planner.build_plan(run.family, pr=planner.wants_pr(instruction, resume))
        run.steps = plan.steps
        plan.instruction = run.tracker.instruction = instruction
        if plan.pr:
            source = resume["instruction"] if run.after_build is not None else re.sub(r"^\s*pr:\s*", "", instruction, flags=re.I)
            plan.branch = planner.branch_name(source, (run.prior or {}).get("trace_id") or format_trace_id(
                trace.get_current_span().get_span_context().trace_id))
        if run.family in WRITING_FAMILIES and reading is not None:
            try:
                plan.understood = reading.result()
            except (httpx.HTTPError, LLMError):
                plan.understood = None  # the reading helps the plan; the run answers without it
            self.on_event("note", "understood: " + (planner.understood_line(plan.understood) or "unparseable; skipped"))
        plan.forbidden = planner.forbidden_paths(plan.understood, instruction)
        if plan.forbidden:
            self.on_event("note", "forbidden by the instruction: " + ", ".join(sorted(plan.forbidden)))

    def _guide(self, run):
        """The guidance the model reads every round (the family prompt, where the tests live, the lessons) and what is
        read for it before its first reply."""
        family, resume, tracker, plan, recalled = run.family, run.resume, run.tracker, run.plan, run.recalled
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
        seeded = self._seed_question(run.instruction, recalled, run.history, tracker) \
            if family == "question" and not resume else []
        if seeded:
            guidance += ("\n\nRun for you before your first reply, because the question or a lesson names them, in this "
                         "order: " + ", ".join(seeded) + ". Their results follow the question; do not read them again. "
                         "When they answer the question, finish_step in your first reply; otherwise they are where "
                         "to start, not the whole answer: search for what the question names beyond them.")
        elif run.prior and not run.revising and run.after_build is None and planner.pending_items(plan):
            # The approved plan names the files the build edits and the patterns it follows; the plan run read them
            # all, and the build of run b7162acf read 48k of those 54k characters again over 17 rounds.
            seeded = self._seed_plan(run.history, tracker, plan)
            if seeded:
                guidance += ("\n\nRun for you before your first reply, because the approved plan names them: "
                             + ", ".join(seeded) + ". Their results follow the instruction; do not read them again: "
                             "edit what the plan says and write what it marks new.")
        run.guidance, run.seeded = guidance, seeded

    def _run_steps(self, run):
        """The plan's steps from the first unfinished one, until one stops the run (run.stop_reason says why)."""
        steps = run.plan.steps
        i = next((k for k, s in enumerate(steps) if s.status != "done"), len(steps))
        while i is not None and i < len(steps):
            i = self._advance(run, i)

    def _advance(self, run, i: int) -> int | None:
        """Run step i. The index of the step to run next (i again for a plan to revise, an earlier one for a replan), or
        None when the run stops here."""
        plan, tracker = run.plan, run.tracker
        step = plan.steps[i]
        if step.name in planner.BUILD_STEPS and (missing := self._tooling_missing(plan)):
            # --resume of such a plan with the tooling still absent: the same stop, before a round is spent.
            tracker.blocked = missing
            self.on_event("note", f"plan ready, not built: {missing}")
            run.stop_reason = "awaiting approval"
            return None
        step.status = "running"
        self.on_event("step", f"-> {step.name}")
        self._enter(run, step)
        with telemetry.tracer().start_as_current_span(step.name, openinference_span_kind="chain") as span:
            span.set_input(step.goal)
            if step.auto:
                outcome = self._run_auto(step, run.history, tracker, plan)
            else:
                boundary, run.replanned = self._boundary(run.history, run.seeded, run.replanned), False
                outcome = self._run_step(step, plan, run.history, tracker, run.system, run.guidance, boundary)
                run.seeded = []
            span.set_output(outcome)
        if outcome == "done":
            return self._after_done(run, i, step)
        return self._after_failed(run, step, outcome)

    def _enter(self, run, step):
        """What changes the session before a step: a build in a session of its own, a rebase on the compacted transcript."""
        plan, tracker = run.plan, run.tracker
        # AGENT_FRESH_BUILD=off keeps the build in the plan's session: what that session holds is read from the cache,
        # which costs a tenth of a write and counts as no new token, where a fresh one writes the plan and its lines again.
        if step.name == "fix" and run.family in PROVEN_FAMILIES and tracker.rounds and not tracker.plan_trace \
                and not run.prior and hasattr(self.llm, "restart") and planner.pending_items(plan) \
                and os.environ.get("AGENT_FRESH_BUILD", "on") != "off":
            run.seeded = self._fresh_build(run.history, tracker, plan)
            run.system = prompts.get("build")
            run.guidance = ("The lines the plan cites are read below: do not read them again. There is no search here."
                            + (" A bug creates only the files the plan names and edits a test only where the fix makes it "
                               "untrue, never to match broken code." if run.family == "bug" else ""))
        if step.name in REBASE_STEPS and hasattr(self.llm, "rebase"):
            # Run b7162acf's verify ran 7 chats at 108-117k tokens each on a session that held every file read
            # and every edit of the build; the report needs the gates' lines, which the plan state carries.
            rebased = self.llm.rebase(run.history, step.name)
            if rebased:
                self.on_event("note", f"session rebased at {step.name}: {rebased[0]} → {rebased[1]} chars")

    def _after_done(self, run, i: int, step) -> int | None:
        """A step closed: the next one, unless it ends the plan (no source change, tooling missing) or it is the plan
        step of a run that waits for the user's word."""
        plan, tracker = run.plan, run.tracker
        if step.auto and step.name == "reproduce" and run.family == "bug" and not run.resume and tracker.failing_tests:
            # The red test and the file it exercises are in the transcript before diagnose's first reply.
            run.seeded = self._seed_bug(run.history, tracker)
            if run.seeded:
                run.guidance += ("\n\nRun for you after reproduce, because the failing test names them: "
                                 + ", ".join(run.seeded) + ". Their results follow the suite output; do not read them "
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
            return None
        if step.name == planner.PLAN_STEP.get(plan.family) and (missing := self._tooling_missing(plan)):
            # The plan is the answer, unbuilt: run 4dd8ee02 built on ($0.24 more) to pause at gates that could
            # never run, as preflight had said in its first line.
            tracker.blocked = missing
            self.on_event("note", f"plan ready, not built: {missing}")
            run.stop_reason = "awaiting approval"
            return None
        if not run.approve and (run.resume is None or run.revising) and step.name == planner.PLAN_STEP.get(plan.family):
            return self._after_plan(run, i, step)
        return i + 1

    def _after_plan(self, run, i: int, step) -> int | None:
        # The plan is written; nothing is until the user says so. With an approval callable the run
        # waits here and builds on in the same session (run 80f36044's build, a second process, re-read
        # 10 of the plan's files over 7 rounds); without one it ends and --resume <trace> builds on.
        answer, waited, planned = self._await_approval(run.instruction, run.family, run.plan, run.tracker, run.started,
                                                       run.history, run.recalled, run.prior, run.approval, run.on_planned)
        run.started += waited
        if answer is None:
            run.planned = planned
            if planned is None:
                run.stop_reason = "awaiting approval"
            return None
        if answer != "ok":
            # New words on the plan: revise it in the same session, then wait again.
            run.history.append({"role": "user", "content": (
                f"Revise the plan: {answer}\nKeep the steps that stand, add what it names, keep the "
                "Discarded lines that still hold, and write the whole revised plan as this step's evidence.")})
            step.status = "pending"
            run.revising = True
            self.on_event("note", "plan revision requested: " + answer[:120])
            return i
        return i + 1

    def _after_failed(self, run, step, outcome: str) -> int | None:
        """A step did not close: a pause when the budget ran out mid-build or the gates still refuse, a replan back to
        the build when one is left, else the end of the run with the step's outcome as its reason."""
        plan, tracker = run.plan, run.tracker
        step.status = "failed"
        if step.name in ("fix", "delete") and "budget spent" in outcome and plan.items:
            # The budget ran out mid-build (items unwritten, or a replanned fix of the red suite): not a
            # failure, a pause. The episode keeps the items' state and --resume continues at fix.
            step.status = "pending"
            run.stop_reason = f"paused ({outcome}; {planner.items_line(plan)})"
            trace_id = (run.prior or {}).get("trace_id") or format_trace_id(
                trace.get_current_span().get_span_context().trace_id)
            self.on_event("note", f"paused: {planner.items_line(plan)}; continue with --resume {trace_id[:8]}")
            return None
        # A gate that cannot run, or a reviewer that cannot answer, is not fixed by another fix pass.
        target = None if outcome.startswith(("gates unavailable", "review unavailable")) \
            else replan.replan(plan, step, tracker, outcome, run.history)
        if target is None and step.name == "gates":
            trace_id = (run.prior or {}).get("trace_id") or format_trace_id(
                trace.get_current_span().get_span_context().trace_id)
            run.stop_reason = self._pause_gates(step, plan, tracker, outcome, trace_id)
            return None
        if target is None:
            run.stop_reason = outcome
            return None
        self.on_event("plan", f"replan {tracker.replans[step.name]}: back to {target}")
        run.replanned = True
        return next(k for k, s in enumerate(plan.steps) if s.name == target)

    @staticmethod
    def _tooling_missing(plan) -> str:
        """Why the plan cannot be built yet, or "": it writes in a component whose toolchain is declared and not installed
        (the ERP's frontend: a package.json and no node_modules), so its gates could only answer "not installed" and
        would pause the build after it was paid for. A plan that writes elsewhere owes none of them."""
        targets: dict[str, list[str]] = {}
        for target in (target for item in plan.items for target in item.targets):
            found = layout.component_of(target)
            if found is not None:
                targets.setdefault(found.name, []).append(target)
        for name, paths in targets.items():
            missing = getattr(layout.adapter(layout.component(name)), "missing", None)
            why = missing(layout.component(name), paths) if missing else ""
            if why:
                return why
        return ""

    def _pause_gates(self, step, plan, tracker, outcome: str, trace_id: str) -> str:
        """The gates still refuse after the replans: the run pauses at them, like a budget spent in fix (--resume runs
        them again). Until 2026-11-16 the step was marked done and the episode "success" with the suite red: run
        b1a595b7 ended `result: success`, offered commits, and its report carried "ruby exited 1" as a footnote."""
        step.status = "pending"
        items = planner.items_line(plan)
        self.on_event("note", f"paused: {outcome}; continue with --resume {trace_id[:8]}")
        return f"paused (gates: {outcome}" + (f"; {items})" if items else ")")

    def _run_auto(self, step, history, tracker, plan=None) -> str:
        """A step the harness runs itself, with no chat (planner.AUTO_STEPS)."""
        if step.name in AUTO:
            return AUTO[step.name](self, step, plan, history, tracker)
        if step.name == "reproduce" and plan is not None and plan.family == "bug" and not planner.names_failure(plan.instruction):
            return self._start_reproduce(step, tracker)
        return self._run_suites(step, history, tracker)

    @staticmethod
    def _boundary(history, seeded, replanned: bool) -> int:
        # The seeded reads sit before the step boundary; they must not compact away. Nor may the round
        # that turned verify red: behind the boundary it was compacted before the session received it,
        # and the fix it was sent back to read "[compacted]" where the failures were (trace b020f329).
        if replanned:
            return working.last_round(history)
        return len(history) - (len(seeded) + 1 if seeded else 0)

        # No "episode recorded" note here: cli.closing_lines prints it beside the result line, and run dcc41ecc's log
        # carried this one before "answer ready" at the plan and twice at the end.
