"""One step's rounds: what the model is told each round, the calls its reply makes, and how each is answered (a tool
run and tracked, a finish_step judged by the gates) until the step closes or the budget ends."""
import json
from dataclasses import dataclass, field

from opentelemetry import trace

from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import ROUNDS_PER_ITEM
from agentic_os_harness.engine.calls import prose_finish, repair_args, subject_of, text_calls
from agentic_os_harness.engine.gates import red_suites, refused
from agentic_os_harness.engine.gatestep import PROVEN_FAMILIES
from agentic_os_harness.engine.reproduce import SUITES
from agentic_os_harness.engine.tracking import TEST_SUMMARY, WRITING_FAMILIES
from agentic_os_harness.memory import working
from agentic_os_harness.reflect import hypothesis
from agentic_os_harness.tools import files, registry


PLAN_WINDOW = 60  # lines of a read from start_line while a plan is written, when it names no end_line
# Rounds of research before a bug's or an add's plan is written, unless the instruction says all/every. The plan's cost is
# rounds times context: control run 66208fe5 and run fcde00df wrote the same plan after 12 rounds, and the files it
# rests on were all read by round 6 (run fcde00df: $0.38, 372,220 cached). At 5, seven of the 30 cases of the 2026-12-02
# bench against jerabot closed their plan in round 5 with the cause unproven and the file that held it unread.
PLAN_ROUNDS = 10


@dataclass
class StepState:
    """What the rounds of one step share: where it began, the finish_step refusals so far, and what the round in hand
    decided."""
    began: int  # the run's round count when the step started
    rejected: str = ""  # the last refusal: the same one twice in a row ends the step
    refusals: list = field(default_factory=list)
    done: bool = False
    blocked: bool = False  # a delete met dependents: more rounds change nothing
    repeated: bool = False


class Rounds:
    # Mixed into Engine: the chat is self.llm's, a call is dispatched and tracked (self._track), a finish is FinishGates'.
    def _run_step(self, step, plan, history, tracker, system, guidance, boundary=0) -> str:
        state = StepState(tracker.rounds)
        while True:
            reason = tracker.exhausted()
            if reason:
                return reason
            tracker.start_round()
            research_over = self._research_left(step, plan, tracker, state.began) < 0
            message = self._ask(step, plan, history, tracker, system, guidance, boundary, state.began, research_over)
            calls = self._calls_of(message, step, plan)
            if not calls:
                self._nudge(history, message.get("content") or "")
                tracker.end_round()
                continue
            history.append({"role": "assistant", "content": message.get("content") or "",
                            "tool_calls": calls})
            state.done = state.blocked = state.repeated = False
            for call in calls:
                self._answer(call, step, plan, history, tracker, state, research_over)
            if tracker.owed_reads:
                self._read_owed(history, tracker)
            tracker.end_round()
            if not state.done and self._close_build(step, plan, history, tracker):
                return "done"
            if state.blocked:
                return "dependents found"
            if state.done:
                return "done"
            if state.repeated:
                return f"finish rejected twice: {state.rejected}"

    def _ask(self, step, plan, history, tracker, system, guidance, boundary, began: int, research_over: bool) -> dict:
        """One chat of the step: the system blocks, the transcript compacted behind the boundary, and the step's tools
        (finish_step alone once research is over). The model's reply."""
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
        offered = registry.tools_for_step(step.name, kept=step.name in tracker.kept_evidence, one_area=self._one_area(plan),
                                          gates_later=not tracker.replans,
                                          bounded=self._research_left(step, plan, tracker, began) < PLAN_ROUNDS + 1)
        message, _ = self.llm.chat(messages, [t for t in offered if t["function"]["name"] == "finish_step"]
                                   if research_over else offered)
        return message

    def _calls_of(self, message: dict, step, plan) -> list:
        """The calls a reply makes: its structured ones, else the ones it wrote as text, else the finish_step a long
        prose reply stands for. [] when it made none."""
        calls = message.get("tool_calls") or []
        if not calls:
            calls = [{"id": f"text_{i}", "type": "function",
                      "function": {"name": name, "arguments": arguments}}
                     for i, (name, arguments) in enumerate(text_calls(message.get("content") or ""))]
        if not calls:
            calls = prose_finish(step, plan.family, message.get("content") or "") or []
            if calls:
                self.on_event("note", "prose reply taken as finish_step")
        # The same call twice in one reply (experiment 46, add_scope_product: four pairs in its first reply)
        # would put its result in the transcript twice; the first copy stands for both.
        return list({(c["function"]["name"], c["function"]["arguments"]): c for c in reversed(calls)}.values())[::-1]

    @staticmethod
    def _nudge(history, content: str):
        """A reply that made no call goes back with what to do instead."""
        # A block whose JSON never closed parses as no call at all, and the generic nudge sent
        # the model hunting for the wrong mistake: round 38 of trace 878d3cd9 was spent this way.
        nudge = ("A <function=...> block was there but no arguments could be read from it: the JSON "
                 "must open and close on the same block. Write the call again."
                 if "<function=" in content else
                 "Use one of the provided tools, or finish_step when the goal is met.")
        history.append({"role": "assistant", "content": content})
        history.append({"role": "user", "content": nudge})

    def _answer(self, call: dict, step, plan, history, tracker, state, research_over: bool):
        """One call answered in the transcript: finish_step by the gates, a refused call with why, any other by its tool."""
        name = call["function"]["name"]
        try:
            args = repair_args(json.loads(call["function"]["arguments"] or "{}"))
        except json.JSONDecodeError:
            args = None
        if name == "finish_step":
            args = args or {}
            content = self._finish(step, args, plan, tracker, state)
        elif args is None:
            content = "ERROR: the arguments were not valid JSON"
        elif research_over:
            content = ("ERROR: research is over: write the plan with finish_step from what you read; name what you did "
                       "not read in notes, not in Discarded")
        elif why := refused(plan.family, name, args, plan.forbidden, red_suites(tracker), tracker.created):
            content = f"ERROR: {why}"
        elif name == "read_file" and (seen := self._already_whole(args, tracker)):
            content = seen
        elif name == "edit_file" and args.get("path") not in tracker.files_read | tracker.ranges_read:
            # The finish gates check reads after the fact; this stops the blind edit itself. A range read
            # counts: edit_file matches `old` exactly once or refuses, and run dcc41ecc read jsonApi.ts
            # (1,930 lines) in 7 windows for one edit after diagnose had shown the lines.
            content = (f"ERROR: read {args.get('path')} with read_file before editing it; "
                       "edits to files this run has not read are refused")
        else:
            content, args = self._use(name, args, step, plan, history, tracker, state)
        history.append({"role": "tool", "tool_call_id": call.get("id", name),
                        "name": name, "subject": subject_of(args or {}), "content": content})

    def _finish(self, step, args: dict, plan, tracker, state) -> str:
        """finish_step, judged by the gates: accepted, the step closes with its evidence (and the plan step's becomes
        the plan's items); refused, the verdict goes back and is kept for the postmortem."""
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
            state.done = True
            # A confirm closed with no_change names a caller the graph missed: the same stop as impact's.
            state.blocked = state.blocked or (step.name == "confirm" and bool(step.no_change))
            if state.blocked:
                # The plan this confirm wrote is not built: its items are not pending work (trace db2c2052).
                for item in planner.pending_items(plan):
                    item.status, item.reason = "skipped", "dependents found"
            self.on_event("step", f"<- {step.name} done")
            return "Step accepted."
        self.on_event("note", f"{step.name} not accepted: {verdict}")
        state.refusals.append(verdict)
        tracker.rejections.append(verdict)  # the episode's record: the postmortem judges from it
        # evals/traces.py reads the rejections back from here. It cannot read them off
        # the chat spans: the CLI backend records what it sent, which is plain text and
        # only the round's delta, so earlier rounds' rejections are not in the last one.
        trace.get_current_span().set_attribute("finish_rejected", json.dumps(state.refusals))
        # 62 episodes: after a rejection the model called a tool 13 times and repeated
        # the same rejection twice; neither repeat was ever accepted afterwards.
        state.repeated = verdict == state.rejected
        state.rejected = verdict
        # Dependents are a fact of the graph, not something more rounds can change.
        state.blocked = step.name == "confirm" and bool(self.target_impact(tracker, plan))
        return f"Step not accepted yet: {verdict}"

    def _use(self, name: str, args: dict, step, plan, history, tracker, state) -> tuple[str, dict]:
        """A tool run for the model: tracked, with what the transcript says of it and the arguments it ran with."""
        surfaced = set(tracker.surfaced)
        args = self._read_args(name, args, plan, step, tracker)
        if name in SUITES:
            self._join_reproduce(plan, history, tracker)
        if name in ("edit_file", "write_file", "remove_method"):
            self._keep_before(args.get("path", ""), tracker)
        result = registry.dispatch(name, args, step.name, llm=self._backend_for(name))
        state.rejected = ""  # a tool ran: the next rejection is a fresh one, not a repeat
        self._track(name, args, result, tracker)
        planner.refresh_items(plan, tracker)
        # Green, a suite's output is its count: run a5's two new tests sent back 6,538 tokens of log.
        green = TEST_SUMMARY.search(result.content) if name in SUITES and result.ok else None
        content = (green.group(0) if green else result.render() + self._owed_note(step, tracker, surfaced)
                   + self._baseline_note(name, result, tracker))
        # Without the subject, sixteen distinct reads in one step print as the same line
        # and exploration is indistinguishable from a stuck loop (run 20260920-203815).
        self.on_event("tool", self._tool_line(name, args, result, tracker))
        return content, args

    @staticmethod
    def _already_whole(args: dict, tracker) -> str:
        """A whole read of a file this session was already shown whole and that nothing wrote since: a note, not the file.
        8-15% of what the pilot's plans read was such a repeat (service_order.rb, 14,502 characters, twice in 8a644ecb).
        A range still reads, so a backend whose transcript was compacted can always have the lines back."""
        path = args.get("path", "")
        if args.get("end_line") or int(args.get("start_line") or 1) > 1 or args.get("outline") or path not in tracker.shown_whole:
            return ""
        return (f"{path} is already in this session, whole and unchanged since round {tracker.shown_whole[path]}: use what "
                "was shown; read_file with start_line and end_line reads part of it again")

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

    @staticmethod
    def _one_area(plan) -> bool:
        """The instruction covers one area (understood: scope [], not all): the whole-codebase tools stay out."""
        understood = plan.understood
        return bool(understood) and not understood["scope"] and not understood["all"]

    def _backend_for(self, tool: str):
        # graph_overview writes eight sentences from the community reports: on the main model that one-shot
        # was 39,232 tokens and $0.350 of trace 619dbe42's $1.94. research keeps the main model (its critic).
        return self.light if tool == "graph_overview" else self.llm

    @staticmethod
    def _owed_note(step, tracker, before: set) -> str:
        # The list of owed files arrived only with the refusal, after a whole finish_step had been
        # written: 13.5 s in locate and 29.0 s in diagnose of trace b020f329. The refusal stays as the backstop.
        new = tracker.surfaced - before - tracker.files_read - tracker.ranges_read
        if not new or step.name not in ("locate", "diagnose"):
            return ""
        return (f"\n({len(new)} of these files are now owed: read each, or name it in finish_step notes "
                "with why it does not matter)")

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
