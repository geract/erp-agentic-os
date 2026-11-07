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

from agentic_os_harness import prompts, telemetry
from agentic_os_harness.engine import planner, replan
from agentic_os_harness.engine.backends import (CALL_RULE, LLM, RESULT_LABEL, ClaudeCLI, LLMError, Router, backend,
                                                cli_prompt, cut_fabricated, result_line, traced_chat)
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.gates import FinishGates, refused, unchecked_writes
from agentic_os_harness.engine.tracking import (GRAPHED, PATH_LINE, STAT_PATH, SURFACED, TEST_SUMMARY, WRITING_FAMILIES,
                                                Tracking)
from agentic_os_harness.memory import episodic, semantic, working
from agentic_os_harness.reflect import hypothesis, postmortem
from agentic_os_harness.tools import files, registry

# The backends, the finish gates and the tool tracking lived in this file until 2026-11-06; the tests and
# the evals still import them from here.
__all__ = ["CALL_RULE", "GRAPHED", "LLM", "PATH_LINE", "RESULT_LABEL", "STAT_PATH", "SURFACED", "TEST_SUMMARY",
           "TAG_CALL", "TEXT_CALL", "ClaudeCLI", "Engine", "LLMError", "Router", "backend", "cli_prompt", "cut_fabricated",
           "refused", "result_line", "subject_of", "text_calls", "traced_chat", "unchecked_writes"]

# The line a lesson cites travels with the path: `jsonApi.ts:676-681` seeds the window that holds 676, not 1-100.
LESSON_PATH = re.compile(r"\b((?:api|frontend)/[\w./-]+\.\w+)(?::(\d+))?")
# Llama sometimes writes the call as text instead of a structured tool_call.
TEXT_CALL = re.compile(r"<function=(\w+)>?(\{.*?\})>?</function>", re.DOTALL)
# Sonnet on the claude CLI (no native tools) falls back to its own syntax: <invoke name="x"><parameter name="k">v
# </parameter></invoke>, or <function=x> with the same <parameter> tags. Trace 0d3684f7 wrote 8 of its 28 rounds
# that way; none was executed, each was answered with a nudge and re-read 34-69k cached tokens.
TAG_CALL = re.compile(r'<(?:invoke name="|function=)(\w+)"?>(.*?)</(?:invoke|function)>', re.DOTALL)
PARAMETER = re.compile(r'<parameter name="(\w+)">(.*?)</parameter>', re.DOTALL)
# And the cross of both: `<function=finish_step{"evidence":"…"</parameter><parameter name="notes">…</parameter></function>`
# (round 7 of the same trace, a 4,524-character diagnosis written twice).
HYBRID_CALL = re.compile(r'<function=(\w+)\{"(\w+)":\s*"(.*?)"?\s*</parameter>(.*?)</(?:invoke|function)>', re.DOTALL)


def text_calls(content: str) -> list[tuple[str, str]]:
    """(name, json arguments) of every call written as text, in either syntax the model uses."""
    calls = TEXT_CALL.findall(content)
    if calls:
        return calls
    tagged = [(name, PARAMETER.findall(body)) for name, body in TAG_CALL.findall(content)]
    for name, key, value, body in HYBRID_CALL.findall(content):
        try:
            value = json.loads(f'"{value}"')  # the first value was started as a JSON string: \n is a newline
        except ValueError:
            pass
        tagged.append((name, [(key, value)] + PARAMETER.findall(body)))
    for name, parameters in tagged:
        if not parameters:
            continue
        spec = (registry.SPECS.get(name) or registry.FINISH_STEP["function"]).get("parameters", {}).get("properties", {})
        args = {}
        for key, value in parameters:
            kind = (spec.get(key) or {}).get("type")
            try:
                args[key] = int(value) if kind == "integer" else json.loads(value) if kind == "array" else value
            except ValueError:
                args[key] = value
        calls.append((name, json.dumps(args)))
    return calls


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
        # classify and postmortem are one-word / three-line answers; the judge and researcher keep the main model.
        # Fixed at high, not AGENT_EFFORT: that is the experiment's arm and must not move classify and postmortem.
        self.light = backend(light, effort="high") if light else self.llm
        self.on_event = on_event or (lambda kind, text: None)
        self.session = str(uuid.uuid4())  # the REPL reuses one Engine: its episodes share a session

    def run(self, instruction: str, resume: dict | None = None, approve: bool = True) -> dict:
        """approve=False stops a writing family after its plan step (planner.PLAN_STEP) with result `planned`: the user
        reads the plan and builds on with --resume. The REPL and the evals keep the default and run through."""
        # The approval (--resume, same instruction) continues the run it approves: one trace in Phoenix and one
        # trace id in the log. Run 4dff51e8 planned and run 6f26f9ac built, and the user read two of each.
        parent = None
        if resume and instruction == resume["instruction"] and resume.get("span_id"):
            parent = trace.set_span_in_context(trace.NonRecordingSpan(trace.SpanContext(
                int(resume["trace_id"], 16), int(resume["span_id"], 16), is_remote=True,
                trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED))))
        with using_session(self.session), telemetry.tracer().start_as_current_span(
                "run", context=parent, openinference_span_kind="agent") as span:
            span.set_input(instruction)
            try:
                episode = self._run(instruction, resume, approve)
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

    def _run(self, instruction: str, resume: dict | None = None, approve: bool = True) -> dict:
        started = time.monotonic()
        tracker = BudgetTracker()
        history = [{"role": "user", "content": instruction}]
        family, steps, recalled = "", [], []
        # The same instruction again (the approval, or a retry after the budget) continues the recorded episode.
        prior = resume if resume and instruction == resume["instruction"] else None
        try:
            system = prompts.get("system", ERP_ROOT=os.environ["ERP_ROOT"])
            # classify waits ~3 s on its own process (trace 6486630e: 3.64 s, then recall 1.68 s, then the
            # session boot inside chat 1): recall, the boot and the graph check need no family, so they run under it.
            with ThreadPoolExecutor(2) as pool:
                pending = pool.submit(contextvars.copy_context().run, semantic.recall, instruction)
                freshness = pool.submit(contextvars.copy_context().run, self._refresh_stale_graph)
                if hasattr(self.llm, "warm"):
                    self.llm.warm(system)
                family = planner.family_for(self.light, instruction, resume)
            recalled = pending.result()
            self.on_event("note", freshness.result())
            if family is None:
                family = "bug"
                self.on_event("note", "classifier reply unparseable; assuming family=bug")
            plan = planner.build_plan(family)
            steps = plan.steps
            if prior:
                # A run that spent its budget leaves its finished steps' evidence in the episode; the
                # next attempt starts where it stopped instead of paying for locate twice (878d3cd9: 31 rounds).
                done = {s["name"]: s["evidence"] for s in resume["steps"] if s["status"] == "done"}
                for step in plan.steps:
                    if step.name in done:
                        step.status, step.evidence = "done", done[step.name]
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
                self._start_tsc_baseline(tracker)

            guidance = prompts.get(f"family-{family}")
            if recalled:
                guidance += "\n\nLessons from earlier episodes (nearest first):\n" + "\n".join(
                    f"- {r['content']} ({r['source']})" for r in recalled)
                self.on_event("note", f"recalled {len(recalled)} lessons")
            # Trace c615c360: the lesson named the one file the answer cited, and reading it cost a
            # round (1.81 s chat + 0.66 s tools, and 8k tokens re-sent in the next).
            seeded = self._read_lesson_files(recalled, history, tracker) if family == "question" and not resume else []
            if seeded:
                guidance += ("\n\nRead for you before your first reply, because a lesson names them, in this order: "
                             + ", ".join(seeded) + ". Their results follow the question; do not read them again. "
                             "They are where an earlier run started, not the whole answer: search for what the "
                             "question names beyond them.")
            stop_reason = "completed"
            replanned = False
            i = next((k for k, s in enumerate(plan.steps) if s.status != "done"), len(plan.steps))
            while i < len(plan.steps):
                step = plan.steps[i]
                step.status = "running"
                self.on_event("step", f"-> {step.name}")
                with telemetry.tracer().start_as_current_span(step.name, openinference_span_kind="chain") as span:
                    span.set_input(step.goal)
                    if step.auto:
                        outcome = self._run_auto(step, history, tracker)
                    else:
                        boundary, replanned = self._boundary(history, seeded, replanned), False
                        outcome = self._run_step(step, plan, history, tracker, system, guidance, boundary)
                        seeded = []
                    span.set_output(outcome)
                if outcome == "done":
                    if step.no_change:
                        # No file the tools can write holds the cause: nothing is left to fix or to verify.
                        for rest in plan.steps[i + 1:]:
                            rest.status = "skipped"
                        self.on_event("note", "no source change: " + ", ".join(s.name for s in plan.steps[i + 1:])
                                      + " skipped")
                        break
                    if not approve and resume is None and step.name == planner.PLAN_STEP.get(plan.family):
                        # The plan is written; nothing is until the user says so (--resume <trace> builds on).
                        stop_reason = "awaiting approval"
                        self.on_event("note", "plan ready: nothing written; approve with --resume "
                                      + format_trace_id(trace.get_current_span().get_span_context().trace_id)[:8])
                        break
                    i += 1
                    continue
                step.status = "failed"
                target = replan.replan(plan, step, tracker, outcome)
                if target is None:
                    stop_reason = outcome
                    break
                self.on_event("plan", f"replan {tracker.replans[step.name]}: back to {target}")
                replanned = True
                i = next(k for k, s in enumerate(plan.steps) if s.name == target)
        except (httpx.HTTPError, LLMError) as exc:
            # The episode is the only record of the run; a provider error must not lose it.
            return self._episode(instruction, family, steps, "llm error", tracker, started, history, str(exc), recalled, prior)
        except KeyboardInterrupt:
            # Ctrl+C, and SIGHUP/SIGTERM through cli.interrupt_on_signals: record the run, then unwind.
            self._episode(instruction, family, steps, "interrupted", tracker, started, history, recalled=recalled, prior=prior)
            raise
        finally:
            for backend_ in {id(self.llm): self.llm, id(self.light): self.light}.values():
                if hasattr(backend_, "close"):
                    backend_.close()
        return self._episode(instruction, family, plan.steps, stop_reason, tracker, started, history, recalled=recalled,
                             prior=prior)

    def _run_step(self, step, plan, history, tracker, system, guidance, boundary=0) -> str:
        rejected, refusals = "", []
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
                        {"role": "system", "content": f"Round {tracker.rounds} of {tracker.max_rounds}."}]
            messages.extend(working.compact(history, boundary))
            message, _ = self.llm.chat(messages, registry.tools_for_step(step.name))
            calls = message.get("tool_calls") or []
            if not calls:
                calls = [{"id": f"text_{i}", "type": "function",
                          "function": {"name": name, "arguments": arguments}}
                         for i, (name, arguments) in enumerate(text_calls(message.get("content") or ""))]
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
            history.append({"role": "assistant", "content": message.get("content") or "",
                            "tool_calls": calls})
            done = False
            red = False
            blocked = False
            repeated = False
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = None
                if name == "finish_step":
                    args = args or {}
                    verdict = self._accept_finish(step, args, tracker, plan.family)
                    if verdict is True:
                        step.status = "done"
                        step.evidence = args.get("evidence") or tracker.kept_evidence.get(step.name, "")
                        step.notes = args.get("notes") or ""
                        step.no_change = (args.get("no_change") or "").strip()
                        if step.no_change:
                            step.evidence += "\n\n" + step.no_change  # what to run instead is part of the answer
                        tracker.note_step_done()
                        done = True
                        content = "Step accepted."
                        self.on_event("step", f"<- {step.name} done")
                    else:
                        content = f"Step not accepted yet: {verdict}"
                        self.on_event("note", f"{step.name} not accepted: {verdict}")
                        refusals.append(verdict)
                        # evals/traces.py reads the rejections back from here. It cannot read them off
                        # the chat spans: the CLI backend records what it sent, which is plain text and
                        # only the round's delta, so earlier rounds' rejections are not in the last one.
                        trace.get_current_span().set_attribute("finish_rejected", json.dumps(refusals))
                        # 62 episodes: after a rejection the model called a tool 13 times and repeated
                        # the same rejection twice; neither repeat was ever accepted afterwards.
                        repeated = verdict == rejected
                        rejected = verdict
                        # Dependents are a fact of the graph, not something more rounds can change.
                        blocked = step.name == "confirm" and bool(tracker.impact)
                elif args is None:
                    content = "ERROR: the arguments were not valid JSON"
                elif why := refused(plan.family, name, args):
                    content = f"ERROR: {why}"
                elif name == "edit_file" and args.get("path") not in tracker.files_read:
                    # The finish gates check reads after the fact; this stops the blind edit itself.
                    content = (f"ERROR: read {args.get('path')} with read_file before editing it; "
                               "edits to files this run has not read are refused")
                else:
                    surfaced = set(tracker.surfaced)
                    if name in ("edit_file", "remove_method"):
                        self._rubocop_baseline(args.get("path", ""), tracker)
                    result = registry.dispatch(name, args, step.name, llm=self._backend_for(name))
                    rejected = ""  # a tool ran: the next rejection is a fresh one, not a repeat
                    self._track(name, args, result, tracker)
                    content = (result.render() + self._owed_note(step, tracker, surfaced)
                               + self._baseline_note(name, result, tracker))
                    # Without the subject, sixteen distinct reads in one step print as the same line
                    # and exploration is indistinguishable from a stuck loop (run 20260920-203815).
                    subject = subject_of(args)
                    self.on_event("tool", f"{name} {subject} ok={result.ok} {result.duration:.1f}s {result.error}".replace("  ", " "))
                    # A red suite after the last write is the step's verdict; replan decides what follows.
                    red = red or (step.name == "verify" and name in ("run_tests", "run_vitest")
                          and self._red_after_write(tracker))
                history.append({"role": "tool", "tool_call_id": call.get("id", name),
                                "name": name, "subject": subject_of(args or {}), "content": content})
            tracker.end_round()
            if done:
                return "done"
            if blocked:
                return "dependents found"
            if red:
                return "verify red"
            if repeated:
                return f"finish rejected twice: {rejected}"

    def _backend_for(self, tool: str):
        # graph_overview writes eight sentences from the community reports: on the main model that one-shot
        # was 39,232 tokens and $0.350 of trace 619dbe42's $1.94. research keeps the main model (its critic).
        return self.light if tool == "graph_overview" else self.llm

    def _run_auto(self, step, history, tracker) -> str:
        """reproduce, run by the harness: both suites, no chat. Their output enters the transcript as tool results, so
        diagnose reads the failures; the SUMMARY lines are the step's evidence. Neither suite starting ends the run."""
        calls, results = [], []
        for i, name in enumerate(("run_tests", "run_vitest")):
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

    @staticmethod
    def _baseline_note(name, result, tracker) -> str:
        # The tool says red; the gate, which knows what the file carried before the run, says green: the model
        # must hear the gate, or it fixes what the task did not name (rounds 19-28 of trace 0d3684f7).
        if name == "run_tsc" and tracker.tsc_ok and not result.ok:
            return "\n(every error above predates this run in that file: the gate accepts them; fix only what the task names)"
        if name == "run_rubocop" and tracker.rubocop_ok and not result.ok:
            return "\n(the offences above predate this run or sit in files you did not write: the gate accepts them)"
        return ""

    @staticmethod
    def _owed_note(step, tracker, before: set) -> str:
        # The list of owed files arrived only with the refusal, after a whole finish_step had been
        # written: 13.5 s in locate and 29.0 s in diagnose of trace b020f329. The refusal stays as the backstop.
        new = tracker.surfaced - before - tracker.files_read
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
            lines.append(f"Evidence from {done[-1].name}:\n{done[-1].evidence}")
        hypothesis_line = hypothesis.line(tracker)
        if hypothesis_line:
            lines.append(hypothesis_line)
        return "\n".join(lines)

    def _read_lesson_files(self, recalled, history, tracker) -> list[str]:
        reads: dict[str, dict] = {}
        for r in recalled:
            for path, line in LESSON_PATH.findall(r["content"]):
                target = files.resolve(path)
                # Locales are never owed (SURFACED skips them, _track drops them): trace 619dbe42 seeded
                # en.json and es.json lines 1-100 and carried them for fourteen turns.
                if path in reads or "/locales/" in path or target is None or not target.is_file():
                    continue
                reads[path] = {"path": path, "start_line": int(line)} if line else {"path": path}
        if not reads:
            return []
        calls = [{"id": f"lesson_{i}", "type": "function",
                  "function": {"name": "read_file", "arguments": json.dumps(args)}}
                 for i, args in enumerate(reads.values())]
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call, (path, args) in zip(calls, reads.items(), strict=True):
            result = registry.dispatch("read_file", args, "locate", llm=self.llm)
            self._track("read_file", args, result, tracker)
            history.append({"role": "tool", "tool_call_id": call["id"], "name": "read_file", "subject": path,
                            "content": result.render()})
            self.on_event("tool", f"read_file {path} ok={result.ok} (named by a lesson)")
        return list(reads)

    def _episode(self, instruction, family, steps, stop_reason, tracker, started, history, error="", recalled=(), prior=None):
        context = trace.get_current_span().get_span_context()
        # The episode this run continues (run(): same instruction): its trace id, and its counts under this run's.
        prior = prior or {}
        episode = {
            "trace_id": prior.get("trace_id") or format_trace_id(context.trace_id),
            "span_id": format_span_id(context.span_id),
            "instruction": instruction,
            "family": family,
            "steps": [asdict(step) for step in steps],
            "result": ("planned" if stop_reason == "awaiting approval"
                       else "success" if steps and all(s.status in ("done", "skipped") for s in steps) else "stopped"),
            "stop_reason": stop_reason,
            "rounds": tracker.rounds + prior.get("rounds", 0),
            "duration": round(time.monotonic() - started + prior.get("duration", 0), 1),
            "error": error,
            "replans": tracker.replans,
            "unchecked": unchecked_writes(tracker),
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
            "files_read": sorted(tracker.files_read | set(prior.get("files_read") or [])),
            "gates": dict(tracker.gates),
            "trace": history,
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
        episode["lessons"] = ("" if stop_reason in ("interrupted", "awaiting approval")
                              else postmortem.lessons(self.light, episode))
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
        self.on_event("note", f"episode recorded, trace {episode['trace_id']}")
