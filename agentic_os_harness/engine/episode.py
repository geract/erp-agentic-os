"""The record of a run: the episode written to disk when it ends (or while it waits for the user's word on a plan), the
postmortem that closes it and the bill it carries."""
import contextvars
import threading
import time
from dataclasses import asdict

from opentelemetry import trace
from opentelemetry.trace import format_span_id, format_trace_id

from agentic_os_harness import telemetry
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.gates import unchecked_writes
from agentic_os_harness.memory import episodic, semantic
from agentic_os_harness.reflect import hypothesis, postmortem


class Episodes:
    # Mixed into Engine: the bill is read off its backends (self.llm, self.light), the lesson is the light model's.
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
