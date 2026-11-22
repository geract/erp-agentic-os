"""A bug's reproduce when nothing the instruction says is red: the suites run behind the plan instead of in front of
it, and what they said is settled when the plan closes or before the next suite starts."""
import contextvars
from concurrent.futures import ThreadPoolExecutor

from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.gates import suite_of
from agentic_os_harness.engine.seeding import FAILING_TESTS
from agentic_os_harness.tools import files, registry


SUITES = tuple(check.name for check in layout.checks(role="test"))  # the ERP's run_tests and run_vitest


class Reproduce:
    # Mixed into Engine: the suites' results are tracked like any call (self._track) and told through self.on_event.
    def _start_reproduce(self, step, tracker) -> str:
        """Both suites behind the plan: nothing the instruction says is red, so diagnose has nothing to wait for. A red
        one reopens the plan at its finish (_settle_reproduce)."""
        pool = ThreadPoolExecutor(max(1, len(SUITES)))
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
        lines = [f"{suite_of(s)}: SUMMARY runs={s['runs']} failures={s['failures']} errors={s['errors']}"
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

    def _run_suites(self, step, history, tracker) -> str:
        """reproduce, run by the harness: both suites, no chat. Their output enters the transcript as tool results, so
        diagnose reads the failures; the SUMMARY lines are the step's evidence. Neither suite starting ends the run."""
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
        lines = [f"{suite_of(s)}: SUMMARY runs={s['runs']} failures={s['failures']} errors={s['errors']}"
                 for s in tracker.test_summaries]
        lines += [f"{name}: {why}" for name, why in tracker.runner_errors.items()]
        if tracker.last_failure:
            lines.append(f"first failure: {tracker.last_failure}")
        step.status, step.evidence = "done", "\n".join(lines)
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"
