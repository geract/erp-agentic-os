"""The gates step, run by the harness once the build closes: every stale check of what the run wrote, the proof that a
test notices each change, the review of the diff. And the same checks run early, when a build's last item is written."""
import contextvars
import json
import os
from concurrent.futures import ThreadPoolExecutor

from agentic_os_harness import layout
from agentic_os_harness.engine import planner, proof
from agentic_os_harness.engine.baseline import FINDING_ROLES
from agentic_os_harness.engine.calls import subject_of
from agentic_os_harness.engine.gates import suite_of
from agentic_os_harness.engine.reproduce import SUITES
from agentic_os_harness.tools import files, registry


# The families whose change a test can tell from the code before it: a refactor keeps behaviour, a delete leaves no file.
PROVEN_FAMILIES = ("bug", "add")


class GateStep:
    # Mixed into Engine: the verdicts are FinishGates' (self._gate_verdict, self._review), the calls are tracked by self._track.
    def _close_build(self, step, plan, history, tracker) -> bool:
        """The first pass of a bug's or an add's fix closes itself once every item is written: the harness runs the new
        tests and, green, writes fix's evidence from the items. Run a5 paid two rounds after its last write to run two tests
        and restate the plan. A red test stays in the transcript and the model goes on."""
        if (step.name not in planner.BUILD_STEPS or plan.family not in PROVEN_FAMILIES or tracker.replans or not plan.items
                or planner.pending_items(plan)):
            return False
        tests = sorted(p for p in tracker.written if layout.is_test(p))
        runs = [(check.name, {"paths": paths}) for check in layout.checks(role="test")
                if (paths := [p for p in tests if layout.component_of(p).name == check.component])]
        if not runs:
            return False
        # The checks the gates would send back, beside the tests: run a9's gates found a type the build had not changed
        # and the replan cost a second fix and gates pass (38 s). Accepted here, the gates do not run them again.
        checks = []
        for component in layout.components():
            mine = sorted(p for p in tracker.written if layout.component_of(p) is component)
            findings = [check for check in layout.checks(component.name) if check.role in FINDING_ROLES]
            created = [p for p in mine if p in tracker.created and p.endswith(component.suffixes)]
            tidy = getattr(layout.adapter(component), "tidy", None)
            if tidy and created and not all(tracker.ok.get(check.name) for check in findings):
                tidy(created)  # what its toolchain settles by itself in a file the run created (rubocop -a)
            checks += [(check.name, {"paths": paths}) for check in findings
                       if (paths := [p for p in mine if p.endswith(check.suffixes)]) and not tracker.ok.get(check.name)
                       and (check.installed is None or check.installed())]
        self._join_reproduce(plan, history, tracker)
        results = self._dispatch_gates(runs + checks, history, tracker, "gates", parallel=True)
        if not all(result.ok or tracker.ok.get(name) for (name, _), result in zip(runs + checks, results, strict=True)):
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

    def _run_gates(self, step, plan, history, tracker) -> str:
        """gates, run by the harness after fix: every stale gate of the code bases the run wrote, on every file it
        wrote, then the review of the diff, and the verdict the model's verify step used to be refused with. Run
        b7162acf's verify had the model make 12 gate calls in two passes; run 80f36044's second pass re-ran the whole
        Rails suite for frontend-only edits and reviewed the same 60k-character bundle twice. A red suite, a new
        offence or type error, a missing render test or a blocking finding is the step's verdict: replan returns to fix."""
        self._join_reproduce(plan, history, tracker)
        self._dispatch_gates(self._stale_gates(tracker), history, tracker, step.name, parallel=True)
        self._judge_red(tracker, plan)
        lines = [f"{suite_of(s)}: SUMMARY runs={s['runs']} failures={s['failures']} errors={s['errors']}"
                 for s in tracker.test_summaries if s["writes_at"] == tracker.writes_for(suite_of(s))
                 and not s.get("paths")]
        lines += [f"{name}: {said}" for name, said in tracker.gates.items() if name not in SUITES]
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
            # An inherited finding (a defect the diff copied or left where it was) goes to the report, not back to fix:
            # case 8 of the 2026-12-02 bench spent four replans and paused on an N+1 in a service the run never wrote.
            blocking = [f for f in tracker.review or [] if f["category"] in ("critical", "bug_risk") and not f.get("inherited")]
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

    def _dispatch_gates(self, runs, history, tracker, step_name: str, parallel: bool = False) -> list:
        """Run the named tools and put them in the transcript as a round the model asked for; their results, in order.
        parallel: the gates only read the tree, so none waits for another; what they said is tracked here, in order."""
        if not runs:
            return []
        ran = None
        if parallel:
            # One component at a time: run a3's Rails suite took 37.9 s beside tsc against 7.7 s alone. Inside one, side by
            # side. A tool that is no component's check goes with the first's.
            ran = [None] * len(runs)
            first = layout.components()[0].name
            sides = [found.component if (found := layout.check(name)) else first for name, _ in runs]
            for component in layout.components():
                batch = [i for i, side in enumerate(sides) if side == component.name]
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
        """The gates of the components the run wrote whose last verdict a write made stale: the first pass runs them all,
        a pass after a fix of frontend files runs the frontend's only (run 80f36044's second pass re-ran the Rails suite,
        rubocop and self_check, 10.4 s, with no Ruby file changed). A suite runs for a write to its component's code (or
        to anything of it, when its adapter says so); a linter or typecheck over the files of its own it wrote; the
        project's rules always, over the code written under the source directories or over all of it."""
        def fresh(suite: str) -> bool:
            return any(suite_of(s) == suite and not s.get("paths")
                       and s["writes_at"] == tracker.writes_for(suite) for s in tracker.test_summaries)
        runs: list[tuple[str, dict]] = []
        for name, written in self._owes(tracker).items():
            component = layout.component(name)
            code = [p for p in written if p.endswith(component.suffixes)]
            for check in layout.checks(name):
                paths = [p for p in written if p.endswith(check.suffixes)]
                if check.role == "test":
                    if (check.always or code) and (check.installed is None or check.installed()) and not fresh(check.label):
                        runs.append((check.name, {}))
                elif tracker.ok.get(check.name):
                    continue
                elif check.role == "rules":
                    inside = [p for p in paths if any(p.startswith(component.under(d) + "/") for d in component.source)]
                    runs.append((check.name, {"paths": inside} if inside else {}))
                elif paths:
                    runs.append((check.name, {"paths": paths}))
        return runs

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
