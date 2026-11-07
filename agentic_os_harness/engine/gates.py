import os
import re

from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.tracking import WRITING_FAMILIES
from agentic_os_harness.reflect import review
from agentic_os_harness.tools import node

NUMBERED = re.compile(r"^\s*\d+\.")


def refused(family: str, name: str, args: dict) -> str:
    # Runs created stub files for classes they could not find, and rewrote assertions to match the bug.
    if family == "bug" and name == "write_file":
        return "a bug fix changes existing files; nothing new is created for this task"
    if family == "bug" and name == "edit_file" and layout.is_test(args.get("path", "")):
        return "the bug is in the code under test; the tests are read-only for this task"
    # The runs >= baseline floor in verify catches deleted tests, not weakened assertions.
    if family == "refactor" and name in ("edit_file", "write_file") and layout.is_test(args.get("path", "")):
        return "a refactor preserves behaviour; the tests are read-only for this task"
    return ""


def unchecked_writes(tracker) -> list[str]:
    """Files this run wrote that none of its gates can read: Ruby for the API, TypeScript for the frontend."""
    return sorted(path for path in tracker.written if not path.endswith((".rb", ".ts", ".tsx")))


class FinishGates:
    # What finish_step must show before a step closes. Mixed into Engine: the gates read self.llm and self.on_event.
    @staticmethod
    def _owes(tracker) -> tuple[bool, list[str]]:
        """Whose gates a run owes: the Ruby ones unless it wrote only frontend files, and the frontend files it wrote."""
        frontend = [p for p in tracker.written if layout.in_frontend(p)]
        return len(frontend) < len(tracker.written) or not frontend, frontend

    def _red_after_write(self, tracker) -> bool:
        last = tracker.test_summaries[-1] if tracker.test_summaries else None
        if not (last and (last["failures"] or last["errors"]) and last["writes_at"] == tracker.writes):
            return False
        # Only the suite of a code base the run wrote: trace b020f329 changed frontend/.env, the API suite was
        # red before it did (47 errors), and that red sent it back to a fix with nothing left to write.
        rails, frontend = self._owes(tracker)
        return rails if last.get("suite", "rails") == "rails" else bool(frontend)

    def _accept_finish(self, step, args, tracker, family="bug"):
        # A finish refused for the files it left unread keeps its evidence, so the next one may bring notes
        # alone: trace fcbf202c wrote 4,530 characters, was refused, and wrote 8,153 more.
        evidence = (args.get("evidence") or "").strip() or tracker.kept_evidence.get(step.name, "")
        if not evidence:
            return "evidence must not be empty"
        no_change = (args.get("no_change") or "").strip()
        if no_change:
            # Trace fcbf202c: the cause was a stale build, fix refused three finishes over 31.9 s and the run
            # ended as a failure. The three runs before it closed the same report by editing .env files.
            if family != "bug" or step.name not in ("diagnose", "fix"):
                return "no_change is only for a bug's diagnose or fix step"
            if tracker.writes:
                return "no_change contradicts the files this run wrote: " + ", ".join(sorted(tracker.written))
            if not any(path in no_change for path in tracker.seen_paths):
                return "no_change must cite the file the tools showed that holds the cause, exactly as shown"
        if step.name == "review":
            if not tracker.status_seen:
                return "call git_status first"
            # git_status names the files; the step's goal is to have read each one's change.
            missing = sorted(tracker.status_paths - tracker.diffed - tracker.files_read)
            if missing:
                return "git_diff or read_file each changed file first: " + ", ".join(missing)
        if step.name == "commit" and not tracker.commits:
            return "no commit has been made yet"
        if step.name in ("fix", "delete") and tracker.writes <= tracker.writes_before_fix and not no_change:
            return "no file has been written yet"
        if step.name == "confirm":
            if tracker.impact is None:
                return "run graph_impact on what you will delete first"
            if tracker.impact:
                return "graph_impact found dependents; the delete stops here"
        if step.name in ("locate", "diagnose"):
            # Run 409cf53b: search_repo listed purchase_order_line.rb and invoice_line.rb; the answer
            # read neither and said so. Once per step, so a repeated finish does not end the run.
            # A file is settled when it was read, or named in the notes (or, as before, in the evidence).
            notes = args.get("notes") or ""
            named = evidence + "\n" + notes
            # A notes line that opens with a glob settles a group: the 43 services one search listed took 5,780
            # characters of notes, a line each (trace fcbf202c). `*` stays inside its directory, so no
            # "frontend/*" settles a tree.
            groups = [re.compile(re.escape(head).replace(r"\*", "[^/]*"))
                      for head in (line.split(":", 1)[0].strip() for line in notes.splitlines()) if "*" in head]
            # Dismissed once: the 38 files locate named in its notes were all owed again in diagnose (trace b020f329).
            tracker.dismissed.update(p for p in tracker.surfaced if p in named or any(g.fullmatch(p) for g in groups))
            missing = sorted(tracker.surfaced - tracker.files_read - tracker.dismissed)
            if missing and step.name not in tracker.coverage_nudged:
                tracker.coverage_nudged.add(step.name)
                tracker.kept_evidence[step.name] = evidence
                # The whole list: a cut at 20 hid the rest, and the next finish was refused for them.
                return ("search_repo or the graph listed files you neither read nor mention: " + ", ".join(missing)
                        + "; read them or name each in notes with why it does not matter (a notes line that opens "
                        "with a glob, as frontend/src/services/*Service.ts: why, names a group). Your evidence is "
                        "kept: the next finish_step needs only notes, and evidence again only when what you read "
                        "changes it")
            if not any(path in evidence for path in tracker.files_read if not layout.is_test(path)):
                return "cite a file you read outside the tests: the code the failing test exercises"
        if step.name != "verify" and not any(path in evidence for path in tracker.seen_paths):
            return ("evidence must cite a file the tools showed, exactly as shown "
                    "(a path you read or wrote, or file:line from the test output)")
        if step.name == "verify":
            # Each code base has its own gates: the Ruby ones unless the run wrote only frontend files,
            # the vitest/tsc/eslint ones whenever it wrote any.
            rails, frontend = self._owes(tracker)
            if rails:
                verdict = self._verify_rails(tracker, family)
                if verdict is not True:
                    return verdict
            if frontend:
                verdict = self._verify_frontend(tracker, family)
                if verdict is not True:
                    return verdict
            unchecked = unchecked_writes(tracker)
            if unchecked and not all(path in evidence for path in unchecked):
                return ("the Ruby and TypeScript gates cannot see " + ", ".join(unchecked)
                        + ": name each one in the evidence and say what proves it instead")
            # The suite, rubocop and self_check never read the diff. An independent one-shot read of
            # it (jerareview's four categories) is the last gate; AGENT_REVIEW=off is the control arm.
            if os.environ.get("AGENT_REVIEW", "on") != "off":
                if tracker.review_at != tracker.writes:
                    # One review per state of the tree: a finish_step repeated without a write pays no second call.
                    bundle = review.collect(sorted(tracker.written))
                    tracker.review, tracker.review_at = review.findings(self.llm, family, bundle), tracker.writes
                    self.on_event("note", "review unavailable" if tracker.review is None
                                  else f"review: {len(tracker.review)} findings")
                blocking = [f for f in tracker.review or [] if f["category"] in ("critical", "bug_risk")]
                if blocking:
                    return ("review found " + "; ".join(f"[{f['category']}] {f['file']}:{f['line']} - {f['description']}"
                                                        for f in blocking[:3])
                            + "; fix it in this step and run the suite again")
        return self._report_shape(step, evidence, tracker, family, bool(no_change))

    @staticmethod
    def _report_shape(step, evidence, tracker, family, no_change):
        """The plan step and the terminal step of a writing family print as the user's plan / report: jerabot's shape,
        checked last so a red gate never asks for the report to be rewritten. Refused once; the second comes through."""
        terminal = step.name == "verify" or no_change
        if family not in WRITING_FAMILIES or not (terminal or step.name == planner.PLAN_STEP.get(family)):
            return True
        if step.name in tracker.shape_nudged:
            return True
        cited = tracker.written if step.name == "verify" else tracker.seen_paths
        steps = [line for line in evidence.splitlines() if NUMBERED.match(line)]
        if "**Goal:**" in evidence and any(any(path in line for path in cited) for line in steps):
            return True
        tracker.shape_nudged.add(step.name)
        what = "a file you wrote" if step.name == "verify" else "a path the tools showed"
        return ("this step's evidence is what the user reads: write it again, whole, in the language of the instruction, "
                "as **Goal:** one line, **Prior art:** one line, numbered steps each citing " + what +
                " with the change and " + ("the gate line that proves it" if terminal else "the gate that will prove it")
                + ", then Discarded: one bullet per thing left untouched, with why")

    def _verify_rails(self, tracker, family):
        baseline = int(os.environ.get("AGENT_BASELINE_RUNS", "627")) + (1 if family == "add" else 0)
        # The whole suite green after the last write is the verdict; a green named-file run after
        # it only adds a check. Episode 957f8d7a ran three files after its green suite, was refused
        # for "8 runs", and spent its budget on a re-run that hung.
        summaries = [s for s in tracker.test_summaries if s.get("suite", "rails") == "rails"]
        last = summaries[-1] if summaries else None
        green = last is not None and not (last["failures"] or last["errors"])
        for i in range(len(summaries) - 1, -1, -1):
            if summaries[i]["runs"] >= baseline:
                if summaries[i]["writes_at"] == tracker.writes and \
                        not any(s["failures"] or s["errors"] for s in summaries[i:]):
                    last, green = summaries[i], True
                break
        if last is None or last["writes_at"] != tracker.writes:
            return "run the test suite after the last write"
        if not green:
            return f"the last test run is red: {last['failures']} failures, {last['errors']} errors"
        if last["runs"] < baseline:
            # run_tests takes paths now, and a named-file run lands here: saying so beats
            # leaving the model to guess why a green suite was refused.
            return (f"the last test run has {last['runs']} runs, fewer than {baseline}"
                    + (": an add needs a new test" if family == "add"
                       else "; call run_tests without paths, verify needs the whole suite"))
        if not tracker.rubocop_ok:
            return "run rubocop on the touched files first; no new offence may sit in the files you wrote"
        if not tracker.selfcheck_ok:
            return "run self_check first"
        return True

    def _verify_frontend(self, tracker, family):
        # The same shape as the Ruby gates: vitest green after the last write, with at least the
        # baseline's tests (one more for an add), then tsc on the written files and eslint.
        # tsc and eslint read TypeScript. A .env or a .json is one of unchecked_writes: named in the evidence instead.
        typescript = any(p.endswith((".ts", ".tsx")) for p in tracker.written if layout.in_frontend(p))
        if node.vitest_installed():
            baseline = int(os.environ.get("AGENT_FRONTEND_BASELINE_RUNS", "0")) + (1 if family == "add" else 0)
            summaries = [s for s in tracker.test_summaries if s.get("suite") == "vitest"]
            last = summaries[-1] if summaries else None
            if last is None or last["writes_at"] != tracker.writes:
                return "run run_vitest after the last write"
            if last["failures"] or last["errors"]:
                return f"the last vitest run is red: {last['failures']} failures, {last['errors']} errors"
            if last["runs"] < baseline:
                return (f"the last vitest run has {last['runs']} tests, fewer than {baseline}"
                        + (": an add needs a new test" if family == "add" else "; call run_vitest without paths"))
        elif typescript:
            # The ERP's frontend declares no vitest (frontend/CLAUDE.md), so a summary could never arrive and
            # no run that wrote there could finish. Once it is installed the suite gates again.
            self.on_event("note", f"vitest is not installed in {layout.FRONTEND_DIR}/: verify runs tsc and eslint only")
        if not typescript:
            return True
        if not tracker.tsc_ok:
            return "run run_tsc on the files you wrote first; no new type error may sit in them"
        if not tracker.eslint_ok:
            return "run run_eslint on the files you wrote first"
        return True
