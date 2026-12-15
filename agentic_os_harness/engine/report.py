"""The report of a build, written by the harness from what it already holds: the approved plan, the line the build
wrote for each item, the review and what no gate read."""
import os
import re

from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.gates import unchecked_writes


class Report:
    # Mixed into Engine: the step closes like every other (self.on_event).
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
        # The Goal only: Prior art, Risks, each step's planned text and Discarded are in the plan the user approved, and the
        # report repeated them (case 29 of the 2026-12-02 pilot: 16,349 characters, retyped whole by the skill).
        lines = [labelled("Goal") or f"**Goal:** {plan.instruction}"]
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
            if item.status == "done" and what:
                lines.append(f"{item.n}. {what}")  # fix's line names the file:line and what changed there
                continue
            tail = {"done": " - done", "deferred": f" - deferred: {item.reason}",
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
        step.status, step.evidence = "done", "\n".join(lines).rstrip()
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"
