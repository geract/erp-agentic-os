import json
import os
import time

from agentic_os_harness import layout
from agentic_os_harness.engine.state import Checks, Commits, Progress, Reading, Refusals, Writes

# The build's budget follows the approved plan, not the eval tasks' 32: fix of trace 3d14e304 spent 32 rounds on
# about nine of fourteen items (3.6 rounds each) and stopped, with 479 s over 45 rounds (10.6 s a round). A round
# that writes a whole test file and runs it took 20 s (run 20261107-123610: 618 s over 31 rounds), and that run
# stopped on a 540 s clock with every item written and the suite one replan from green.
BASE_ROUNDS = 12  # a fix after the gates' findings, and slack
ROUNDS_PER_ITEM = 4
SECONDS_PER_ROUND = 30


# The parts of the tracker (engine/state.py), each with the fields that change for one reason.
PARTS = (Progress, Reading, Refusals, Writes, Checks, Commits)


class BudgetTracker(*PARTS):
    """Everything a run tracks, in one object the gates, the tracking and the loop read flat. The state is its parts';
    here are the budget's arithmetic and the events that count as progress and touch more than one part."""

    def __init__(self):
        for part in PARTS:
            part.__init__(self)
        self.baselines.old = self.pre_write

    def note_call(self, name: str, args: dict, ok: bool):
        # Run 20260917-113413 died after four distinct, successful searches: exploration that is not
        # a repeat is progress; the same call again is the loop this counter exists to stop.
        key = (name, json.dumps(args, sort_keys=True))
        if ok and key not in self.calls_seen:
            self.calls_seen.add(key)
            self._evidence = True

    def start_round(self):
        self.rounds += 1
        self._evidence = False

    def note_read(self, path: str):
        self.seen_paths.add(path)
        if path not in self.files_read:
            self.files_read.add(path)
            self._evidence = True

    def note_range(self, path: str):
        self.seen_paths.add(path)
        if path not in self.ranges_read:
            self.ranges_read.add(path)
            self._evidence = True

    def note_write(self, path: str, created: bool = False):
        self.seen_paths.add(path)
        self.written.add(path)
        if created:
            self.created.add(path)  # the report's Rollback line deletes these and checks out the rest
        self.writes += 1
        self.changed_since_review.add(path)
        self.shown_whole.pop(path, None)  # what the session saw of it is no longer the file
        # A write invalidates the earlier green signals of its component: they described other code. A file of none
        # counts for all.
        side = self.side_of(path)
        for name in self.writes_by:
            if side in (name, None):
                self.writes_by[name] += 1
                for check in layout.checks(name):
                    self.gates.pop(check.name, None)
                    if check.name in self.ok:
                        self.ok[check.name] = False
        self._evidence = True

    def note_tests(self, summary: dict):
        summary["writes_at"] = self.writes_for(summary.get("suite") or layout.suite().label)
        if not self.test_summaries or summary != self.test_summaries[-1]:
            self._evidence = True
        self.test_summaries.append(summary)

    def note_step_done(self):
        self._evidence = True

    def end_round(self):
        self.idle_rounds = 0 if self._evidence else self.idle_rounds + 1

    def size_for(self, items: int):
        """The rounds and seconds the pending plan items need, on top of what this run already spent; with none
        pending (a resumed fix of the red suite, run 20261107-124943) the base alone. An explicit
        AGENT_MAX_ROUNDS / AGENT_MAX_SECONDS (the evals) stays the cap."""
        if "AGENT_MAX_ROUNDS" not in os.environ:
            self.max_rounds = self.rounds + BASE_ROUNDS + ROUNDS_PER_ITEM * items
        if "AGENT_MAX_SECONDS" not in os.environ:
            self.max_seconds = SECONDS_PER_ROUND * self.max_rounds

    def rounds_left(self) -> int:
        """What the log and the report call the budget: the rounds still to spend, not the total so far."""
        return self.max_rounds - self.rounds

    def extend(self, rounds: int):
        """A replan is work the plan did not count: the budget grows with it, under the same explicit caps."""
        if "AGENT_MAX_ROUNDS" not in os.environ:
            self.max_rounds += rounds
        if "AGENT_MAX_SECONDS" not in os.environ:
            self.max_seconds += SECONDS_PER_ROUND * rounds

    def exhausted(self) -> str | None:
        if self.rounds >= self.max_rounds:
            return f"round budget spent ({self.max_rounds})"
        if time.monotonic() - self.started > self.max_seconds:
            return f"wall-clock budget spent ({self.max_seconds}s)"
        if self.idle_rounds >= self.no_progress_limit:
            return f"no new evidence in {self.no_progress_limit} rounds"
        return None
