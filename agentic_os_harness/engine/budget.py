import json
import os
import time


class BudgetTracker:
    def __init__(self):
        # 32 is what every eval task asserts; the engine allowing 40 let a run bank eight rounds it
        # would then be graded down for spending.
        self.max_rounds = int(os.environ.get("AGENT_MAX_ROUNDS", "32"))
        self.max_seconds = int(os.environ.get("AGENT_MAX_SECONDS", "600"))
        self.no_progress_limit = int(os.environ.get("AGENT_NO_PROGRESS_ROUNDS", "5"))
        self.started = time.monotonic()
        self.rounds = 0
        self.idle_rounds = 0
        self.files_read: set[str] = set()
        self.seen_paths: set[str] = set()
        self.writes = 0
        self.written: set[str] = set()
        self.replans: dict[str, int] = {}
        self.writes_before_fix = 0
        self.last_failure = ""
        self.impact: list | None = None
        self.test_summaries: list[dict] = []
        self.rubocop_ok = False
        self.selfcheck_ok = False
        self.tsc_ok = False
        self.eslint_ok = False
        self.status_seen = False
        self.status_paths: set[str] = set()
        self.diffed: set[str] = set()
        self.commits = 0
        self.review: list[dict] | None = None
        self.review_at = -1  # the writes count the last review read; -1 means none yet
        self._evidence = False
        self.calls_seen: set[tuple[str, str]] = set()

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

    def note_write(self, path: str):
        self.seen_paths.add(path)
        self.written.add(path)
        self.writes += 1
        # A write invalidates every earlier green signal: they described other code.
        self.rubocop_ok = False
        self.selfcheck_ok = False
        self.tsc_ok = False
        self.eslint_ok = False
        self._evidence = True

    def note_tests(self, summary: dict):
        summary["writes_at"] = self.writes
        if not self.test_summaries or summary != self.test_summaries[-1]:
            self._evidence = True
        self.test_summaries.append(summary)

    def note_step_done(self):
        self._evidence = True

    def end_round(self):
        self.idle_rounds = 0 if self._evidence else self.idle_rounds + 1

    def exhausted(self) -> str | None:
        if self.rounds >= self.max_rounds:
            return f"round budget spent ({self.max_rounds})"
        if time.monotonic() - self.started > self.max_seconds:
            return f"wall-clock budget spent ({self.max_seconds}s)"
        if self.idle_rounds >= self.no_progress_limit:
            return f"no new evidence in {self.no_progress_limit} rounds"
        return None
