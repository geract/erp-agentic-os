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
        self.surfaced: set[str] = set()  # code files search_repo listed; locate/diagnose must read or dismiss them
        self.coverage_nudged: set[str] = set()  # steps already refused once for surfaced files left unread
        self.shape_nudged: set[str] = set()  # steps already refused once for a plan / report out of shape
        self.dismissed: set[str] = set()  # surfaced files a finish already named with why they do not matter
        self.kept_evidence: dict[str, str] = {}  # by step: the evidence of a finish refused for unread files
        self.writes = 0
        self.written: set[str] = set()
        self.created: set[str] = set()
        self.replans: dict[str, int] = {}
        self.writes_before_fix = 0
        self.last_failure = ""
        self.impact: list | None = None
        self.graph_calls = 0  # graph_query/impact/schema/hubs that answered: the episode says whether the graph was used
        self.test_summaries: list[dict] = []
        self.runner_errors: dict[str, str] = {}  # run_tests/run_vitest that printed no summary: why each never started
        self.rubocop_ok = False
        self.selfcheck_ok = False
        self.tsc_ok = False
        self.eslint_ok = False
        # What each gate last said after the last write, for the report's Verify line: cleared by a write.
        self.gates: dict[str, str] = {}
        # The project's own red, measured before the run wrote: tsc errors as (path, message), rubocop offences per
        # file as (cop, message). The bar is no new one in a written file, not zero: trace 0d3684f7 spent rounds
        # 19-28 fixing three type errors of jsonApi.ts that predated it, and api/app/models/product.rb carries two
        # Style/StringLiterals offences today.
        self.tsc_baseline: set[tuple[str, str]] | None = None
        self.tsc_baseline_thread = None
        self.rubocop_baseline: dict[str, set[tuple[str, str]]] = {}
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

    def note_write(self, path: str, created: bool = False):
        self.seen_paths.add(path)
        self.written.add(path)
        if created:
            self.created.add(path)  # the report's Rollback line deletes these and checks out the rest
        self.writes += 1
        # A write invalidates every earlier green signal: they described other code.
        self.rubocop_ok = False
        self.selfcheck_ok = False
        self.tsc_ok = False
        self.eslint_ok = False
        self.gates.clear()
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

    def baseline_tsc(self) -> set[tuple[str, str]]:
        """The pre-run tsc errors, waiting for the thread that measures them when it is still running."""
        if self.tsc_baseline_thread is not None:
            self.tsc_baseline_thread.join(timeout=300)
            self.tsc_baseline_thread = None
        return self.tsc_baseline or set()

    def exhausted(self) -> str | None:
        if self.rounds >= self.max_rounds:
            return f"round budget spent ({self.max_rounds})"
        if time.monotonic() - self.started > self.max_seconds:
            return f"wall-clock budget spent ({self.max_seconds}s)"
        if self.idle_rounds >= self.no_progress_limit:
            return f"no new evidence in {self.no_progress_limit} rounds"
        return None
