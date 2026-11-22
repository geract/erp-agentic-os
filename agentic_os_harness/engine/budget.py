import json
import os
import time

from agentic_os_harness import layout
from agentic_os_harness.engine.baseline import Baselines

# The build's budget follows the approved plan, not the eval tasks' 32: fix of trace 3d14e304 spent 32 rounds on
# about nine of fourteen items (3.6 rounds each) and stopped, with 479 s over 45 rounds (10.6 s a round). A round
# that writes a whole test file and runs it took 20 s (run 20261107-123610: 618 s over 31 rounds), and that run
# stopped on a 540 s clock with every item written and the suite one replan from green.
BASE_ROUNDS = 12  # a fix after the gates' findings, and slack
ROUNDS_PER_ITEM = 4
SECONDS_PER_ROUND = 30


class BudgetTracker:
    def __init__(self):
        # 32 is what every eval task asserts; the engine allowing 40 let a run bank eight rounds it
        # would then be graded down for spending. A plan with items resizes it (size_for).
        self.max_rounds = int(os.environ.get("AGENT_MAX_ROUNDS", "32"))
        self.max_seconds = int(os.environ.get("AGENT_MAX_SECONDS", "600"))
        self.item_started_at = 0  # the round the current plan item started: the plan state says when one drags
        self.items_nudged: set[str] = set()  # steps already refused once for plan items left pending
        self.scope_nudged: set[str] = set()  # steps already refused once for a scope area the plan never names
        self.no_progress_limit = int(os.environ.get("AGENT_NO_PROGRESS_ROUNDS", "5"))
        self.started = time.monotonic()
        self.rounds = 0
        self.idle_rounds = 0
        self.files_read: set[str] = set()
        self.ranges_read: set[str] = set()  # files read by range only: they settle coverage and cites, never an edit
        self.seen_paths: set[str] = set()
        self.surfaced: set[str] = set()  # code files search_repo listed; locate/diagnose must read or dismiss them
        self.surfaced_ranges: dict[str, tuple[int, int]] = {}  # the method's lines the graph showed for a surfaced file
        self.instruction = ""  # the run's words: tracking owes the dependents of a node they name when they say all
        self.coverage_nudged: set[str] = set()  # steps already refused once for surfaced files left unread
        self.shape_nudged: set[str] = set()  # steps already refused once for a plan / report out of shape
        self.dismissed: set[str] = set()  # surfaced files a finish already named with why they do not matter
        self.kept_evidence: dict[str, str] = {}  # by step: the evidence of a finish refused for unread files
        self.writes = 0
        # Per code base: a Ruby edit must not send vitest, tsc and eslint again (run b7162acf: 73 s, $0.15 for one
        # rubocop fix), nor a TypeScript edit the Rails suite. The suites compare against their own counter.
        self.writes_by: dict[str, int] = {"api": 0, "frontend": 0}
        self.written: set[str] = set()
        self.written_before: set[str] = set()  # by the episode this run resumes: they complete plan items, not gates
        self.created: set[str] = set()
        self.replans: dict[str, int] = {}
        self.writes_before_fix = 0
        self.last_failure = ""
        self.failing_tests: list[str] = []  # the test files run_tests/run_vitest reported red, in order: seeded before diagnose
        self.carry_nudged: set[str] = set()  # steps refused once for a file dismissed unread that carries the question's term
        self.edit_nudged: set[str] = set()  # plan steps refused once for a file the plan edits without having read it
        self.impact: list | None = None
        self.impacts: dict[str, list] = {}  # graph_impact per node asked; `impact` is the last one
        self.graph_calls = 0  # graph_query/impact/schema/hubs that answered: the episode says whether the graph was used
        self.test_summaries: list[dict] = []
        self.runner_errors: dict[str, str] = {}  # run_tests/run_vitest that printed no summary: why each never started
        self.rubocop_ok = False
        self.selfcheck_ok = False
        self.tsc_ok = False
        self.eslint_ok = False
        # What each gate last said after the last write, for the report's Verify line: cleared by a write.
        self.gates: dict[str, str] = {}
        # The project's own red, measured before the run wrote (engine/baseline.py): the bar is no new offence in a
        # written file, not zero. Trace 0d3684f7 spent rounds 19-28 fixing three type errors of jsonApi.ts that
        # predated it; run dcc41ecc deleted a line for an eslint offence that predated it.
        self.baselines = Baselines()
        self.pre_write: dict[str, str | None] = {}  # each file as it was before this run's first write to it
        self.baselines.old = self.pre_write
        self.rejections: list[str] = []  # every finish_step refusal, in order: the postmortem reads them off the episode
        self.status_seen = False
        self.status_paths: set[str] = set()
        self.diffed: set[str] = set()
        self.commits = 0
        self.commit_shas: list[str] = []  # in order: the report's Rollback line reverts them, newest first
        self.owed_reads: list[dict] = []  # read_file args a coverage refusal named: the loop reads them before the next round
        self.render_nudged = False  # verify refused once for a written view with no test that renders it
        self.render_tested: bool | None = None  # None: no view written; else whether every written view has such a test
        # The commit family's scope: the files a build wrote when it follows one (pr/commits on --resume), else
        # what git_status listed; the paths git_commit took; the branch (base, name) per repository and its PR URL.
        self.commit_scope: set[str] = set()
        self.committed: set[str] = set()
        self.branches: dict[str, tuple[str, str]] = {}
        self.prs: dict[str, str] = {}
        self.review: list[dict] | None = None
        self.review_at = -1  # the writes count the last review read; -1 means none yet
        # The files written since the last review: a second review reads their diffs and the earlier findings, not the
        # whole bundle again (run 80f36044: the same 60k characters twice, $0.12 each). review_sent: the blocking
        # findings that sent the run back to fix, for the report. gates_outcome: what the gates still found when the
        # replans ran out, for the report's last line.
        self.changed_since_review: set[str] = set()
        self.review_sent: list[dict] = []
        self.review_error = ""  # why the last review answered nothing (review.findings): the gates and the report say it
        self.gates_outcome = ""
        self.blocked = ""  # why the plan was not built: frontend tooling missing (Engine._tooling_missing)
        # Files the plan run read (resume): the review's neighbours come from them too, never an edit's guard.
        self.read_before: set[str] = set()
        self.commit_diffs: dict[str, str] = {}  # the commit family's review step: each scope file's diff
        self.reproducing: list = []  # (suite, future) of a reproduce running behind the plan
        # bug and add: an unscoped search is a map, not a debt. Run e6ff15da's plan was refused for five files such a search
        # listed, and the five read whole (38,222 tokens) were re-sent on all its seven later rounds.
        self.owes_listings = True
        self.plan_trace: list[dict] = []  # the plan's transcript, once the build goes on in a session of its own
        self.outlined: set[str] = set()  # files that already answered with their outline: asked again, they come whole
        self.proof_at = -1  # the writes count the last proof read
        self.proof_nudged = False  # fix was sent back once for a file no test needs
        self.proof_survivors: list[str] = []  # files whose revert left every test green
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
        # A write invalidates the earlier green signals of its code base: they described other code.
        side = self.side_of(path)
        for name in ("api", "frontend"):
            if side in (name, None):
                self.writes_by[name] += 1
        if side in ("api", None):
            self.rubocop_ok = False
            self.selfcheck_ok = False
            for gate in ("run_tests", "run_rubocop", "self_check"):
                self.gates.pop(gate, None)
        if side in ("frontend", None):
            self.tsc_ok = False
            self.eslint_ok = False
            for gate in ("run_vitest", "run_tsc", "run_eslint"):
                self.gates.pop(gate, None)
        self._evidence = True

    @staticmethod
    def side_of(path: str) -> str | None:
        """Which code base a path belongs to: api, frontend, or None for a file of neither (it counts for both)."""
        return "api" if layout.in_api(path) else "frontend" if layout.in_frontend(path) else None

    def writes_for(self, suite: str) -> int:
        """The write counter a suite's run is dated with: rails against api/, vitest against frontend/."""
        return self.writes_by["api" if suite == "rails" else "frontend"]

    def note_tests(self, summary: dict):
        summary["writes_at"] = self.writes_for(summary.get("suite", "rails"))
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
