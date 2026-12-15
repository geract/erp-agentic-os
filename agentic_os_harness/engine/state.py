"""What a run knows of itself, in the parts that change for different reasons. BudgetTracker (engine/budget.py) is all
of them in one object, under the names they always had: the gates, the tracking and the tests read them flat."""
import os
import time

from agentic_os_harness import layout
from agentic_os_harness.engine.baseline import Baselines


class Progress:
    """How far the run got and how far it may go: rounds, the clock, replans."""

    def __init__(self):
        # 32 is what every eval task asserts; the engine allowing 40 let a run bank eight rounds it
        # would then be graded down for spending. A plan with items resizes it (size_for).
        self.max_rounds = int(os.environ.get("AGENT_MAX_ROUNDS", "32"))
        self.max_seconds = int(os.environ.get("AGENT_MAX_SECONDS", "600"))
        self.item_started_at = 0  # the round the current plan item started: the plan state says when one drags
        self.no_progress_limit = int(os.environ.get("AGENT_NO_PROGRESS_ROUNDS", "5"))
        self.started = time.monotonic()
        self.rounds = 0
        self.idle_rounds = 0
        self.replans: dict[str, int] = {}
        self.blocked = ""  # why the plan was not built: frontend tooling missing (Engine._tooling_missing)
        self.plan_trace: list[dict] = []  # the plan's transcript, once the build goes on in a session of its own
        self._evidence = False
        self.calls_seen: set[tuple[str, str]] = set()


class Reading:
    """What the run read, what the tools showed it, and what it still owes a read or a dismissal."""

    def __init__(self):
        self.files_read: set[str] = set()
        self.ranges_read: set[str] = set()  # files read by range only: they settle coverage and cites, never an edit
        self.seen_paths: set[str] = set()
        self.surfaced: set[str] = set()  # code files search_repo listed; locate/diagnose must read or dismiss them
        self.surfaced_ranges: dict[str, tuple[int, int]] = {}  # the method's lines the graph showed for a surfaced file
        self.instruction = ""  # the run's words: tracking owes the dependents of a node they name when they say all
        self.dismissed: set[str] = set()  # surfaced files a finish already named with why they do not matter
        self.impact: list | None = None
        self.impacts: dict[str, list] = {}  # graph_impact per node asked; `impact` is the last one
        self.graph_calls = 0  # graph_query/impact/schema/hubs that answered: the episode says whether the graph was used
        self.owed_reads: list[dict] = []  # read_file args a coverage refusal named: the loop reads them before the next round
        # Files the plan run read (resume): the review's neighbours come from them too, never an edit's guard.
        self.read_before: set[str] = set()
        # bug and add: an unscoped search is a map, not a debt. Run e6ff15da's plan was refused for five files such a search
        # listed, and the five read whole (38,222 tokens) were re-sent on all its seven later rounds.
        self.owes_listings = True
        self.outlined: set[str] = set()  # files that already answered with their outline: asked again, they come whole
        # Files this session was shown whole, by the round: read again unchanged they answer with a note (Rounds._already_whole).
        self.shown_whole: dict[str, int] = {}


class Refusals:
    """What finish_step was refused for, and the once-per-step debts already asked: a second finish goes through."""

    def __init__(self):
        self.items_nudged: set[str] = set()  # steps already refused once for plan items left pending
        self.scope_nudged: set[str] = set()  # steps already refused once for a scope area the plan never names
        self.coverage_nudged: set[str] = set()  # steps already refused once for surfaced files left unread
        self.shape_nudged: set[str] = set()  # steps already refused once for a plan / report out of shape
        self.kept_evidence: dict[str, str] = {}  # by step: the evidence of a finish refused for unread files
        self.carry_nudged: set[str] = set()  # steps refused once for a file dismissed unread that carries the question's term
        self.edit_nudged: set[str] = set()  # plan steps refused once for a file the plan edits without having read it
        self.rejections: list[str] = []  # every finish_step refusal, in order: the postmortem reads them off the episode
        self.render_nudged = False  # verify refused once for a written view with no test that renders it
        self.proof_nudged = False  # fix was sent back once for a file no test needs


class Writes:
    """What the run wrote, per component, and what each file held before it."""

    def __init__(self):
        self.writes = 0
        # Per component: a Ruby edit must not send vitest, tsc and eslint again (run b7162acf: 73 s, $0.15 for one
        # rubocop fix), nor a TypeScript edit the Rails suite. The suites compare against their own counter.
        self.writes_by: dict[str, int] = {component.name: 0 for component in layout.components()}
        self.written: set[str] = set()
        self.written_before: set[str] = set()  # by the episode this run resumes: they complete plan items, not gates
        self.created: set[str] = set()
        self.writes_before_fix = 0
        self.pre_write: dict[str, str | None] = {}  # each file as it was before this run's first write to it

    @staticmethod
    def side_of(path: str) -> str | None:
        """The component a path belongs to, by name (the ERP's api or frontend), or None for a file of none."""
        found = layout.component_of(path)
        return found.name if found else None

    def writes_for(self, suite: str) -> int:
        """The write counter a suite's run is dated with: its component's (rails against api/, vitest against frontend/)."""
        return self.writes_by[layout.suite(suite).component]


class Checks:
    """What the suites, the linters, the review and the proof last said of the tree."""

    def __init__(self):
        self.last_failure = ""
        self.failing_tests: list[str] = []  # the test files run_tests/run_vitest reported red, in order: seeded before diagnose
        self.test_summaries: list[dict] = []
        self.runner_errors: dict[str, str] = {}  # run_tests/run_vitest that printed no summary: why each never started
        # Whether each lint, typecheck and rules check accepts the tree as the last write left it.
        self.ok: dict[str, bool] = {check.name: False for check in layout.checks() if check.role != "test"}
        # What each gate last said after the last write, for the report's Verify line: cleared by a write.
        self.gates: dict[str, str] = {}
        # The project's own red, measured before the run wrote (engine/baseline.py): the bar is no new offence in a
        # written file, not zero. Trace 0d3684f7 spent rounds 19-28 fixing three type errors of jsonApi.ts that
        # predated it; run dcc41ecc deleted a line for an eslint offence that predated it.
        self.baselines = Baselines()
        self.render_tested: bool | None = None  # None: no view written; else whether every written view has such a test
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
        self.reproducing: list = []  # (suite, future) of a reproduce running behind the plan
        self.proof_at = -1  # the writes count the last proof read
        self.proof_survivors: list[str] = []  # files whose revert left every test green


class Commits:
    """The commit family's state: what git showed, what was committed, the branches and their pull requests."""

    def __init__(self):
        self.status_seen = False
        self.status_paths: set[str] = set()
        self.diffed: set[str] = set()
        self.commits = 0
        self.commit_shas: list[str] = []  # in order: the report's Rollback line reverts them, newest first
        # The commit family's scope: the files a build wrote when it follows one (pr/commits on --resume), else
        # what git_status listed; the paths git_commit took; the branch (base, name) per repository and its PR URL.
        self.commit_scope: set[str] = set()
        self.committed: set[str] = set()
        self.branches: dict[str, tuple[str, str]] = {}
        self.prs: dict[str, str] = {}
        self.commit_diffs: dict[str, str] = {}  # the commit family's review step: each scope file's diff
