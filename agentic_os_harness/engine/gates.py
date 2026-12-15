import contextvars
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.tracking import PATH_LINE, TEST_SUMMARY, WRITING_FAMILIES
from agentic_os_harness.memory.working import PATHS
from agentic_os_harness.reflect import review
from agentic_os_harness.tools import files

NUMBERED = re.compile(r"^\s*\d+\.")
GATES_NOTE = re.compile(r"^\s*gates:\s*(.+)$", re.M)  # a replanned fix's notes: why nothing is written for the finding
OWED_READS = 6  # files a coverage refusal reads for the model; more is a map the notes should settle
CAUSE_READS = 3  # files an unproven plan names and gets read for it (FinishGates._cause_confirmed)
# snake_case and camelCase identifiers the instruction names: what a file dismissed unread may carry.
IDENTIFIER = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b|\b[a-z]+(?:[A-Z][a-z0-9]+)+\b")
DEFAULT_EXPORT = re.compile(r"^export default (\w+)\s*;?\s*$", re.M)
NAMED_EXPORT = re.compile(r"^export (?:async )?(?:function|const|let|class|enum) (\w+)", re.M)


def carries(path: str, instruction: str) -> str:
    """The first identifier the instruction names that the file's text holds (price_cents in unit_price_cents), or ""."""
    target = files.resolve(path)
    if target is None or not target.is_file():
        return ""
    text = target.read_text(errors="replace")
    return next((term for term in dict.fromkeys(IDENTIFIER.findall(instruction)) if term in text), "")


def edited(evidence: str) -> list[str]:
    """The existing files a plan's numbered steps name before their dash: what each step changes. A file marked new
    is created, not read first."""
    found = []
    for line in evidence.splitlines():
        if not planner.NUMBERED.match(line):
            continue
        head = planner.HEAD.split(line, 1)[0]
        for hit in PATHS.finditer(head):
            path = re.sub(r":\d+(?:-\d+)?$", "", hit.group(0)).rstrip(".,;")
            target = files.resolve(path)
            if (path not in found and not planner.NEW_MARK.match(head, hit.end())
                    and target is not None and target.is_file()):
                found.append(path)
    return found


UNAVAILABLE = re.compile(r"could not run|not installed|No such file|command not found|exited 12[67]|env exited \d")
# A runner that exits with no summary on a component where the run created a file: the file made it exit (case 5 of the
# 2026-12-02 bench, a new vitest test), and fix can mend it; the run paused as if vitest were missing.
ENV_EXIT = re.compile(r"env exited \d")


def suite_of(summary: dict) -> str:
    """The suite a summary is of: its label (the ERP's rails, vitest); one recorded before they said is the first's."""
    return summary.get("suite") or layout.suite().label


def unavailable_gates(tracker, owed: dict[str, list[str]]) -> list[str]:
    """The gates of the components the run owes that never ran: a runner that did not start (tracker.runner_errors),
    a tool that could not run (its gate line), or a suite absent while the run wrote a test of its component."""
    # A runner error already opens with the tool's name (tracking._track); a gate line does not.
    said = {**{name: f"{name}: {line}" for name, line in tracker.gates.items()}, **tracker.runner_errors}
    checks = [check for name in owed for check in layout.checks(name)]
    down = [said[check.name] for check in checks if check.name in said and UNAVAILABLE.search(said[check.name])
            and not (UNAVAILABLE.search(ENV_EXIT.sub("", said[check.name])) is None
                     and set(owed.get(check.component, ())) & tracker.created)]
    for check in checks:
        if (check.role == "test" and check.installed is not None and not check.installed() and check.name not in said
                and any(layout.is_test(p) for p in owed[check.component])):
            down.append(f"{check.name}: {check.says.get('absent') or f'{check.label} is not installed'}")
    return down


def is_red(summary: dict) -> bool:
    """Failures or errors that are the run's: a red measured as already there before the run wrote (FinishGates._judge_red)
    is the project's, as an offence a file already carried is."""
    return bool(summary["failures"] or summary["errors"]) and not summary.get("predates")


def red_suites(tracker) -> set[str]:
    """The suites whose last run is red, by label: for the ERP rails, vitest, both or neither."""
    last: dict[str, dict] = {}
    for summary in tracker.test_summaries:
        last[suite_of(summary)] = summary
    return {suite for suite, summary in last.items() if is_red(summary)}


def refused(family: str, name: str, args: dict, forbidden=(), red=(), created=()) -> str:
    """created: the files this run wrote new. Its own test is not an existing one: run a10 could not fix a rubocop offence
    in the test it had just written, and the gates reported it unresolved after two replans."""
    path = args.get("path", "")
    if name in ("edit_file", "write_file") and path in forbidden:
        # The instruction's negation is a hard constraint, in every family and whatever a lesson or a plan says.
        return f"the instruction forbids writing {path}; the plan must not touch it"
    if family == "bug" and name in ("edit_file", "write_file") and len(red) == 1:
        # Experiment 45: a recalled lesson sent three bug fixes into frontend/src/locales/lang/en.json while the
        # rails suite was the red one. The red suite says which component holds the bug; another with a suite of its
        # own is not its fix.
        side, other = layout.component(layout.suite(next(iter(red))).component), layout.component_of(path)
        if other is not None and other is not side and layout.checks(other.name, "test"):
            return f"the red suite is {side.path or side.name}/: a write to {other.path or other.name}/ is not its fix"
    if name == "write_file" and path.endswith((".ts", ".tsx")) and not layout.is_test(path):
        # Experiment 49 graded add_frontend_util 4.55 twice for "the extra default export and its identity test":
        # the named export the task asked for, exported again as default, and a test that the two are the same object.
        content = args.get("content") or ""
        default = DEFAULT_EXPORT.search(content)
        if default and default.group(1) in NAMED_EXPORT.findall(content):
            return f"{default.group(1)} is exported twice (named and default): export it once, as the instruction names it"
    # A bug may create files and edit existing tests: the 2026-12-02 bench had fixes that needed a migration (case 2) and
    # a fixed route taken out of api_routes_sweep_test.rb's KNOWN_BROKEN (cases 8, 26, 27), and the runs paused red. A
    # weakened assertion is the review's to block: it reads the diff of every file the run wrote.
    # The runs >= baseline floor in verify catches deleted tests, not weakened assertions.
    if family == "refactor" and name == "edit_file" and layout.is_test(path) and path not in created:
        return "a refactor preserves behaviour; the existing tests are read-only for this task"
    return ""


def unchecked_writes(tracker) -> list[str]:
    """Files this run wrote that none of its gates can read: for the ERP anything but Ruby and TypeScript."""
    return sorted(path for path in tracker.written if not path.endswith(layout.suffixes()))


# The steps that read before they answer: what a search or the graph listed is theirs to read or dismiss.
READING_STEPS = ("locate", "diagnose")
# What finish_step must pass, in this order: the first refusal is the one the model hears, so the order is behaviour.
# A new gate is a method of FinishGates that takes the Finish and answers True or why not, and its name here.
FINISH_GATES = ("_cause_confirmed", "_no_change_stands", "_review_read", "_commit_made", "_published", "_build_wrote",
                "_items_closed", "_delete_clear", "_dismissals_hold", "_listed_read", "_edits_read", "_cites_code",
                "_cites_shown", "_shaped", "_plan_covers")


@dataclass
class Finish:
    """One finish_step as the gates read it: the step it would close, the evidence that stands for it (the kept one when
    the new is a stub of it) and the no_change it claims, or the gate wrote for it."""
    step: object
    args: dict
    evidence: str
    no_change: str
    tracker: object
    family: str
    plan: object


class FinishGates:
    # What finish_step must show before a step closes. Mixed into Engine: the gates read self.llm and self.on_event.
    @staticmethod
    def _owes(tracker) -> dict[str, list[str]]:
        """Whose gates a run owes: per component, the files it wrote there. A file of none counts for the first, and so
        does a run that wrote nothing (the ERP: the Ruby gates unless it wrote only frontend files)."""
        first = layout.components()[0]
        by = {component.name: [] for component in layout.components()}
        for path in sorted(tracker.written):
            by[(layout.component_of(path) or first).name].append(path)
        return {name: paths for name, paths in by.items() if paths} or {first.name: []}

    @staticmethod
    def _final_evidence(step, args, tracker) -> str:
        # A finish refused for the files it left unread keeps its evidence, so the next one may bring notes
        # alone: trace fcbf202c wrote 4,530 characters, was refused, and wrote 8,153 more. A resubmission that
        # is a stub of the kept one ("Unchanged from my previous finish_step: …", trace 361d0044, which became
        # the answer) keeps it too: evidence replaces evidence only when it is at least half as long.
        new = (args.get("evidence") or "").strip()
        kept = tracker.kept_evidence.get(step.name, "")
        return kept if kept and len(new) < len(kept) // 2 else (new or kept)

    @staticmethod
    def target_impact(tracker, plan=None) -> list | None:
        # The dependents that stop a delete are the target's: when the instruction's reading (understood) names a
        # node graph_impact was asked about, that result counts; otherwise the last one asked, as before (a run that
        # corrects its name). Trace ac2a69b8 asked a neighbour with callers after the 0-dependent target and confirm
        # refused "found dependents" on the wrong method.
        # The instruction's own words come first: they name the target without an LLM (trace ac2a69b8 again in
        # experiment 47, where understand() had not named it).
        text = f"{plan.instruction} {planner.understood_line(plan.understood)}" if plan is not None else ""
        named = [impact for node, impact in tracker.impacts.items() if node and node in text]
        return named[0] if named else tracker.impact

    def _accept_finish(self, step, args, tracker, family="bug", plan=None):
        """True, or why finish_step does not close the step yet: the first of FINISH_GATES that refuses."""
        evidence = self._final_evidence(step, args, tracker)
        if not evidence:
            return "evidence must not be empty"
        finish = Finish(step, args, evidence, self._no_change(step, args, evidence, tracker, family, plan), tracker,
                        family, plan)
        for gate in FINISH_GATES:
            verdict = getattr(self, gate)(finish)
            if verdict is not True:
                return verdict
        return True

    @staticmethod
    def _no_change(step, args, evidence, tracker, family, plan) -> str:
        """The no_change the finish claims, or the one the gate writes for a plan that can never be built."""
        no_change = (args.get("no_change") or "").strip()
        if plan is not None and step.name == planner.PLAN_STEP.get(family) and not no_change and plan.forbidden:
            # A plan whose every item writes a file the instruction forbids can never be built: trace 3a54c670
            # (experiment 47, negation_fix_forbidden_file) closed diagnose with such a plan in prose, then fix was
            # refused three times for writing nothing. Asking the model to resend with no_change held one run in
            # three; the gate writes the no_change itself (into args: the loop reads it from there) and the plan is
            # the report. The cause's line is the item's cite when it has one.
            targets = [t for item in planner.items(evidence, family) for t in item.targets]
            if targets and all(t in plan.forbidden for t in targets):
                cite = next((c for c in PATH_LINE.findall(evidence) if c.rsplit(":", 1)[0] == targets[0]), targets[0])
                no_change = args["no_change"] = (f"{cite} holds the cause and the instruction forbids writing "
                                                 f"{targets[0]}: nothing is written; lift the restriction to build this plan")
                tracker.seen_paths.add(targets[0])
        return no_change

    @staticmethod
    def _cause_confirmed(finish):
        """A bug's or an add's plan that writes nothing, or calls its cause unproven, while a file it rests on came only as
        an outline or was never read: refused once, and the harness reads those files whole for the model. Seven plans of
        the 2026-12-02 bench closed so (case 9 dismissed bin_stocks_controller.rb as "not read"; case 29 planned around
        ExchangeRateForm.tsx from its outline), and jerabot found the cause in exactly those files."""
        step, tracker, family = finish.step, finish.tracker, finish.family
        # The plan's own words only: a confident no_change (case 14 of iteration 2, "the source is already fixed") was right,
        # and the refusal seeded 39,156 characters it did not need.
        if (family not in ("bug", "add") or step.name != planner.PLAN_STEP.get(family)
                or not planner.UNCONFIRMED.search(finish.evidence + "\n" + finish.no_change)
                or "cause:" + step.name in tracker.coverage_nudged):
            return True
        # Only what the plan itself names (its evidence, notes or no_change, by path or file name): in the pilot, case 14's
        # right answer was "nothing to change" and a refusal over every surfaced file cost a 69,000-character round.
        said = "\n".join((finish.evidence, finish.args.get("notes") or "", finish.no_change))
        unread = sorted(path for path in (tracker.outlined | tracker.surfaced) - tracker.files_read
                        if (path in tracker.outlined or path not in tracker.ranges_read) and files.resolve(path) is not None
                        and (path in said or path.rsplit("/", 1)[-1] in said))
        if not unread:
            return True
        tracker.coverage_nudged.add("cause:" + step.name)
        # The whole file, as one range from line 1 to its last: an owed read of a long file comes as its outline otherwise.
        tracker.owed_reads = [{"path": p, "start_line": 1, "end_line": max(1, len(files.resolve(p).read_text(errors="replace")
                                                                                   .splitlines()))} for p in unread[:CAUSE_READS]]
        return ("the plan leaves its cause unproven while files it rests on came only as an outline or were never read: "
                + ", ".join(unread) + f"; the first {len(tracker.owed_reads)} are read for you below, whole. Confirm the cause "
                "in them (run_runner or a red test when it has to run) and write the whole plan again with finish_step")

    @staticmethod
    def _no_change_stands(finish):
        step, tracker, family, no_change = finish.step, finish.tracker, finish.family, finish.no_change
        if no_change:
            # Trace fcbf202c: the cause was a stale build, fix refused three finishes over 31.9 s and the run
            # ended as a failure. The three runs before it closed the same report by editing .env files.
            # delete/confirm too: the trap's caller (paginated_index.rb:13, through the include) is one the graph
            # cannot resolve, so impact was empty and the only way to stop was to never write (trace 70ceaba7).
            if (family, step.name) not in (("bug", "diagnose"), ("bug", "fix"), ("delete", "confirm")):
                return "no_change is only for a bug's diagnose or fix step, or a delete's confirm"
            if tracker.writes:
                return "no_change contradicts the files this run wrote: " + ", ".join(sorted(tracker.written))
            if not any(path in no_change for path in tracker.seen_paths):
                return "no_change must cite the file the tools showed that holds the cause, exactly as shown"
        return True

    @staticmethod
    def _review_read(finish):
        step, tracker = finish.step, finish.tracker
        if step.name == "review":
            if not tracker.status_seen:
                return "call git_status first"
            # git_status names the files; the step's goal is to have read each one's change. After a build, the
            # scope is what it wrote: the tree may hold the user's own changes, which are nobody's to commit here.
            missing = sorted((tracker.commit_scope or tracker.status_paths) - tracker.diffed - tracker.files_read)
            if missing:
                return "git_diff or read_file each changed file first: " + ", ".join(missing)
        return True

    @staticmethod
    def _commit_made(finish):
        step, args, tracker = finish.step, finish.args, finish.tracker
        if step.name == "commit":
            if not tracker.commits:
                return "no commit has been made yet"
            # One commit closed the step with the rest of the review uncommitted (fa81d57's history: three commits
            # for fifteen units). Every reviewed path is committed, or named in notes as left out with why.
            notes = args.get("notes") or ""
            left = sorted(path for path in (tracker.commit_scope or tracker.status_paths)
                          if path not in notes and not any(done == path or done.startswith(path) for done in tracker.committed))
            if left:
                return ("files reviewed but not committed: " + ", ".join(left)
                        + "; git_commit each in its unit, or name it in notes as `left out: <path> — why`")
        return True

    @staticmethod
    def _published(finish):
        step, tracker = finish.step, finish.tracker
        if step.name == "publish":
            waiting = [prefix or "the repository" for prefix in tracker.branches if prefix not in tracker.prs]
            if waiting:
                return "no pull request opened yet for " + ", ".join(waiting) + ": call gh_pr_create"
        return True

    @staticmethod
    def _build_wrote(finish):
        step, args, tracker, plan, no_change = finish.step, finish.args, finish.tracker, finish.plan, finish.no_change
        # Trace 839b72d9: the BUILD prompt defers an unfinishable item in notes, and fix deferred its only item twice;
        # refused for writing nothing both times, the run ended stopped and the report lost why. Every item deferred
        # with its reason is a finished build that wrote nothing, and the report lists the reasons.
        if step.name in ("fix", "delete") and plan is not None and plan.items:
            planner.defer_items(plan, args.get("notes") or "")
        all_deferred = (plan is not None and any(i.status == "deferred" for i in plan.items)
                        and not any(i.status in ("pending", "done") for i in plan.items))
        if (step.name in ("fix", "delete") and tracker.writes <= tracker.writes_before_fix and not no_change
                and not all_deferred):
            # After a replan the finding may be nothing to write (run dcc41ecc: a render test the model judged out of
            # the task): a notes line says why, the report carries it as unresolved, and the gates judge again.
            disputed = GATES_NOTE.search(args.get("notes") or "") if tracker.replans.get("gates") else None
            if disputed is None:
                return "no file has been written yet" + (
                    "; when nothing should be written, say why in a notes line `gates: <why>` and the report carries "
                    "it as unresolved" if tracker.replans.get("gates") else "")
            tracker.gates_outcome = disputed.group(1).strip()
        return True

    @staticmethod
    def _items_closed(finish):
        step, args, evidence, tracker, plan = finish.step, finish.args, finish.evidence, finish.tracker, finish.plan
        if step.name in ("fix", "delete") and plan is not None and plan.items:
            # Fix of trace 3d14e304 was accepted with nine of fourteen plan items written; the other five were
            # never returned to. Once per step, like the unread files: the second finish goes through and the
            # report lists what stayed pending, for --resume.
            planner.defer_items(plan, args.get("notes") or "")
            planner.close_open_items(plan, evidence, tracker.written | tracker.written_before)
            pending = planner.pending_items(plan)
            if pending and step.name not in tracker.items_nudged:
                tracker.items_nudged.add(step.name)
                tracker.kept_evidence[step.name] = evidence
                return ("plan items still pending: "
                        + "; ".join(f"{i.n} ({', '.join(i.targets) or 'no file named'})" for i in pending)
                        + ". Write each one, or defer it with a notes line `item N: why`. Your evidence is kept")
        return True

    def _delete_clear(self, finish):
        step, tracker = finish.step, finish.tracker
        if step.name == "confirm":
            if tracker.impact is None:
                return "run graph_impact on what you will delete first"
            if self.target_impact(tracker, finish.plan):
                return "graph_impact found dependents; the delete stops here"
        return True

    @staticmethod
    def _dismissals_hold(finish):
        step, args, evidence, tracker = finish.step, finish.args, finish.evidence, finish.tracker
        if step.name not in READING_STEPS:
            return True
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
        # A dismissal is a claim the harness can check: question_price_views (traces 27223ec6, 479251ae) named
        # pos_order_line.rb in notes as "not price data" without reading it, and the file carries unit_price_cents.
        # Dismissed unread and holding what the question names, the file stays owed; once per step, as below.
        carrying = {p: term for p in sorted(tracker.dismissed - tracker.files_read)
                    if (term := carries(p, tracker.instruction))}
        if carrying and step.name not in tracker.carry_nudged:
            tracker.carry_nudged.add(step.name)
            tracker.dismissed.difference_update(carrying)
            tracker.kept_evidence[step.name] = evidence
            # d12 of experiment 32: told to read them with research over, the model had only finish_step to answer.
            tracker.owed_reads = [{"path": p} for p in carrying][:OWED_READS]
            return ("named in notes without being read, and their text carries what the question names: "
                    + ", ".join(f"{p} ({term})" for p, term in carrying.items())
                    + "; they are read for you below. Your evidence is kept: the next finish_step needs only notes, "
                    "and evidence again only when what you read changes it")
        return True

    @staticmethod
    def _listed_read(finish):
        step, evidence, tracker = finish.step, finish.evidence, finish.tracker
        if step.name not in READING_STEPS:
            return True
        missing = sorted(tracker.surfaced - tracker.files_read - tracker.ranges_read - tracker.dismissed)
        if missing and step.name not in tracker.coverage_nudged:
            tracker.coverage_nudged.add(step.name)
            tracker.kept_evidence[step.name] = evidence
            # The harness reads the first few itself (the loop seeds them right after this refusal): run b7162acf
            # paid a round to read two files and then re-sent its whole plan (3,435 tokens, 20.6 s). A dependent
            # the graph showed with its lines is read as that range.
            tracker.owed_reads = [{"path": p, "start_line": r[0], "end_line": r[1]} if (r := tracker.surfaced_ranges.get(p))
                                  else {"path": p} for p in missing if files.resolve(p) is not None][:OWED_READS]
            read = (f"; the first {len(tracker.owed_reads)} are read for you below" if tracker.owed_reads else "")
            # The whole list: a cut at 20 hid the rest, and the next finish was refused for them.
            return ("search_repo or the graph listed files you neither read nor mention: " + ", ".join(missing)
                    + read + "; read the rest or name each in notes with why it does not matter (a notes line "
                    "that opens with a glob, as frontend/src/services/*Service.ts: why, names a group). Your "
                    "evidence is kept: reply with finish_step carrying notes only, and evidence again only when "
                    "what you read changes it")
        return True

    @staticmethod
    def _edits_read(finish):
        step, evidence, tracker = finish.step, finish.evidence, finish.tracker
        if step.name not in READING_STEPS:
            return True
        # d12 of experiment 32: the plan said "that destroy body I have not read" of the controller its step 2 edits,
        # and the line it skipped (`if @so.completed?`) made the fix unneeded. Once per step, read for the model.
        unread = [p for p in edited(evidence) if p not in tracker.files_read | tracker.ranges_read]
        if step.name == planner.PLAN_STEP.get(finish.family) and not finish.no_change and unread \
                and step.name not in tracker.edit_nudged:
            tracker.edit_nudged.add(step.name)
            tracker.kept_evidence[step.name] = evidence
            tracker.owed_reads = [{"path": p} for p in unread][:OWED_READS]
            return ("the plan edits files it has not read: " + ", ".join(unread) + "; they are read for you below. "
                    "If what they hold changes the plan, rewrite it; else reply with finish_step carrying notes only")
        return True

    @staticmethod
    def _cites_code(finish):
        step, evidence, tracker = finish.step, finish.evidence, finish.tracker
        if step.name in READING_STEPS and not any(
                path in evidence for path in tracker.files_read | tracker.ranges_read if not layout.is_test(path)):
            return "cite a file you read outside the tests: the code the failing test exercises"
        return True

    @staticmethod
    def _cites_shown(finish):
        if not any(path in finish.evidence for path in finish.tracker.seen_paths):
            return ("evidence must cite a file the tools showed, exactly as shown "
                    "(a path you read or wrote, or file:line from the test output)")
        return True

    def _shaped(self, finish):
        # The gates (suite, rubocop, self_check, vitest, tsc, eslint, the render test and the review) are judged by the
        # harness's own gates step (Engine._run_gates) once fix closes; verify as a model step no longer exists.
        return self._report_shape(finish.step, finish.evidence, finish.tracker, finish.family, bool(finish.no_change))

    def _plan_covers(self, finish):
        """What a plan owes the instruction: a file per step, a confirmed cause, every ask and every area. A finish that
        writes nothing (no_change) owes only the areas."""
        covered = () if finish.no_change else (self._steps_named, self._steps_confirmed, self._asks_covered)
        for gate in (*covered, self._scope_covered):
            verdict = gate(finish.step, finish.evidence, finish.tracker, finish.family, finish.plan)
            if verdict is not True:
                return verdict
        return True

    def _gate_verdict(self, tracker, family):
        """What the gates say of the tree after the last write: "gates red" for a red suite of a code base the run
        wrote, "gates failed: …" for a stale or failing gate (the verdicts the model's verify used to be refused
        with), True when every gate of every written code base is green."""
        owed = self._owes(tracker)
        down = unavailable_gates(tracker, owed)
        if down:
            # A runner that never started is not a verdict on the code: run b1a595b7 carried "tsc could not run",
            # "env exited 2" and "vitest is not installed" through two replans and into a "success".
            return "gates unavailable: " + "; ".join(down)
        if red_suites(tracker) & {check.label for name in owed for check in layout.checks(name, "test")}:
            return "gates red"
        verdicts = []
        for name, written in owed.items():
            verdict = self._verify(name, written, tracker, family)
            if verdict is not True:
                verdicts.append(verdict)
        return "gates failed: " + "; ".join(verdicts) if verdicts else True

    @staticmethod
    def _asked(tracker, plan) -> str:
        """What the change is for, as the reviewer reads it: the instruction, its numbered asks and what the approved plan
        discarded with why. Without it the reviewer judged a diff against nothing: run 4dd8ee02 was asked to show a price
        and no reader could say the diff still showed none at 0."""
        plan_step = next((s for s in plan.steps if s.name == planner.PLAN_STEP.get(plan.family)), None)
        lines = (plan_step.evidence if plan_step else "").splitlines()
        cut = next((k for k, line in enumerate(lines) if re.match(r"^\W*Discarded", line)), len(lines))
        asks = [f"({n}) {ask}" for n, ask in enumerate((plan.understood or {}).get("asks") or [], 1)]
        return "\n".join([getattr(tracker, "instruction", ""), *asks, *lines[cut:]]).strip()

    def _judge_red(self, tracker, plan):
        """A suite the gates found red, judged as rubocop's offences are (Baselines.judge): red only in test files the
        run did not write and its plan does not name outside Discarded, and as red with the run's files put back, is
        the project's. Run 4dd8ee02 met InvoiceSerializerTest, red on master since b945c2a: "gates red" sent a bug
        back to fix, where the existing tests are read-only, and no run that wrote under api/ could close. A red with
        no test file to name, or with more failures than the tree had, stays the run's."""
        plan_step = next((s for s in plan.steps if s.name == planner.PLAN_STEP.get(plan.family)), None)
        named = planner.without_discarded(plan_step.evidence if plan_step else "")
        written = tracker.written | tracker.written_before
        for check in layout.checks(role="test"):
            suite, name, failed = check.label, check.name, check.failed
            last = next((s for s in reversed(tracker.test_summaries)
                         if suite_of(s) == suite and not s.get("paths")), None)
            if last is None or not is_red(last) or last.get("judged") or last["writes_at"] != tracker.writes_for(suite):
                continue
            last["judged"] = True
            failing = last.get("failing") or []
            if failed is None or not failing or any(t in written or t in named or t.rsplit("/", 1)[-1] in named for t in failing):
                continue
            try:
                before = tracker.baselines.red_before(suite, failing, written)
            except Exception:  # no ruby, no api/: nothing measured, so the red stays the run's, as before
                continue
            counts = TEST_SUMMARY.search(before.content)
            red_before = {layout.component(check.component).under(path) for path in failed.findall(before.content)}
            if counts and set(failing) <= red_before \
                    and int(counts.group(2)) + int(counts.group(3)) >= last["failures"] + last["errors"]:
                last["predates"] = failing
                tracker.gates[name] = f"{tracker.gates.get(name, '')}; 0 new (already red before this run: {', '.join(failing)})"
                self.on_event("note", f"{name}: red before this run, not its gate: {', '.join(failing)}")

    def _review(self, tracker, family, beside=None, asked=""):
        """The independent read of the diff, once per state of the tree; the files the run read that the written
        ones lean on travel with it (run b7162acf's review never saw the sidebar the written page renders). A second
        review reads only the diffs of the files written since the first and that one's findings: run 80f36044 sent
        the same 60k-character bundle twice ($0.12 each) for three changed files. `beside` runs while the reviewer reads:
        the bundle is collected first, so what it does to the tree (proof reverts files) never reaches the review."""
        read = tracker.files_read | tracker.ranges_read | tracker.read_before
        earlier = tracker.review if tracker.review_at >= 0 and tracker.review is not None else None
        if earlier is not None:  # what was inherited never went back to fix: a delta review does not re-judge it
            earlier = [f for f in earlier if not f.get("inherited")]
        # A resumed build reviews what the run before it wrote too: with this run's writes alone, the resumed case 8 of
        # the 2026-12-02 bench sent a bundle with no diff, and "no code could be reviewed" paused it twice.
        written = sorted(tracker.written | tracker.written_before)
        changed = sorted(tracker.changed_since_review) if earlier is not None else written
        if not written:
            if beside is not None:
                beside()
            tracker.review, tracker.review_at, tracker.review_error = [], tracker.writes, ""
            self.on_event("note", "review: nothing written to review")
            return
        bundle = review.collect(changed, read, earlier=earlier, written=written)
        if asked and earlier is None:
            # First, so the BUNDLE_LIMIT cut never takes it. Not on a second pass, which holds only the files written
            # since the first: run 9efb9538's held one new test, and the asks read against it came back "not delivered".
            bundle = f"## instruction\n{asked}\n\n{bundle}"
        why: list[str] = []
        if beside is None:
            found = review.findings(self.llm, family, bundle, why)
        else:
            with ThreadPoolExecutor(1) as pool:
                reading = pool.submit(contextvars.copy_context().run, review.findings, self.llm, family, bundle, why)
                beside()
                found = reading.result()
        if found is None:
            found = review.findings(self.llm, family, bundle, why)  # once more: a rate limit or a garbled answer passes
        tracker.review, tracker.review_at = found, tracker.writes
        tracker.review_error = "" if found is not None else (why[-1] if why else "no answer")
        tracker.changed_since_review.clear()
        self.on_event("note", f"review unavailable: {tracker.review_error}" if found is None else f"review: {len(found)} findings"
                      + (" (delta)" if earlier is not None else ""))

    @staticmethod
    def _steps_named(step, evidence, tracker, family, plan):
        """Every step of the plan that is not a closing check names the file it changes. Run 4dd8ee02's step 4 said
        "al leer el controlador de stocks en fix, corregir el parámetro que no filtre": the diagnosis put off to the
        build, which never made it. Refused once, while the step can still read; after that the item stays open and the
        build closes or defers it (planner.close_open_items)."""
        key = f"{step.name}:open"  # beside fix's own key in items_nudged: the same debt, asked at the plan
        if family not in WRITING_FAMILIES or step.name != planner.PLAN_STEP.get(family) or key in tracker.items_nudged:
            return True
        unnamed = [str(i.n) for i in planner.items(planner.without_discarded(evidence), family)
                   if i.status == "pending" and not i.targets]
        if not unnamed:
            return True
        tracker.items_nudged.add(key)
        tracker.kept_evidence[step.name] = evidence
        return (f"step {', '.join(unnamed)} names no file it changes: read the file that holds what it changes and open the "
                "step with its file:line, or move it to a Discarded line with why nothing changes. Your evidence is kept")

    @staticmethod
    def _steps_confirmed(step, evidence, tracker, family, plan):
        """A step the plan calls unconfirmed is sent back once, while the step can still read and run: run ad907ae9 wrote
        "Causa sin confirmar (no se leyó ListFilterBar.tsx)" one read_file away from knowing. Left unconfirmed, the item
        is deferred with that reason and the build is told not to write it (planner.items, Engine._plan_status)."""
        key = f"{step.name}:unconfirmed"  # beside the other debts of the plan's items
        if family not in WRITING_FAMILIES or step.name != planner.PLAN_STEP.get(family) or key in tracker.items_nudged:
            return True
        guessed = [str(i.n) for i in planner.items(planner.without_discarded(evidence), family)
                   if i.reason == planner.UNCONFIRMED_REASON]
        if not guessed:
            return True
        tracker.items_nudged.add(key)
        tracker.kept_evidence[step.name] = evidence
        return (f"step {', '.join(guessed)} calls its cause unconfirmed: confirm it now (read_file what it left unread, "
                "run_runner what only running shows) and rewrite the step without the word, or move it to a Discarded line "
                "that says what would confirm it. A step left unconfirmed is not built. Your evidence is kept")

    @staticmethod
    def _asks_covered(step, evidence, tracker, family, plan):
        """Every ask understand() numbered is answered by a step or a Discarded line that ends with (ask N). Run 4dd8ee02
        was asked for working filters, a price in the cost column and a location field; its plan had no step that
        fixed the filters and a Risks line saying the cost still shows nothing at 0. Refused once. An instruction with
        one ask has nothing to map."""
        asks = (plan.understood or {}).get("asks") if plan is not None else None
        key = f"{step.name}:asks"  # beside the scope's key: the same kind of coverage
        if not asks or len(asks) < 2 or step.name != planner.PLAN_STEP.get(family) or key in tracker.scope_nudged:
            return True
        text = evidence.lower()
        missing = [f"{n} ({ask})" for n, ask in enumerate(asks, 1) if f"(ask {n})" not in text]
        if not missing:
            return True
        tracker.scope_nudged.add(key)
        tracker.kept_evidence[step.name] = evidence
        return ("the plan answers no ask " + ", ".join(missing) + ": end the step that answers each with (ask N), or a "
                "Discarded line that says why nothing changes for it. Your evidence is kept")

    @staticmethod
    def _scope_covered(step, evidence, tracker, family, plan):
        """Every area understand() read in the instruction is a numbered step or a Discarded line of the plan.
        Plan 49125e2c, for "todas las pruebas faltantes en toda la api", named neither channels, mailers, jobs,
        commands nor serializers; the user wrote the list himself two plans later. Refused once."""
        scope = (plan.understood or {}).get("scope") if plan is not None else None
        # Only an instruction that says all of it owes every area: run 9e6bcfde's one-feature instruction was refused for
        # "controllers" it never touched, a round and a re-sent plan.
        if not scope or not (plan.understood or {}).get("all") or step.name != planner.PLAN_STEP.get(family) \
                or step.name in tracker.scope_nudged:
            return True
        text = evidence.lower()
        missing = [area for area in scope if area.lower() not in text]
        if not missing:
            return True
        tracker.scope_nudged.add(step.name)
        tracker.kept_evidence[step.name] = evidence
        return ("the plan neither covers nor discards: " + ", ".join(missing)
                + "; add a numbered step for each, or a Discarded line naming it with why. Your evidence is kept")

    @staticmethod
    def _report_shape(step, evidence, tracker, family, no_change):
        """The plan step, and a step that ends the plan with no_change, print as the user's plan / report: jerabot's
        shape, checked last so a red gate never asks for the report to be rewritten. Refused once; the second comes
        through. The report of a build is composed by the harness (Engine._run_report) and is not checked here."""
        if family not in WRITING_FAMILIES or not (no_change or step.name == planner.PLAN_STEP.get(family)):
            return True
        if step.name in tracker.shape_nudged:
            return True
        steps = [line for line in evidence.splitlines() if NUMBERED.match(line)]
        if "**Goal:**" in evidence and (no_change or "**Risks:**" in evidence) \
                and any(any(path in line for path in tracker.seen_paths) for line in steps):
            return True
        tracker.shape_nudged.add(step.name)
        return ("this step's evidence is what the user reads: write it again, whole, in the language of the instruction, "
                "as **Goal:** one line, **Prior art:** one line, numbered steps each citing a path the tools showed "
                "with the change" + ("" if no_change else " and the gate that will prove it, **Risks:** one line: what it "
                                     "does when a value it reads is 0, nil or absent, responses cached before it included")
                + ", then Discarded: one bullet per thing left untouched, with why")

    def _verify(self, name: str, written: list[str], tracker, family):
        """One component's gates over what the run wrote there: its suite green after the last write, then every check
        that reads those files (the bar is nothing new in them), then what its toolchain alone asks (a screen's render
        test). A check with nothing of its own written is not asked: a .env or a .json is one of unchecked_writes,
        named in the evidence instead."""
        component = layout.component(name)
        code = [p for p in written if p.endswith(component.suffixes)]
        for check in layout.checks(name):
            if check.role == "test":
                verdict = self._verify_suite(check, tracker, family) if check.always or code else True
                if verdict is not True:
                    return verdict
            elif (check.role == "rules" or any(p.endswith(check.suffixes) for p in written)) and not tracker.ok.get(check.name):
                # The verdicts name the finding: the model reads them in fix, where no verify step runs the gate again.
                return self._new(check, tracker)
        extra = getattr(layout.adapter(component), "verify", None)
        return extra(component, written, tracker) if extra else True

    def _verify_suite(self, check, tracker, family):
        """The whole suite green after the last write is the verdict, with at least the baseline's runs (one more for
        an add); a green named-file run after it only adds a check. Episode 957f8d7a ran three files after its green
        suite, was refused for "8 runs", and spent its budget on a re-run that hung."""
        if check.installed is not None and not check.installed():
            # A project whose toolchain holds no such suite: a summary could never arrive and no run that wrote there
            # could finish. Once it is installed (the frontend's package.json declares vitest; npm ci) it gates again.
            self.on_event("note", check.says.get("skipped") or f"{check.label} is not installed: the other checks run alone")
            return True
        baseline = int(os.environ.get(*check.baseline)) + (1 if family == "add" else 0)
        summaries = [s for s in tracker.test_summaries if suite_of(s) == check.label]
        last = summaries[-1] if summaries else None
        green = last is not None and not is_red(last)
        writes = tracker.writes_by[check.component]
        for i in range(len(summaries) - 1, -1, -1):
            if summaries[i]["runs"] >= baseline:
                if summaries[i]["writes_at"] == writes and \
                        not any(is_red(s) for s in summaries[i:]):
                    last, green = summaries[i], True
                break
        if last is None or last["writes_at"] != writes:
            return check.says.get("stale") or f"run {check.name} after the last write"
        run = check.says.get("last") or f"the last {check.label} run"
        if not green:
            return f"{run} is red: {last['failures']} failures, {last['errors']} errors"
        if last["runs"] < baseline:
            # A check takes paths, and a named-file run lands here: saying so beats
            # leaving the model to guess why a green suite was refused.
            return (f"{run} has {last['runs']} {check.says.get('runs') or 'tests'}, fewer than {baseline}"
                    + (": an add needs a new test" if family == "add"
                       else check.says.get("whole") or f"; call {check.name} without paths"))
        return True

    @staticmethod
    def _new(check, tracker) -> str:
        found = tracker.baselines.new.get(check.name) or []
        if not found:
            return f"{check.label}: {tracker.gates.get(check.name, 'not run after the last write')}"
        return (f"{check.label}: {len(found)} new {check.unit}{'s' if len(found) != 1 else ''} in the files this run wrote: "
                + "; ".join(found[:5]))
