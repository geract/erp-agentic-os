import contextvars
import os
import re
from concurrent.futures import ThreadPoolExecutor

from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.tracking import PATH_LINE, WRITING_FAMILIES
from agentic_os_harness.memory.working import PATHS
from agentic_os_harness.reflect import review
from agentic_os_harness.tools import files, node

NUMBERED = re.compile(r"^\s*\d+\.")
GATES_NOTE = re.compile(r"^\s*gates:\s*(.+)$", re.M)  # a replanned fix's notes: why nothing is written for the finding
OWED_READS = 6  # files a coverage refusal reads for the model; more is a map the notes should settle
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


def rendered_by_a_test(view: str) -> bool:
    """Whether some test under frontend/src renders the view: it imports the view, or it imports a view that imports
    it (run 5ec09e0e's InventoryPage.test.tsx exercised the sidebar's "Todos los almacenes" button through the page,
    and the gate asked for a sidebar test all the same)."""
    name = view.rsplit("/", 1)[-1].removesuffix(".tsx")
    src = files.frontend_root() / "src"
    if not src.is_dir():
        return False
    tests, views = [], {}
    for path in src.rglob("*.ts*"):
        rel = f"{layout.FRONTEND_DIR}/{path.relative_to(files.frontend_root())}"
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if layout.is_test(rel):
            tests.append(text)
        elif "/src/views/" in rel and rel.endswith(".tsx"):
            views[path.name.removesuffix(".tsx")] = text

    def imports(text: str, module: str) -> bool:
        return f"/{module}'" in text or f'/{module}"' in text
    parents = [other for other, text in views.items() if other != name and imports(text, name)]
    return any(imports(test, name) or any(imports(test, parent) for parent in parents) for test in tests)


def red_suites(tracker) -> set[str]:
    """The suites whose last run is red: rails, vitest, both or neither."""
    last: dict[str, dict] = {}
    for summary in tracker.test_summaries:
        last[summary.get("suite", "rails")] = summary
    return {suite for suite, summary in last.items() if summary["failures"] or summary["errors"]}


def refused(family: str, name: str, args: dict, forbidden=(), red=(), created=()) -> str:
    """created: the files this run wrote new. Its own test is not an existing one: run a10 could not fix a rubocop offence
    in the test it had just written, and the gates reported it unresolved after two replans."""
    path = args.get("path", "")
    if name in ("edit_file", "write_file") and path in forbidden:
        # The instruction's negation is a hard constraint, in every family and whatever a lesson or a plan says.
        return f"the instruction forbids writing {path}; the plan must not touch it"
    if family == "bug" and name in ("edit_file", "write_file") and len(red) == 1:
        # Experiment 45: a recalled lesson sent three bug fixes into frontend/src/locales/lang/en.json while the
        # rails suite was the red one. The red suite says which code base holds the bug; the other is not its fix.
        side, other = ("api/", "frontend/") if "rails" in red else ("frontend/", "api/")
        if path.startswith(other):
            return f"the red suite is {side}: a write to {other} is not its fix"
    if name == "write_file" and layout.in_frontend(path) and path.endswith((".ts", ".tsx")) and not layout.is_test(path):
        # Experiment 49 graded add_frontend_util 4.55 twice for "the extra default export and its identity test":
        # the named export the task asked for, exported again as default, and a test that the two are the same object.
        content = args.get("content") or ""
        default = DEFAULT_EXPORT.search(content)
        if default and default.group(1) in NAMED_EXPORT.findall(content):
            return f"{default.group(1)} is exported twice (named and default): export it once, as the instruction names it"
    # Runs created stub files for classes they could not find, and rewrote assertions to match the bug. A new test
    # file weakens no assertion, and the render gate asks for one: run dcc41ecc's fix could not write it and stopped.
    if family == "bug" and name == "write_file" and not layout.is_test(path):
        return "a bug fix changes existing files; the only new file is a test"
    if family == "bug" and name == "edit_file" and layout.is_test(path) and path not in created:
        return "the bug is in the code under test; the existing tests are read-only for this task"
    # The runs >= baseline floor in verify catches deleted tests, not weakened assertions.
    if family == "refactor" and name == "edit_file" and layout.is_test(path) and path not in created:
        return "a refactor preserves behaviour; the existing tests are read-only for this task"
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
        evidence = self._final_evidence(step, args, tracker)
        if not evidence:
            return "evidence must not be empty"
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
        if step.name == "review":
            if not tracker.status_seen:
                return "call git_status first"
            # git_status names the files; the step's goal is to have read each one's change. After a build, the
            # scope is what it wrote: the tree may hold the user's own changes, which are nobody's to commit here.
            missing = sorted((tracker.commit_scope or tracker.status_paths) - tracker.diffed - tracker.files_read)
            if missing:
                return "git_diff or read_file each changed file first: " + ", ".join(missing)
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
        if step.name == "publish":
            waiting = [prefix or "the repository" for prefix in tracker.branches if prefix not in tracker.prs]
            if waiting:
                return "no pull request opened yet for " + ", ".join(waiting) + ": call gh_pr_create"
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
        if step.name in ("fix", "delete") and plan is not None and plan.items:
            # Fix of trace 3d14e304 was accepted with nine of fourteen plan items written; the other five were
            # never returned to. Once per step, like the unread files: the second finish goes through and the
            # report lists what stayed pending, for --resume.
            planner.defer_items(plan, args.get("notes") or "")
            pending = planner.pending_items(plan)
            if pending and step.name not in tracker.items_nudged:
                tracker.items_nudged.add(step.name)
                tracker.kept_evidence[step.name] = evidence
                return ("plan items still pending: " + "; ".join(f"{i.n} ({', '.join(i.targets)})" for i in pending)
                        + ". Write each one, or defer it with a notes line `item N: why`. Your evidence is kept")
        if step.name == "confirm":
            if tracker.impact is None:
                return "run graph_impact on what you will delete first"
            if self.target_impact(tracker, plan):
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
            # d12 of experiment 32: the plan said "that destroy body I have not read" of the controller its step 2 edits,
            # and the line it skipped (`if @so.completed?`) made the fix unneeded. Once per step, read for the model.
            unread = [p for p in edited(evidence) if p not in tracker.files_read | tracker.ranges_read]
            if step.name == planner.PLAN_STEP.get(family) and not no_change and unread \
                    and step.name not in tracker.edit_nudged:
                tracker.edit_nudged.add(step.name)
                tracker.kept_evidence[step.name] = evidence
                tracker.owed_reads = [{"path": p} for p in unread][:OWED_READS]
                return ("the plan edits files it has not read: " + ", ".join(unread) + "; they are read for you below. "
                        "If what they hold changes the plan, rewrite it; else reply with finish_step carrying notes only")
            if not any(path in evidence for path in tracker.files_read | tracker.ranges_read if not layout.is_test(path)):
                return "cite a file you read outside the tests: the code the failing test exercises"
        if not any(path in evidence for path in tracker.seen_paths):
            return ("evidence must cite a file the tools showed, exactly as shown "
                    "(a path you read or wrote, or file:line from the test output)")
        # The gates (suite, rubocop, self_check, vitest, tsc, eslint, the render test and the review) are judged by the
        # harness's own gates step (Engine._run_gates) once fix closes; verify as a model step no longer exists.
        verdict = self._report_shape(step, evidence, tracker, family, bool(no_change))
        if verdict is not True:
            return verdict
        return self._scope_covered(step, evidence, tracker, family, plan)

    def _gate_verdict(self, tracker, family):
        """What the gates say of the tree after the last write: "gates red" for a red suite of a code base the run
        wrote, "gates failed: …" for a stale or failing gate (the verdicts the model's verify used to be refused
        with), True when every gate of every written code base is green."""
        rails, frontend = self._owes(tracker)
        owed = ({"rails"} if rails else set()) | ({"vitest"} if frontend else set())
        if red_suites(tracker) & owed:
            return "gates red"
        verdicts = []
        for owes, judge in ((rails, self._verify_rails), (frontend, self._verify_frontend)):
            verdict = judge(tracker, family) if owes else True
            if verdict is not True:
                verdicts.append(verdict)
        return "gates failed: " + "; ".join(verdicts) if verdicts else True

    def _review(self, tracker, family, beside=None):
        """The independent read of the diff, once per state of the tree; the files the run read that the written
        ones lean on travel with it (run b7162acf's review never saw the sidebar the written page renders). A second
        review reads only the diffs of the files written since the first and that one's findings: run 80f36044 sent
        the same 60k-character bundle twice ($0.12 each) for three changed files. `beside` runs while the reviewer reads:
        the bundle is collected first, so what it does to the tree (proof reverts files) never reaches the review."""
        read = tracker.files_read | tracker.ranges_read | tracker.read_before
        earlier = tracker.review if tracker.review_at >= 0 and tracker.review is not None else None
        changed = sorted(tracker.changed_since_review) if earlier is not None else sorted(tracker.written)
        bundle = review.collect(changed, read, earlier=earlier, written=sorted(tracker.written))
        if beside is None:
            found = review.findings(self.llm, family, bundle)
        else:
            with ThreadPoolExecutor(1) as pool:
                reading = pool.submit(contextvars.copy_context().run, review.findings, self.llm, family, bundle)
                beside()
                found = reading.result()
        tracker.review, tracker.review_at = found, tracker.writes
        tracker.changed_since_review.clear()
        self.on_event("note", "review unavailable" if found is None else f"review: {len(found)} findings"
                      + (" (delta)" if earlier is not None else ""))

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

    def _verify_rails(self, tracker, family):
        baseline = int(os.environ.get("AGENT_BASELINE_RUNS", "627")) + (1 if family == "add" else 0)
        # The whole suite green after the last write is the verdict; a green named-file run after
        # it only adds a check. Episode 957f8d7a ran three files after its green suite, was refused
        # for "8 runs", and spent its budget on a re-run that hung.
        summaries = [s for s in tracker.test_summaries if s.get("suite", "rails") == "rails"]
        last = summaries[-1] if summaries else None
        green = last is not None and not (last["failures"] or last["errors"])
        writes = tracker.writes_by["api"]
        for i in range(len(summaries) - 1, -1, -1):
            if summaries[i]["runs"] >= baseline:
                if summaries[i]["writes_at"] == writes and \
                        not any(s["failures"] or s["errors"] for s in summaries[i:]):
                    last, green = summaries[i], True
                break
        if last is None or last["writes_at"] != writes:
            return "run the test suite after the last write"
        if not green:
            return f"the last test run is red: {last['failures']} failures, {last['errors']} errors"
        if last["runs"] < baseline:
            # run_tests takes paths now, and a named-file run lands here: saying so beats
            # leaving the model to guess why a green suite was refused.
            return (f"the last test run has {last['runs']} runs, fewer than {baseline}"
                    + (": an add needs a new test" if family == "add"
                       else "; call run_tests without paths, verify needs the whole suite"))
        # The verdicts name the finding: the model reads them in fix, where no verify step runs the gate again.
        if not tracker.rubocop_ok:
            return self._new("rubocop", "offence", tracker, "run_rubocop")
        if not tracker.selfcheck_ok:
            return f"self_check: {tracker.gates.get('self_check', 'the rules of api/AGENTS.md are violated')}"
        return True

    @staticmethod
    def _new(label: str, unit: str, tracker, name: str) -> str:
        found = tracker.baselines.new.get(name) or []
        if not found:
            return f"{label}: {tracker.gates.get(name, 'not run after the last write')}"
        return (f"{label}: {len(found)} new {unit}{'s' if len(found) != 1 else ''} in the files this run wrote: "
                + "; ".join(found[:5]))

    def _verify_frontend(self, tracker, family):
        # The same shape as the Ruby gates: vitest green after the last write, with at least the
        # baseline's tests (one more for an add), then tsc on the written files and eslint.
        # tsc and eslint read TypeScript. A .env or a .json is one of unchecked_writes: named in the evidence instead.
        typescript = any(p.endswith((".ts", ".tsx")) for p in tracker.written if layout.in_frontend(p))
        if node.vitest_installed():
            baseline = int(os.environ.get("AGENT_FRONTEND_BASELINE_RUNS", "0")) + (1 if family == "add" else 0)
            summaries = [s for s in tracker.test_summaries if s.get("suite") == "vitest"]
            last = summaries[-1] if summaries else None
            if last is None or last["writes_at"] != tracker.writes_by["frontend"]:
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
            return self._new("tsc", "type error", tracker, "run_tsc")
        if not tracker.eslint_ok:
            return self._new("eslint", "error", tracker, "run_eslint")
        # A screen the run wrote is seen by a test that renders it (testing-library and jsdom are installed,
        # frontend/package.json), or the report says it was not. Refused once, like the other once-gates.
        views = [p for p in sorted(tracker.written) if layout.in_frontend(p) and "/src/views/" in p
                 and p.endswith(".tsx") and not layout.is_test(p)]
        if views:
            untested = [view for view in views if not rendered_by_a_test(view)]
            tracker.render_tested = not untested
            if untested and not tracker.render_nudged:
                tracker.render_nudged = True
                return (f"render test for {untested[0]} missing: @testing-library/react and jsdom are installed "
                        f"({layout.FRONTEND_DIR}/package.json); write_file one under __tests__ that renders it and asserts "
                        "what the user sees (a new test is allowed in every family), then run_vitest with its path")
        return True
