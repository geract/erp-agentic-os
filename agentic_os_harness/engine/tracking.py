import re
import threading

from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.graph import build
from agentic_os_harness.research import corpus, index
from agentic_os_harness.tools import files
from agentic_os_harness.engine.baseline import FINDING_ROLES
from agentic_os_harness.tools.git import SHORT_PATH

TEST_SUMMARY = re.compile(r"SUMMARY runs=(\d+) failures=(\d+) errors=(\d+)")
# A cite of the project's code, by its suffixes: x.rb:12 for the ERP.
PATH_LINE = re.compile(rf"[\w/.-]+\.(?:{layout.suffix_pattern()}):\d+")
# graph_query's path:start-end of a method or symbol
PATH_RANGE = re.compile(rf"([\w/.-]+\.(?:{layout.suffix_pattern()})):(\d+)-(\d+)")
RANGE_TRAILER = re.compile(r"^\(lines (\d+)-(\d+) of (\d+);", re.M)  # read_file's close of a range read
STAT_PATH = re.compile(r"^ (\S+) +\|", re.M)       # git diff --stat / log --stat
HIT_PATH = re.compile(r"^([\w/.-]+):\d+: ", re.M)  # search_repo with a path: path:line: excerpt
HUB_DEPENDENTS = 12  # more `<-` lines than this and the node is a hub: its dependents are citable, not owed
# A `<-` dependent through an association names a model that owns or references the node, not code that runs it:
# run dcc41ecc owed CustomerAsset (has_many), Invoice (has_one) and ServiceOrderUserAssignment (belongs_to) of
# ServiceOrder for a task about a line's price, and the harness read the three for nothing.
ASSOCIATION_EDGE = re.compile(r"^\s+<- \S+ \((?:belongs_to|has_many|has_one|has_and_belongs_to_many|cascades_to)\)")
WRITING_FAMILIES = planner.WRITING_FAMILIES  # defined with the families; still imported from here by gates and loop
ALL_OF_IT = re.compile(r"\b(?:all|every|everywhere|todas?|todos?|cada)\b", re.I)  # the question wants the whole list
IMPORT_LINES = 80  # a view's imports sit above its first 80 lines; a window read from line 105 does not show them


def named_by(node: str, text: str) -> bool:
    """Whether the instruction names this graph node: the node itself, or its own name after the owner, table or
    kind prefix (column:product_variants.price_cents -> price_cents, Product#recent -> recent)."""
    if not node or not text:
        return False
    own = re.split(r"[:#.]", node)[-1]
    return node in text or bool(own and re.search(rf"\b{re.escape(own)}\b", text))


def gate_line(name: str, result) -> str:
    """What the report's Verify line says a gate said: a suite's SUMMARY, the check's own total (rubocop's, eslint's),
    else the first line. Run b7162acf printed `run_vitest: RUN  v3.2.7 /Users/…; run_rubocop: Inspecting 2 files`."""
    check = layout.check(name)
    found = TEST_SUMMARY.search(result.content) if check and check.role == "test" else None
    if found:
        return found.group(0).strip()
    said = check.line(result) if check and check.line else None
    if said:
        return said
    first = next((line.strip() for line in result.content.splitlines() if line.strip()), "")
    return result.error or first or "ok"


# What a result changes, by the tool that gave it: the Tracking method that reads it (it answers False when the result
# changed nothing: a failed read, a write that wrote nothing). A new core tool is a line here and its method.
TRACKED = {
    "read_file": "_track_read",
    "write_file": "_track_write", "edit_file": "_track_write", "delete_file": "_track_write", "remove_method": "_track_write",
    "search_repo": "_track_search",
    "graph_query": "_track_graph", "graph_impact": "_track_graph", "graph_schema": "_track_graph", "graph_hubs": "_track_graph",
    "git_status": "_track_git_status", "git_diff": "_track_git_diff", "git_commit": "_track_git_commit",
    "gh_pr_create": "_track_pr",
}
# And by the role of the check a tool is, whatever its name: a suite, a linter or typecheck judged by what is new; any
# other role is the project's own rules.
CHECKED = {"test": "_track_suite", **{role: "_track_findings" for role in FINDING_ROLES}}


class Tracking:
    # What a tool result changes: the tracker the gates read, and the graph and commit index that mirror the tree.
    def _track(self, name, args, result, tracker):
        """What one tool result changes in the tracker: by the tool's name (TRACKED), else by the role of the check it is."""
        tracker.note_call(name, args, result.ok)
        check = layout.check(name)
        if check is not None:
            tracker.gates[name] = gate_line(name, result)
        tracked = TRACKED.get(name)
        if tracked is not None and getattr(self, tracked)(name, args, result, tracker):
            return
        if check is not None:
            getattr(self, CHECKED.get(check.role, "_track_rules"))(name, args, result, tracker, check)

    @staticmethod
    def _track_read(name, args, result, tracker) -> bool:
        if not result.ok:
            return False
        # A range (one method, as the graph showed it) settles coverage, cites and, since run dcc41ecc read jsonApi.ts
        # in 7 windows for one edit, an edit too (edit_file's exact-once match is the guard against a blind one).
        # A range that covers the file (run b5f461aa asked for 1-600 of a 1,437-line view) is a whole read.
        shown = RANGE_TRAILER.search(result.content)
        partial = args.get("outline") or (args.get("end_line") and not (
            shown and shown.group(1) == "1" and shown.group(2) == shown.group(3)))
        (tracker.note_range if partial else tracker.note_read)(args.get("path", ""))
        if not partial:
            tracker.shown_whole[args.get("path", "")] = tracker.rounds
        owed_imports = layout.hook(args.get("path", ""), "owed_imports")
        if owed_imports:
            # What a file hands to a module the graph has no edge for is owed with it (the adapter says which).
            imports = result.content
            if int(args.get("start_line") or 1) > 1 or args.get("end_line") or args.get("outline"):
                # Read from line 105 (traces 27223ec6, 479251ae), the window never shows the import on line 24.
                target = files.resolve(args.get("path", ""))
                if target is not None and target.is_file():
                    imports += "\n" + "\n".join(target.read_text(errors="replace").splitlines()[:IMPORT_LINES])
            tracker.surfaced.update(owed_imports(args.get("path", ""), imports))
        return True

    def _track_write(self, name, args, result, tracker) -> bool:
        if not result.size:
            return False
        tracker.note_write(args.get("path", ""), created=name == "write_file")
        self._refresh_graph(args.get("path", ""))
        return True

    @staticmethod
    def _track_search(name, args, result, tracker) -> bool:
        if not result.ok:
            return False
        if args.get("path"):
            # The model named where to look, so what the search lists is citable and not owed.
            tracker.seen_paths.update(hit.group(1) for hit in HIT_PATH.finditer(result.content))
        else:
            # A line with a space is the directory map ("api/app/models: 10 files"), not a file.
            listed = [line for line in result.content.splitlines() if " " not in line and layout.owed(line)]
            (tracker.surfaced if tracker.owes_listings else tracker.seen_paths).update(listed)
        return True

    def _track_graph(self, name, args, result, tracker) -> bool:
        if not result.ok:
            return False
        # Every node shown carries file=path:line or a trailing path:line; confirm can cite it like any shown path.
        cites = PATH_LINE.findall(result.content)
        tracker.seen_paths.update(cites)
        if name == "graph_impact":
            tracker.impact = [] if result.content.startswith("0 dependents") else [result.content]
            tracker.impacts[args.get("name") or ""] = tracker.impact  # per node: gates.target_impact picks the target's
            # The dependents of a node the question itself names, when it asks for all of them, are the answer's
            # list: experiment 47's question_price_views listed PosOrderLine under price_cents and never read or
            # cited pos_order_line.rb. Owed like search_repo's files; the hub cap stays for every other node.
            if named_by(args.get("name") or "", tracker.instruction) and ALL_OF_IT.search(tracker.instruction):
                tracker.surfaced.update(path for path in (c.rsplit(":", 1)[0] for c in cites) if layout.owed(path))
        if name in ("graph_query", "graph_schema"):
            self._owe_dependents(result, tracker)
        tracker.graph_calls += 1
        return True

    @staticmethod
    def _owe_dependents(result, tracker):
        # The node's own file and its dependents (the `<-` lines: who calls, owns, imports or reads it)
        # are surfaced the way search_repo's files are: read or dismissed before locate finishes. Not
        # what the node depends on (`->`: ApplicationRecord, TenantScoped, every has_many target):
        # trace 84f5481c was refused for 12 such files and read them for nothing. Transitive impact
        # is citable, not owed. Nor are a module's includers: TenantScoped has 69 (trace 3600045d, 67 files
        # owed for a question about the concern itself); they are the answer's list, read on demand. Nor
        # the dependents of any hub: graph_query Current listed every reader of Current.organization and
        # locate read 14 of them for a question about TenantScoped (trace 361d0044, 177k tokens).
        lines = result.content.splitlines()
        dependents = [line for line in lines if line.startswith("  <-")]
        hub = len(dependents) > HUB_DEPENDENTS
        whole_list = ALL_OF_IT.search(tracker.instruction)  # "todas" wants every dependent, associations too

        def citable_only(line: str) -> bool:
            return hub or "(includes)" in line or (not whole_list and ASSOCIATION_EDGE.match(line) is not None)
        owed = [line for line in lines
                if not line.startswith("  ->") and not (line.startswith("  <-") and citable_only(line))]
        tracker.surfaced.update(path for path in (c.rsplit(":", 1)[0] for c in PATH_LINE.findall("\n".join(owed)))
                                if layout.owed(path))
        # What is owed of a dependent is the method that depends, shown as path:a-b: the coverage refusal reads
        # that range. The node's own file and a question that says all/todas keep the whole file.
        if not ALL_OF_IT.search(tracker.instruction):
            for m in PATH_RANGE.finditer("\n".join(line for line in owed if line.startswith("  <-"))):
                if m.group(1) in tracker.surfaced:
                    tracker.surfaced_ranges[m.group(1)] = (int(m.group(2)), int(m.group(3)))

    @staticmethod
    def _track_suite(name, args, result, tracker, check):
        tracker.seen_paths.update(PATH_LINE.findall(result.content))
        lines = result.content.splitlines()
        hits = [i for i, text in enumerate(lines) if text in ("Failure:", "Error:") or text.startswith(("FAIL ", " FAIL "))]
        if hits:
            tracker.last_failure = " ".join(lines[hits[0]:hits[0] + 3])[:300]
        # The test files a red suite names, as the model names them: the runner prints them from its own directory.
        component = layout.component(check.component)
        failing = [component.under(p) for p in dict.fromkeys(check.failed.findall(result.content))] if check.failed else []
        tracker.failing_tests += [path for path in failing if path not in tracker.failing_tests]
        match = TEST_SUMMARY.search(result.content)
        if match:
            runs, failures, errors = (int(group) for group in match.groups())
            tracker.note_tests({"runs": runs, "failures": failures, "errors": errors,
                                "suite": check.label,
                                "paths": list(args.get("paths") or []),
                                # This run's red files, apart from the episode's: the gates ask of them alone
                                # whether the tree was already red (gates._judge_red).
                                "failing": failing})
        elif not result.timed_out and not result.error.startswith("not under"):
            # No summary and no timeout: the runner never started, and its first line says why. A path
            # the tool refused is the model's mistake, not the machine's.
            first = next((line.strip() for line in result.content.splitlines() if line.strip()), "")
            tracker.runner_errors[name] = f"{name} {result.error}: {first[:200]}".rstrip(": ")

    @staticmethod
    def _track_findings(name, args, result, tracker, check):
        # Offences the files carried before the run are not the run's: only a new one in a written file fails.
        ok = tracker.ok[name] = tracker.baselines.judge(name, result, tracker.written)
        if ok and not result.ok:
            # The report's line says the gate's verdict, not the tool's exit code: run 80f36044's model re-ran
            # rubocop by hand twice over "ruby exited 1" that the gate had already accepted, and run dcc41ecc's
            # report read "run_tsc: type errors in the given files" of errors the gate had accepted.
            tracker.gates[name] = f"{gate_line(name, result)}; 0 new in the files this run wrote"

    @staticmethod
    def _track_rules(name, args, result, tracker, check):
        tracker.ok[name] = result.ok  # the project's own rules: red or green, nothing a file carried before

    @staticmethod
    def _track_git_status(name, args, result, tracker) -> bool:
        if not result.ok:
            return False
        tracker.status_seen = True
        tracker.status_paths.update(SHORT_PATH.findall(result.content))
        tracker.seen_paths.update(tracker.status_paths)
        return True

    @staticmethod
    def _track_git_diff(name, args, result, tracker) -> bool:
        if not result.ok:
            return False
        tracker.diffed.add(args.get("path", ""))
        return True

    def _track_git_commit(self, name, args, result, tracker) -> bool:
        if not result.size:
            return False
        tracker.commits += 1
        tracker.commit_shas.append(result.content.split(None, 1)[0])
        tracker.committed.update(args.get("paths") or [])
        # The hash on the first line and the files of the stat are what the evidence can cite.
        tracker.seen_paths.update(result.content.split(None, 1)[:1] + STAT_PATH.findall(result.content))
        self._refresh_commits()
        return True

    @staticmethod
    def _track_pr(name, args, result, tracker) -> bool:
        if not result.ok:
            return False
        # One pull request per repository branched; its URL is what publish's evidence cites.
        tracker.prs[args.get("repo") or ""] = result.content.strip()
        tracker.seen_paths.add(result.content.strip())
        return True

    def _refresh_stale_graph(self) -> str:
        # The graph sat at Oct 28 while 96 of its files changed (2026-11-04): a run that queries it must
        # see the tree it works on. The watcher does this on save; a run does it on start when none ran.
        try:
            changed = build.refresh_stale(layout.raw_root())
        except Exception as exc:  # the graph is a helper; a run without a fresh one still answers from the files
            return f"graph not refreshed: {exc}"
        return f"graph refreshed for {len(changed)} changed files" if changed else "graph current"

    def _start_corpus_refresh(self):
        # Off the run's path, like the tsc baseline: embedding ~1,000 comments must not delay round 1.
        def refresh():
            self.on_event("note", self._refresh_stale_corpus())
        threading.Thread(target=refresh, daemon=True).start()

    def _refresh_stale_corpus(self) -> str:
        # The "why" the prompts send the model to (search_corpus, research) was 675 comments of 997 and 6 commits of
        # 25 on 2026-11-08, none from the frontend: the index is replaced when its counts differ from the tree's.
        try:
            root = layout.raw_root()
            indexed = index.counts()
            fresh = {"comment": corpus.comments(root) + corpus.ts_comments(root), "commit": corpus.commits(root)}
            replaced = [f"{kind} {index.replace(kind, chunks)}" for kind, chunks in fresh.items()
                        if indexed.get(kind, 0) != len(chunks)]
        except Exception as exc:  # the index is a helper; a run without it still answers from the files
            return f"corpus not refreshed: {exc}"
        return "corpus reindexed: " + ", ".join(replaced) if replaced else "corpus current"

    def _refresh_graph(self, path: str):
        # delete_file, graph_impact and research read the graph during the run: after a write it must
        # describe the tree this run made, not the one the last rebuild saw (var/graph.json sat at
        # Sep 17 while clifford moved on to Sep 30). refresh re-dumps the one file and reloads: 0.33 s.
        if not build.is_graphed(path):
            return
        try:
            build.refresh(layout.raw_root(), [path])
            self.on_event("note", f"graph refreshed: {path}")
        except Exception as exc:  # the graph is a helper; the tree is the work. A failed dump must not end the run.
            self.on_event("note", f"graph refresh failed for {path}: {exc}")

    def _refresh_commits(self):
        # The researcher's `commit` kind is git log as of the last reindex; the commit this run just
        # made is the one the next question is about. replace re-embeds the whole log (6 commits today).
        try:
            count = index.replace("commit", corpus.commits(layout.raw_root()))
            self.on_event("note", f"commit index refreshed: {count}")
        except Exception as exc:  # the index is a helper; the commit is already in git.
            self.on_event("note", f"commit index refresh failed: {exc}")
