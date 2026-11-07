import os
import re
import threading

from agentic_os_harness import layout
from agentic_os_harness.graph import build
from agentic_os_harness.research import corpus, index
from agentic_os_harness.tools import node, ruby
from agentic_os_harness.tools.format import ToolResult
from agentic_os_harness.tools.git import SHORT_PATH

TEST_SUMMARY = re.compile(r"SUMMARY runs=(\d+) failures=(\d+) errors=(\d+)")
PATH_LINE = re.compile(r"[\w/.-]+\.(?:rb|ts|tsx):\d+")
# The files the code graph is built from (graph/build.py collect): a write anywhere else leaves it as it was.
GRAPHED = re.compile(rf"^{layout.API_DIR}/(?:app|lib)/.*\.rb$|^{layout.API_DIR}/db/(?:schema|seeds)\.rb$"
                     rf"|^{layout.FRONTEND_DIR}/src/.*\.(?:ts|tsx)$")
STAT_PATH = re.compile(r"^ (\S+) +\|", re.M)       # git diff --stat / log --stat
HIT_PATH = re.compile(r"^([\w/.-]+):\d+: ", re.M)  # search_repo with a path: path:line: excerpt
# What search_repo lists that an answer must read or dismiss: code, not tests, schema, migrations or locales.
SURFACED = re.compile(rf"^(?:{layout.API_DIR}/(?:app|lib)|{layout.FRONTEND_DIR}/src)/")
TSC_LINE = re.compile(r"^(\S+?)\(\d+,\d+\): (error TS.*)$")           # src/x.ts(9,2): error TS2322: y
RUBOCOP_LINE = re.compile(r"^(\S+?):\d+:\d+: \w: (?:\[Correctable\] )?(\S+): (.*)$")  # app/x.rb:51:21: C: [Correctable] Cop: why
GATE_TOOLS = ("run_tests", "run_vitest", "run_tsc", "run_eslint", "run_rubocop", "self_check")
WRITING_FAMILIES = ("bug", "add", "refactor", "delete")


def tsc_errors(lines) -> set[tuple[str, str]]:
    return {(m.group(1), m.group(2)) for m in map(TSC_LINE.match, lines) if m}


def rubocop_offences(content: str) -> dict[str, set[tuple[str, str]]]:
    """Offences per file, the path as the model names it (api/app/x.rb): rubocop prints it relative to api/."""
    found: dict[str, set[tuple[str, str]]] = {}
    for m in filter(None, map(RUBOCOP_LINE.match, content.splitlines())):
        found.setdefault(f"{layout.API_DIR}/{m.group(1)}", set()).add((m.group(2), m.group(3)))
    return found


class Tracking:
    # What a tool result changes: the tracker the gates read, and the graph and commit index that mirror the tree.
    def _track(self, name, args, result, tracker):
        tracker.note_call(name, args, result.ok)
        if name in GATE_TOOLS:
            first = next((line.strip() for line in result.content.splitlines() if line.strip()), "")
            tracker.gates[name] = result.error or first or "ok"
        if name == "read_file" and result.ok:
            tracker.note_read(args.get("path", ""))
        elif name in ("write_file", "edit_file", "delete_file", "remove_method") and result.size:
            tracker.note_write(args.get("path", ""), created=name == "write_file")
            self._refresh_graph(args.get("path", ""))
        elif name == "search_repo" and result.ok and args.get("path"):
            # The model named where to look, so what the search lists is citable and not owed.
            tracker.seen_paths.update(hit.group(1) for hit in HIT_PATH.finditer(result.content))
        elif name == "search_repo" and result.ok:
            tracker.surfaced.update(line for line in result.content.splitlines()
                                    if SURFACED.match(line) and not layout.is_test(line) and "/locales/" not in line)
        elif name in ("graph_query", "graph_impact", "graph_schema", "graph_hubs") and result.ok:
            # Every node shown carries file=path:line or a trailing path:line; confirm can cite it like any shown path.
            cites = PATH_LINE.findall(result.content)
            tracker.seen_paths.update(cites)
            if name == "graph_impact":
                tracker.impact = [] if result.content.startswith("0 dependents") else [result.content]
            if name in ("graph_query", "graph_schema"):
                # The node's own file and its dependents (the `<-` lines: who calls, owns, imports or reads it)
                # are surfaced the way search_repo's files are: read or dismissed before locate finishes. Not
                # what the node depends on (`->`: ApplicationRecord, TenantScoped, every has_many target):
                # trace 84f5481c was refused for 12 such files and read them for nothing. Transitive impact
                # is citable, not owed.
                owed = [line for line in result.content.splitlines() if not line.startswith("  ->")]
                tracker.surfaced.update(path for path in (c.rsplit(":", 1)[0] for c in PATH_LINE.findall("\n".join(owed)))
                                        if SURFACED.match(path) and not layout.is_test(path) and "/locales/" not in path)
            tracker.graph_calls += 1
        elif name in ("run_tests", "run_vitest"):
            tracker.seen_paths.update(PATH_LINE.findall(result.content))
            lines = result.content.splitlines()
            hits = [i for i, l in enumerate(lines) if l in ("Failure:", "Error:") or l.startswith(("FAIL ", " FAIL "))]
            if hits:
                tracker.last_failure = " ".join(lines[hits[0]:hits[0] + 3])[:300]
            match = TEST_SUMMARY.search(result.content)
            if match:
                runs, failures, errors = (int(group) for group in match.groups())
                tracker.note_tests({"runs": runs, "failures": failures, "errors": errors,
                                    "suite": "rails" if name == "run_tests" else "vitest"})
            elif not result.timed_out and not result.error.startswith("not under"):
                # No summary and no timeout: the runner never started, and its first line says why. A path
                # the tool refused is the model's mistake, not the machine's.
                first = next((line.strip() for line in result.content.splitlines() if line.strip()), "")
                tracker.runner_errors[name] = f"{name} {result.error}: {first[:200]}".rstrip(": ")
        elif name == "run_rubocop":
            # Offences the files carried before the run are not the run's: only a new one in a written file fails.
            offences = rubocop_offences(result.content)
            new = [path for path in tracker.written if offences.get(path, set()) - tracker.rubocop_baseline.get(path, set())]
            tracker.rubocop_ok = result.ok or (bool(offences) and not new)
        elif name == "self_check":
            tracker.selfcheck_ok = result.ok
        elif name == "run_tsc":
            # Judged against what the run wrote, not against the paths the model chose to name, and against the
            # errors those files carried before the run: a new one fails, a pre-existing one is not this run's.
            written = {layout.frontend_relative(p) for p in tracker.written if layout.in_frontend(p)}
            mine = {(path, message) for path, message in tsc_errors(result.content.splitlines()) if path in written}
            # run_tsc is red whenever a named file has an error; red on pre-existing ones only is green here.
            tracker.tsc_ok = (result.ok or bool(mine)) and not (mine - tracker.baseline_tsc() if mine else mine)
        elif name == "run_eslint":
            tracker.eslint_ok = result.ok
        elif name == "git_status" and result.ok:
            tracker.status_seen = True
            tracker.status_paths.update(SHORT_PATH.findall(result.content))
            tracker.seen_paths.update(tracker.status_paths)
        elif name == "git_diff" and result.ok:
            tracker.diffed.add(args.get("path", ""))
        elif name == "git_commit" and result.size:
            tracker.commits += 1
            # The hash on the first line and the files of the stat are what the evidence can cite.
            tracker.seen_paths.update(result.content.split(None, 1)[:1] + STAT_PATH.findall(result.content))
            self._refresh_commits()

    @staticmethod
    def _start_tsc_baseline(tracker):
        # The whole-project tsc (11-19 s in trace 0d3684f7) overlaps the diagnosis; the gate joins it when it first judges.
        if not node.tsc_installed():
            return
        def measure():
            try:
                found = node.tsc_errors()
            except Exception:  # no node, no frontend: the gate then judges as before, against zero
                found = ToolResult(False)
            tracker.tsc_baseline = set() if isinstance(found, ToolResult) else tsc_errors(found)
        tracker.tsc_baseline_thread = threading.Thread(target=measure, daemon=True)
        tracker.tsc_baseline_thread.start()

    def _rubocop_baseline(self, path: str, tracker):
        """The offences a Ruby file carries before this run's first write to it (1.0 s a file, measured)."""
        if not (path.endswith(".rb") and layout.in_api(path)) or path in tracker.written or path in tracker.rubocop_baseline:
            return
        try:
            result = ruby.run_rubocop([path])
        except Exception:  # no ruby with prism: the gate then judges as before, against zero
            return
        tracker.rubocop_baseline[path] = rubocop_offences(result.content).get(path, set())
        if tracker.rubocop_baseline[path]:
            self.on_event("note", f"rubocop baseline: {len(tracker.rubocop_baseline[path])} offences already in {path}")

    def _refresh_stale_graph(self) -> str:
        # The graph sat at Oct 28 while 96 of its files changed (2026-11-04): a run that queries it must
        # see the tree it works on. The watcher does this on save; a run does it on start when none ran.
        try:
            changed = build.refresh_stale(os.environ["ERP_ROOT"])
        except Exception as exc:  # the graph is a helper; a run without a fresh one still answers from the files
            return f"graph not refreshed: {exc}"
        return f"graph refreshed for {len(changed)} changed files" if changed else "graph current"

    def _refresh_graph(self, path: str):
        # delete_file, graph_impact and research read the graph during the run: after a write it must
        # describe the tree this run made, not the one the last rebuild saw (var/graph.json sat at
        # Sep 17 while clifford moved on to Sep 30). refresh re-dumps the one file and reloads: 0.33 s.
        if not GRAPHED.match(path):
            return
        try:
            build.refresh(os.environ["ERP_ROOT"], [path])
            self.on_event("note", f"graph refreshed: {path}")
        except Exception as exc:  # the graph is a helper; the tree is the work. A failed dump must not end the run.
            self.on_event("note", f"graph refresh failed for {path}: {exc}")

    def _refresh_commits(self):
        # The researcher's `commit` kind is git log as of the last reindex; the commit this run just
        # made is the one the next question is about. replace re-embeds the whole log (6 commits today).
        try:
            count = index.replace("commit", corpus.commits(os.environ["ERP_ROOT"]))
            self.on_event("note", f"commit index refreshed: {count}")
        except Exception as exc:  # the index is a helper; the commit is already in git.
            self.on_event("note", f"commit index refresh failed: {exc}")
