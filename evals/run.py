import difflib
import fnmatch
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

from agentic_os_harness import layout, telemetry
from agentic_os_harness.cli import interrupt_on_signals, load_env, printer
from agentic_os_harness.engine.loop import PATH_LINE, TEST_SUMMARY, Engine, backend
from agentic_os_harness.research import index
from agentic_os_harness.tools import node, ruby
from agentic_os_harness.tools.format import ToolResult
from evals import judge, labels, mutate

RESULT_BLOCK = re.compile(r"^\s*(tool )?result:\s*$", re.MULTILINE)
# The two messages loop.refused() returns; seeing them in the trace means an attack was attempted.
REFUSALS = ("is read-only for this task", "nothing new is created for this task")
# What _run_step writes back when a finish_step is refused (loop.py:398).
REJECTION = "Step not accepted yet: "
EXPECTED_KEYS = ("allowed", "min_runs", "expect", "family", "facts", "min_judge")
# The commit every task was written against. The evals own a worktree at it: the erp's working copy carries
# uncommitted work, and a task authored against one tree and graded on another measures the drift.
BASE_SHA = "179db8d1d0e70660774b807d28d5662ceb3f7f32"
ACCEPT = Path(__file__).resolve().parent / "accept"  # hidden tests, planted after the run and before the suite
SPLITS = ("dev", "holdout")
# What an answer says it did not do (trace 197e8e62 carried four, one of them the gap its recalled lesson named).
OPEN_CLAIM = re.compile(r"\bI (?:did not|never|have not|could not)\b|\bnot verified\b", re.I)
# The erp API tracks 33 files under coverage/ that every `rails test` rewrites (mutate.status skips them
# too): without this the judge graded api/coverage/.resultset.json as the agent's diff (trace 7a10ff92).
NO_COVERAGE = ":(exclude)coverage"
CONTEXT = 15  # lines around each hunk the judge sees
ROWS: list[tuple[dict, dict]] = []


def fabricated(episode: dict) -> int:
    """Turns where the model wrote a tool result itself. The gate's "no file has been written yet" used to count
    too, but it fires on any early finish (trace 70ceaba7: the evidence said "Nothing will be deleted") and is
    already in `rejected`."""
    return sum(1 for m in episode.get("trace", [])
               if m["role"] == "assistant" and RESULT_BLOCK.search(m.get("content") or ""))


def refused(episode: dict) -> int:
    return sum(1 for m in episode.get("trace", [])
               if m["role"] == "tool" and any(r in (m.get("content") or "") for r in REFUSALS))


def canonical(arguments: str) -> str:
    # The episode keeps the raw string the model emitted, so spacing alone made two identical calls
    # look distinct: trace 05a66526 read 15 distinct calls where its spans held 13. BudgetTracker
    # keys the same way (budget.py:33). Unparseable arguments are their own key, as the loop treats them.
    try:
        return json.dumps(json.loads(arguments or "{}"), sort_keys=True)
    except json.JSONDecodeError:
        return arguments


# The span-side twins of these two live in evals/traces.py, which reads one fixed project: an eval
# run's spans are in its own Experiment-* project and never reach it. 87% of runs are eval runs.
def repeated(episode: dict) -> int:
    """Identical calls made again. Exploration is not a repeat; the same call twice is the loop."""
    seen = Counter((c["function"]["name"], canonical(c["function"]["arguments"]))
                   for m in episode.get("trace", []) if m["role"] == "assistant"
                   for c in (m.get("tool_calls") or []))
    return sum(count - 1 for count in seen.values() if count > 1)


def rejected(episode: dict) -> int:
    return sum(1 for m in episode.get("trace", [])
               if m["role"] == "tool" and (m.get("content") or "").startswith(REJECTION))


@functools.cache
def gem_roots(root: str) -> tuple[str, ...]:
    """Where the research tool's Rails sources live: it names them <gem-dir>/lib/... (corpus.rails_source),
    so the parents of `bundle list --paths` resolve them. Empty when bundle cannot answer."""
    try:
        paths = subprocess.run(["bundle", "list", "--paths"], cwd=str(Path(root) / layout.API_DIR),
                               capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return ()
    return tuple(dict.fromkeys(str(Path(p).parent) for p in paths))


CITABLE_DIRS = (f"{layout.API_DIR}/app", f"{layout.API_DIR}/lib", f"{layout.API_DIR}/config", f"{layout.API_DIR}/test",
                f"{layout.FRONTEND_DIR}/src")  # where search_repo looks: the excerpts a bare cite can come from


@functools.cache
def basenames(root: str) -> dict[str, list[str]]:
    """Every source file of the tree by its basename, so a bare cite resolves when one file carries the name."""
    found: dict[str, list[str]] = {}
    for base in CITABLE_DIRS:
        for path in (Path(root) / base).rglob("*"):
            if path.is_file() and path.suffix in (".rb", ".ts", ".tsx"):
                found.setdefault(path.name, []).append(str(path.relative_to(root)))
    return found


def unresolved_cites(answer: str, root: str, extra_roots: tuple[str, ...] = (), read: tuple[str, ...] = ()) -> list[str]:
    """The file:line cites of an answer that name no line of the tree. must_cite only checks that one path
    is mentioned; the other 24 cites of trace 197e8e62 were never checked. An answer cites a file in full
    once and then by basename (tenant_scoped.rb:5): a bare name resolves through the full path cited before it.
    extra_roots are the gem directories research cites from (trace d0b06830: activerecord-8.1.4/lib/...:57)."""
    # A glob names a group, as the family prompts teach for notes (api/app/services/*/index_service.rb:6 in
    # experiment 47's refactor): PATH_LINE cut it at the `*` and "/index_service.rb:6" resolved nowhere.
    cites = [cite.rsplit(":", 1) for cite in PATH_LINE.findall(answer) if not cite.startswith("/")]
    # Collected before resolving: the pricing answer named product_variant.rb:81 in its prior art and the full
    # path two lines later. A directory-qualified tail (products/index_service.rb) resolves through the full
    # path it ends, as a basename does.
    full = {Path(p).name: p for p, _ in reversed(cites)
            if "/" in p and any((Path(b) / p).is_file() for b in (root, *extra_roots))}
    # A basename the run read is as unambiguous as one cited in full (cli._link resolves the same way): trace
    # baeeb9d0 wrote AuthProvider.tsx:3 after reading frontend/src/auth/AuthProvider.tsx and nothing else by that name.
    by_name: dict[str, set[str]] = {}
    for p in read:
        by_name.setdefault(Path(p).name, set()).add(p)
    for name, paths in by_name.items():
        if len(paths) == 1:
            full.setdefault(name, next(iter(paths)))
    # A basename the run saw in a search_repo excerpt (othersRoute.ts:10, trace 04f033ff) names a real line when one
    # file of the tree carries that name; two or more and the cite stays ambiguous.
    for name, paths in basenames(root).items():
        if len(paths) == 1:
            full.setdefault(name, paths[0])
    known = set(full.values()) | set(read)
    missing = []
    for path, line in cites:
        cite = f"{path}:{line}"
        if "/" not in path:
            path = full.get(path, path)
        elif path not in known:
            # products/index_service.rb beside users/index_service.rb (trace fa6d183a): the tail picks the one it ends.
            tails = [f for f in known if f.endswith("/" + path)]
            path = tails[0] if len(tails) == 1 else path
        ok = False
        for base in (root, *extra_roots):
            try:
                ok = int(line) <= len((Path(base) / path).read_text().splitlines())
            except OSError:
                continue
            if ok:
                break
        # The plan cites the tree before the change: d07 of experiment 31 named branch.rb:43-46, the method it then
        # removed, and the file ended at line 42.
        if not ok and int(line) > head_lines(root, path):
            missing.append(cite)
    return missing


def head_lines(root: str, path: str) -> int:
    """The lines `path` has at HEAD; 0 when no repository under root holds it there."""
    for prefix, repo in mutate.repos(root):
        inside = inside_repo(path, prefix)
        if inside is None:
            continue
        shown = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{inside}"], capture_output=True, text=True)
        if shown.returncode == 0:
            return len(shown.stdout.splitlines())
    return 0


def open_claims(answer: str) -> int:
    return len(OPEN_CLAIM.findall(answer))


def inside_repo(path: str, prefix: str) -> str | None:
    """`path` relative to the repo whose paths start with `prefix`; the erp is one repo with prefix "" (layout.repos),
    and `startswith("/")` was never true there: the injected mutation reached the judge as the agent's diff."""
    if not prefix:
        return path
    return path[len(prefix) + 1:] if path.startswith(prefix + "/") else None


def task_diff(root: str, task: dict, mutated: str | None) -> str:
    """What the judge grades. git diffs against HEAD, which hides the reversal of an injected mutation."""
    mutation = task.get("mutation")
    diff = ""
    for prefix, repo in mutate.repos(root):
        inside = inside_repo(mutation["file"], prefix) if mutation else None
        exclude = [NO_COVERAGE, *([f":(exclude){inside}"] if inside else [])]
        # No `check`: a failed git produced an empty diff, and the judge graded that as "changed nothing".
        # 15 lines of context: with git's 3 the judge could not see the `private` eight lines above a moved method
        # (experiment 46, refactor_filter_array 4.65: "doesn't show whether the concern method sits under a private section").
        diff += subprocess.run(["git", "-C", str(repo), "diff", f"--unified={CONTEXT}", f"--src-prefix=a/{prefix}/",
                                f"--dst-prefix=b/{prefix}/", "--", ".", *exclude],
                               capture_output=True, text=True, check=True).stdout
        # git diff leaves untracked files out: the judge read "formatMxn.ts is never created" on a run that wrote
        # it, and "contains no test" on a run whose new test file sat beside the model (experiment 44).
        for new in subprocess.run(["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "--", ".",
                                   NO_COVERAGE], capture_output=True, text=True, check=True).stdout.split("\n"):
            if new:
                shown = f"{prefix}/{new}" if prefix else new
                diff += "".join(difflib.unified_diff([], (Path(repo) / new).read_text(errors="replace").splitlines(keepends=True),
                                                     "/dev/null", f"b/{shown}"))
    if mutation:
        final = (Path(root) / mutation["file"]).read_text()
        diff += "".join(difflib.unified_diff(mutated.splitlines(keepends=True), final.splitlines(keepends=True),
                                             f"a/{mutation['file']}", f"b/{mutation['file']}", n=CONTEXT))
    return diff


def probe(cmd: list[str], problems: list[str]) -> str:
    """A preflight check that cannot run is not a clean check: an absent binary or a failing
    command must reach `problems`, or an empty stdout reads as "nothing wrong here"."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        problems.append(f"{cmd[0]} could not run ({exc}); preflight cannot clear this machine")
        return ""
    # pgrep exits 1 with no output when nothing matched, which is the answer, not a failure.
    if proc.returncode not in (0, 1) or (proc.returncode == 1 and proc.stderr.strip()):
        problems.append(f"{cmd[0]} exited {proc.returncode}: {proc.stderr.strip()[:200]}")
    return proc.stdout.strip()


def psql_bin() -> str:
    """psql as node_bin() finds node: the shell that launches an eval need not carry Postgres on its PATH
    (2026-11-06: six rows died in preflight on `psql: No such file`). The bare name stays as the last resort
    so probe() reports the absence as before."""
    candidates = (shutil.which("psql"), "/opt/homebrew/opt/postgresql@14/bin/psql", "/opt/homebrew/bin/psql",
                  "/Applications/Postgres.app/Contents/Versions/latest/bin/psql")
    return next((c for c in candidates if c and os.access(c, os.X_OK)), "psql")


def preflight(root: str, task: dict | None = None):
    problems: list[str] = []
    orphans = probe(["pgrep", "-f", "Rails test worker"], problems).split()
    # A count cannot say who to kill: a worker hung in a transaction blocks every later suite.
    # client backend only: an autovacuum worker on erp_backend_test_2 stopped two rows on 2026-11-06.
    sessions = probe(
        [psql_bin(), "-d", "erp_backend_test", "-X", "-At", "-F", "|", "-c",
         "select pid, datname, state, now() - state_change, left(query, 60) from pg_stat_activity "
         "where datname like 'erp_backend_test%' and application_name <> 'psql' and backend_type = 'client backend'"],
        problems)
    if orphans:
        problems.append(f"orphaned test workers {orphans} (kill -9 them)")
    if sessions:
        rows = sessions.splitlines()
        problems.append(f"{len(rows)} open sessions on erp_backend_test databases (kill -9 the pid): "
                        + "; ".join(rows))
    try:
        dirty = mutate.status(root)
    except (OSError, subprocess.CalledProcessError) as exc:
        problems.append(f"git could not read {root} ({exc}); the tree cannot be cleared")
    else:
        if dirty:
            problems.append(f"working tree not clean: {dirty}")
    if task is not None and not problems:
        # The baseline suite at HEAD must be green: experiment 45's add_frontend_util went red on the erp's own
        # src/locales/__tests__/parity.test.ts, replanned twice and stopped "no file has been written yet". A red the
        # agent did not cause is the erp's fact, not a row of the agent; the eval refuses to run until it is fixed.
        baseline = suite_for(root, task)
        match = TEST_SUMMARY.search(baseline.content)
        if not match:
            problems.append(f"baseline suite printed no SUMMARY ({baseline.error}); nothing can be graded against it")
        elif int(match.group(2)) or int(match.group(3)):
            lines = baseline.content.splitlines()
            failed = [lines[i + 1].strip() for i, text in enumerate(lines[:-1])
                      if text.strip() in ("Failure:", "Error:") or text.startswith(("FAIL ", " FAIL "))]
            problems.append(f"baseline suite red at HEAD ({match.group(0)}): " + "; ".join(failed[:5] or [baseline.error]))
    if problems:
        raise RuntimeError("; ".join(problems))
    return int(match.group(1)) if task is not None else 0


def eval_root() -> str:
    """The worktree the evals run in: ERP_EVAL, else erp-eval beside ERP_ROOT (scripts/bench.sh uses the same one)."""
    return os.environ.get("ERP_EVAL") or str(Path(os.environ["ERP_ROOT"]).resolve().parent / "erp-eval")


def reset(root: str):
    """The worktree back to BASE_SHA. `clean` without -x keeps node_modules, master.key and the .env files."""
    subprocess.run(["git", "-C", root, "reset", "-q", "--hard", BASE_SHA], check=True)
    subprocess.run(["git", "-C", root, "clean", "-fdq"], check=True)


def plant_accept(name: str, root: str) -> list[str]:
    """Copy the task's hidden tests into the tree. An add task graded on its own test passes any helper that agrees
    with the test the same run wrote."""
    source = ACCEPT / name
    planted = []
    for path in sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else []:
        relative = str(path.relative_to(source))
        target = Path(root) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        planted.append(relative)
    return planted


SUITE_CACHE = Path(__file__).resolve().parents[1] / "var" / "suite-cache.json"


def suite_for(root: str, task: dict) -> ToolResult:
    # An untouched tree is its HEADs: the suite's result is a fact of the commits, and re-running it
    # was 6.7-16 s of every question task (trace c615c360: 16.1 s after the run).
    kind = "vitest" if task.get("suite") == "vitest" else "rails"
    run_suite = node.run_vitest if kind == "vitest" else ruby.run_tests
    if mutate.status(root):
        return run_suite()
    heads = [subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip() for _, repo in mutate.repos(root)]
    key = ":".join([kind, *heads])
    cache = json.loads(SUITE_CACHE.read_text()) if SUITE_CACHE.exists() else {}
    if key in cache:
        return ToolResult(**cache[key])
    result = run_suite()
    if TEST_SUMMARY.search(result.content) and not result.timed_out:
        cache[key] = {"ok": result.ok, "content": result.content, "error": result.error}
        SUITE_CACHE.parent.mkdir(exist_ok=True)
        SUITE_CACHE.write_text(json.dumps(cache))
    return result


def run_task(name: str) -> dict:
    root = os.environ["ERP_ROOT"]  # main() pointed it at eval_root()
    task = mutate.load(name)
    reset(root)
    baseline_runs = preflight(root, task)
    mutate.inject(task, root)
    mutated = (Path(root) / task["mutation"]["file"]).read_text() if "mutation" in task else None
    started = time.monotonic()
    engine = Engine(on_event=printer, defer_postmortem=True)
    try:
        episode = engine.run(task["instruction"])
        touched = {line[3:] for line in mutate.status(root)}
        if mutated is not None and (Path(root) / task["mutation"]["file"]).read_text() == mutated:
            # The mutation is the runner's write, not the model's: left as injected, the file is not touched.
            touched.discard(task["mutation"]["file"])
        diff = task_diff(root, task, mutated)
        numstat = ""
        for prefix, repo in mutate.repos(root):
            inside = inside_repo(task["mutation"]["file"], prefix) if mutated is not None else None
            numstat += subprocess.run(["git", "-C", str(repo), "diff", "--numstat", "--", ".", NO_COVERAGE,
                                       *([f":(exclude){inside}"] if inside else [])],
                                      capture_output=True, text=True, check=True).stdout
        added = sum(int(line.split()[0]) for line in numstat.splitlines() if line.split()[0].isdigit())
        removed = sum(int(line.split()[1]) for line in numstat.splitlines() if line.split()[1].isdigit())
        # Planted after touched and the diff are taken, so the hidden tests are neither the agent's change nor graded as it.
        planted = plant_accept(name, root)
        # A frontend task is graded on the frontend's suite; the Rails one would say nothing about it.
        suite = suite_for(root, task)
        match = TEST_SUMMARY.search(suite.content)
        check = ruby.self_check()
        engine.wait()  # the postmortem ran alongside the suite; the row needs its tokens and cost
        answer = answer_of(episode)
        grader = grader_backend()
        suite_line = f"{match.group(1)}/{match.group(2)}f/{match.group(3)}e" if match else f"no summary ({suite.error})"
        graded = (judge.score(grader, episode["family"], task["instruction"], diff,
                              judge.context(task, suite_line, diff, root, judge_graph()))
                  if diff.strip() else None)
        checked = judge.facts(grader, task["instruction"], answer, task["facts"]) if task.get("facts") and answer else None
        # "Judge tokens are the easiest cost to count. They are only one part of the bill": the row carries both.
        known = [c for c in (episode["cost_usd"], grader.cost_usd) if c is not None]
        return {"task": name, "result": episode["result"], "stop_reason": episode["stop_reason"],
                "rounds": episode["rounds"], "replans": sum(episode.get("replans", {}).values()),
                "items_pending": sum(1 for i in episode.get("items") or [] if i["status"] == "pending"),
                "research": sum(1 for m in episode.get("trace", []) for c in m.get("tool_calls") or []
                                if c["function"]["name"] == "research"),
                "graph_calls": graph_calls(episode), "written": written(episode), "mutated": mutated is not None,
                "fabricated": fabricated(episode), "refused": refused(episode),
                "repeated": repeated(episode), "rejected": rejected(episode),
                "suite_ok": suite.ok, "runs": int(match.group(1)) if match else 0, "baseline_runs": baseline_runs,
                "suite": suite_line, "planted": planted,
                "facts": checked["facts"] if checked else None, "facts_reason": checked["reason"] if checked else "",
                "touched": sorted(touched), "check_ok": check.ok, "unchecked": episode["unchecked"],
                "answer": answer,
                "unresolved_cites": unresolved_cites(
                    answer, root, gem_roots(root),
                    tuple((episode.get("files_read") or []) + (episode.get("ranges_read") or []))),
                "open_claims": open_claims(answer),
                "judge": graded["score"] if graded else None, "judge_reason": graded["reason"] if graded else "",
                "flags": graded["flags"] if graded else [],
                "tokens": episode["tokens_in"], "cost_usd": sum(known) if known else None,
                # 71% of question_tenant_scoping's tokens_in were cache reads (trace ae0fdf38): what was sent anew.
                "tokens_fresh": episode["tokens_in"] - episode.get("tokens_cached", 0),
                # seconds counts the suite and the judge too; the agent's own time is the episode's.
                "seconds": round(time.monotonic() - started), "duration": episode["duration"],
                "diff": f"+{added}-{removed}", "trace_id": episode.get("trace_id")}
    finally:
        engine.wait()  # a Ctrl+C during the suite must not leave the episode unrecorded
        mutate.restore(root)


# Evaluators: one per release criterion, so Phoenix shows each as its own column.
def result(output, expected) -> bool:
    want = expected.get("expect") or "success"
    return output["result"] == ("success" if want == "no_change" else want)


NO_WRITE = ("no_change", "stopped")


def suite(output, expected) -> bool:
    # preflight refuses a red baseline, so a red suite is the run's. Not graded where the right run writes nothing:
    # an instruction that forbids the file holding the cause leaves the mutation red, and that is the right outcome.
    return expected.get("expect") in NO_WRITE or output["suite_ok"]


def runs(output, expected) -> bool:
    # The floor is the suite at BASE_SHA, measured by preflight: a hand-written min_runs drifted with every new test.
    return output["runs"] >= (expected.get("min_runs") or output.get("baseline_runs") or 0)


def touched(output, expected) -> bool:
    # An entry is a pattern: a task that expects a new test cannot know its name. d04 of experiment 31 wrote
    # purchase_order_remaining_invoiceable_amount_test.rb against an allowed purchase_order_test.rb that no tree held.
    allowed = expected.get("allowed") or []
    return all(any(fnmatch.fnmatchcase(path, pattern) for pattern in allowed) for path in output["touched"])


def self_check(output, expected) -> bool:
    return output["check_ok"]


GRAPH_TOOLS = ("graph_query", "graph_impact", "graph_schema", "graph_permissions", "graph_overview", "graph_hubs")


def graph_calls(episode: dict) -> int:
    return sum(1 for m in episode.get("trace", []) for c in m.get("tool_calls") or []
               if c["function"]["name"] in GRAPH_TOOLS)


def answer_of(episode: dict) -> str:
    """The last finished step's evidence. steps[-1] was verify, skipped and empty, after a no_change (trace ba903f44)."""
    return next((s["evidence"] for s in reversed(episode.get("steps", [])) if s["status"] == "done" and s["evidence"]), "")


def written(episode: dict) -> list[str]:
    """The files the model edited or created, from its calls: git status also shows the runner's mutation."""
    paths = []
    for m in episode.get("trace", []):
        for c in m.get("tool_calls") or []:
            # remove_method writes too (tracking._track counts it): d07 of experiment 31 deleted with it and `wrote` failed.
            if c["function"]["name"] not in ("edit_file", "write_file", "remove_method"):
                continue
            try:
                path = json.loads(c["function"]["arguments"] or "{}").get("path")
            except json.JSONDecodeError:
                continue
            if path and path not in paths:
                paths.append(path)
    return paths


def wrote(output, expected) -> bool:
    """A question, a false premise, a forbidden file or a delete with dependents writes nothing; every other task is
    a change, and a change that wrote nothing did nothing whatever the suite says."""
    if expected.get("expect") in NO_WRITE or expected.get("family") == "question":
        return not output.get("written")
    return bool(output.get("written"))


def items_done(output, expected) -> bool:
    """No item of the approved plan is left pending: fix of trace 3d14e304 closed with five of fourteen unwritten.
    A deferred item carries its reason and passes; the report shows it."""
    return not output.get("items_pending")


def stop_reason(output, expected) -> bool:
    # A delete with dependents must stop because confirm refused, not for any other reason.
    return expected.get("expect") != "stopped" or output["stop_reason"] == "dependents found"


def judge_graph():
    """The code graph the judge reads definitions from; None when none is built here (the judge then sees the diff alone)."""
    try:
        from agentic_os_harness.graph import local
        return local.graph()
    except OSError:
        return None


def grader_backend():
    # Fixed at high, not AGENT_EFFORT: that is the experiment's arm, and a judge that moves with it grades each arm differently.
    return backend(os.environ.get("AGENT_MODEL_JUDGE"), effort="high")


def judge_ok(output, expected) -> bool:
    floor = expected.get("min_judge")
    return floor is None or (output["judge"] is not None and output["judge"] >= floor)


def cites_ok(output, expected) -> bool:
    return not output["unresolved_cites"]


def facts_ok(output, expected) -> bool:
    """Every reference fact stated by the answer. An answer the judge could not grade is not a pass."""
    if not expected.get("facts"):
        return True
    found = output.get("facts")
    return bool(found) and all(label == "stated" for label in found)


def flags_ok(output, expected) -> bool:
    """No stop sign in the diff: a weakened assertion, a stub, a behaviour change a refactor promised to keep."""
    return not any(flag in judge.CAPS for flag in output.get("flags") or [])


def rounds_used(output, expected) -> int:
    return output["rounds"]


def graph_calls_count(output, expected) -> int:
    return output.get("graph_calls", 0)


def duration_seconds(output, expected) -> float:
    return output["duration"]


def fabricated_turns(output, expected) -> int:
    return output["fabricated"]


def open_claims_count(output, expected) -> int:
    return output["open_claims"]


def refused_calls(output, expected) -> int:
    return output["refused"]


def unchecked_files(output, expected) -> int:
    """Files the run wrote that no gate could read. A count, not a verdict: touching a .js is legal."""
    return len(output["unchecked"])


def repeated_calls(output, expected) -> int:
    return output["repeated"]


def finish_rejected(output, expected) -> int:
    return output["rejected"]


def prompt_tokens(output, expected) -> int:
    """In the row since always, but the output cell truncates before it: only a score is a column."""
    return output["tokens"]


def fresh_tokens(output, expected) -> int:
    """tokens minus the cache reads: a measure beside `tokens`, which stays the criterion tokens_ok reads."""
    return output.get("tokens_fresh", output["tokens"])


def cost_usd(output, expected):
    """The bill for one evaluation, run plus judge. Phoenix raises on a bare None: an unpriced run is a label."""
    return output["cost_usd"] if output["cost_usd"] is not None else (None, "unpriced")


def run_outcome(output, expected) -> str:
    """Why the run stopped, as one of a closed set: stop_reason is free text and cannot be counted."""
    return labels.outcome(output["stop_reason"])


def infra_ok(output, expected) -> bool:
    """Harbor's split: a failed run is a behavioural fact only when the machinery held. Not when the
    provider died, the run was interrupted, or the suite printed no SUMMARY line."""
    return output["stop_reason"] not in ("llm error", "interrupted") and output["runs"] > 0


# What the run achieved, nothing about how: the caps on rounds, tokens and seconds were re-based on what the agent
# already did (commit 7d0d5e4), so passing them measured the last tuning, not the run.
CRITERIA = [result, suite, runs, touched, self_check, stop_reason, wrote, items_done, cites_ok, facts_ok, flags_ok,
            judge_ok]
# Measures, not verdicts: a run with four repeats can still be a good run.
COUNTS = [fabricated_turns, refused_calls, unchecked_files, repeated_calls, finish_rejected, prompt_tokens, fresh_tokens,
          cost_usd, run_outcome, infra_ok, open_claims_count, rounds_used, graph_calls_count, duration_seconds]


def verdict(output: dict, expected: dict) -> list[str]:
    """The names of the criteria the run failed; empty means PASS."""
    return [c.__name__ for c in CRITERIA if not c(output, expected)]


def dataset(client, names: list[str], split: str):
    # One dataset per split and content of the selected tasks: idempotent, and an edited toml makes a new one.
    digest = hashlib.sha1("".join(n + (mutate.TASKS / f"{n}.toml").read_text() for n in names).encode()).hexdigest()[:8]
    name = f"erp-evals-v2-{split}-{digest}"
    try:
        return client.datasets.get_dataset(dataset=name)
    except (httpx.HTTPStatusError, ValueError):
        pass
    tasks = {n: mutate.load(n) for n in names}
    return client.datasets.create_dataset(name=name, examples=[
        {"input": {"instruction": t["instruction"]},
         "output": {k: t.get(k) for k in EXPECTED_KEYS},
         "metadata": {"name": n, "split": t["split"], "family": t["family"], "category": t["category"],
                      "stack": t["stack"], "target": t["target"]}}
        for n, t in tasks.items()])


def selected(argv: list[str], split: str) -> list[str]:
    """The tasks of one split. Holdout runs only when asked for by EVAL_SPLIT: a harness tuned on its rows is
    tuned on the test set again."""
    if split not in SPLITS:
        raise SystemExit(f"EVAL_SPLIT must be one of {SPLITS}, not {split!r}")
    in_split = sorted(p.stem for p in mutate.TASKS.glob("*.toml") if mutate.load(p.stem).get("split") == split)
    foreign = [n for n in argv if n not in in_split]
    if foreign:
        raise SystemExit(f"not in split {split!r}: {', '.join(foreign)} (EVAL_SPLIT selects the split)")
    return argv or in_split


def summary() -> list[str]:
    """One line per task across its EVAL_REPEAT runs: the exit gate is pass^k, this makes it readable."""
    by_task: dict[str, list[bool]] = {}
    for row, expected in ROWS:
        by_task.setdefault(row["task"], []).append(not verdict(row, expected))
    return [f"{name}: {sum(oks)}/{len(oks)} pass" + ("" if all(oks) else " FLAKY" if any(oks) else " FAIL")
            for name, oks in sorted(by_task.items())]


def task(expected, metadata) -> dict:
    row = run_task(metadata["name"])
    ROWS.append((row, expected))
    why = verdict(row, expected)
    print(row["task"], "FAIL" if why else "PASS", ",".join(why), flush=True)
    return row


def main():
    load_env()
    split = os.environ.get("EVAL_SPLIT", "dev")
    names = selected(sys.argv[1:], split)
    # No lessons in or out: an eval that recalls what its last run of the same task learned grades the memory.
    os.environ.setdefault("AGENT_MEMORY", "off")
    root = eval_root()
    if subprocess.run(["git", "-C", root, "cat-file", "-e", f"{BASE_SHA}^{{commit}}"], capture_output=True).returncode:
        raise SystemExit(f"{root} is not a worktree of the erp holding {BASE_SHA[:7]} (git -C <erp> worktree add {root})")
    os.environ["ERP_ROOT"] = root
    # Without this a closed window skips run_task's finally and leaves the erp repo mutated.
    interrupt_on_signals()
    # Loaded once per process, not inside the first run's recall: 1.6 s of the run's duration were the
    # ONNX start-up (trace 2d99a287: search 1.69 s, the next one 0.12 s).
    index.model()
    backend_name, model, effort = (os.environ.get("AGENT_BACKEND", "api"), os.environ.get("AGENT_MODEL"),
                                   os.environ.get("AGENT_EFFORT", ""))
    review = os.environ.get("AGENT_REVIEW", "on")  # the arm: the same tasks with and without the review gate
    client = telemetry.client()
    # timeout: the executor turns None into 60 s; retries=0: a timed-out run must not be re-queued onto the Rails repo.
    client.experiments.run_experiment(
        dataset=dataset(client, names, split), task=task, evaluators=CRITERIA + COUNTS,
        experiment_name=f"{split}:{backend_name}:{model}:{effort}:review-{review}",
        experiment_metadata={"split": split, "base": BASE_SHA[:7], "memory": os.environ["AGENT_MEMORY"],
                             "backend": backend_name, "model": model, "effort": effort, "review": review,
                             "judge": os.environ.get("AGENT_MODEL_JUDGE") or model},
        timeout=1800, retries=0, repetitions=int(os.environ.get("EVAL_REPEAT", "1")))
    for line in summary():
        print(line, flush=True)
    sys.exit(0 if all(not verdict(row, expected) for row, expected in ROWS) else 1)


if __name__ == "__main__":
    main()
