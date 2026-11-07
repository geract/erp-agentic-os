import difflib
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
EXPECTED_KEYS = ("allowed", "min_runs", "expect", "must_cite", "min_judge", "max_rounds", "max_tokens", "max_seconds",
                 "max_open", "min_graph_calls")
# What an answer says it did not do (trace 197e8e62 carried four, one of them the gap its recalled lesson named).
OPEN_CLAIM = re.compile(r"\bI (?:did not|never|have not|could not)\b|\bnot verified\b", re.I)
# The erp API tracks 33 files under coverage/ that every `rails test` rewrites (mutate.status skips them
# too): without this the judge graded api/coverage/.resultset.json as the agent's diff (trace 7a10ff92).
NO_COVERAGE = ":(exclude)coverage"
ROWS: list[tuple[dict, dict]] = []


def fabricated(episode: dict) -> int:
    """Turns where the model wrote a tool result itself, plus finish_steps that described writes never made."""
    trace = episode.get("trace", [])
    invented = sum(1 for m in trace if m["role"] == "assistant" and RESULT_BLOCK.search(m.get("content") or ""))
    narrated = sum(1 for m in trace if m["role"] == "tool" and "no file has been written yet" in (m.get("content") or ""))
    return invented + narrated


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


def unresolved_cites(answer: str, root: str, extra_roots: tuple[str, ...] = ()) -> list[str]:
    """The file:line cites of an answer that name no line of the tree. must_cite only checks that one path
    is mentioned; the other 24 cites of trace 197e8e62 were never checked. An answer cites a file in full
    once and then by basename (tenant_scoped.rb:5): a bare name resolves through the full path cited before it.
    extra_roots are the gem directories research cites from (trace d0b06830: activerecord-8.1.4/lib/...:57)."""
    full: dict[str, str] = {}
    missing = []
    for cite in PATH_LINE.findall(answer):
        path, line = cite.rsplit(":", 1)
        if "/" in path:
            full.setdefault(Path(path).name, path)
        else:
            path = full.get(path, path)
        ok = False
        for base in (root, *extra_roots):
            try:
                ok = int(line) <= len((Path(base) / path).read_text().splitlines())
            except OSError:
                continue
            if ok:
                break
        if not ok:
            missing.append(cite)
    return missing


def open_claims(answer: str) -> int:
    return len(OPEN_CLAIM.findall(answer))


def task_diff(root: str, task: dict, mutated: str | None) -> str:
    """What the judge grades. git diffs against HEAD, which hides the reversal of an injected mutation."""
    mutation = task.get("mutation")
    diff = ""
    for prefix, repo in mutate.repos(root):
        inside = mutation["file"][len(prefix) + 1:] if mutation and mutation["file"].startswith(prefix + "/") else None
        exclude = [NO_COVERAGE, *([f":(exclude){inside}"] if inside else [])]
        # No `check`: a failed git produced an empty diff, and the judge graded that as "changed nothing".
        diff += subprocess.run(["git", "-C", str(repo), "diff", f"--src-prefix=a/{prefix}/", f"--dst-prefix=b/{prefix}/",
                                "--", ".", *exclude], capture_output=True, text=True, check=True).stdout
    if mutation:
        final = (Path(root) / mutation["file"]).read_text()
        diff += "".join(difflib.unified_diff(mutated.splitlines(keepends=True), final.splitlines(keepends=True),
                                             f"a/{mutation['file']}", f"b/{mutation['file']}"))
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


def preflight(root: str):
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
    if problems:
        raise RuntimeError("; ".join(problems))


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
    root = os.environ["ERP_ROOT"]
    task = mutate.load(name)
    preflight(root)
    mutate.inject(task, root)
    mutated = (Path(root) / task["mutation"]["file"]).read_text() if "mutation" in task else None
    started = time.monotonic()
    engine = Engine(on_event=printer, defer_postmortem=True)
    try:
        episode = engine.run(task["instruction"])
        # A frontend task is graded on the frontend's suite; the Rails one would say nothing about it.
        suite = suite_for(root, task)
        match = TEST_SUMMARY.search(suite.content)
        touched = {line[3:] for line in mutate.status(root)}
        if mutated is not None and (Path(root) / task["mutation"]["file"]).read_text() == mutated:
            # The mutation is the runner's write, not the model's: left as injected, the file is not touched.
            touched.discard(task["mutation"]["file"])
        diff = task_diff(root, task, mutated)
        numstat = "".join(subprocess.run(["git", "-C", str(repo), "diff", "--numstat", "--", ".", NO_COVERAGE],
                                         capture_output=True, text=True, check=True).stdout
                          for _, repo in mutate.repos(root))
        added = sum(int(l.split()[0]) for l in numstat.splitlines() if l.split()[0].isdigit())
        removed = sum(int(l.split()[1]) for l in numstat.splitlines() if l.split()[1].isdigit())
        check = ruby.self_check()
        engine.wait()  # the postmortem ran alongside the suite; the row needs its tokens and cost
        answer = answer_of(episode)
        grader = backend()
        graded = judge.score(grader, episode["family"], task["instruction"], diff) if diff.strip() else None
        # "Judge tokens are the easiest cost to count. They are only one part of the bill": the row carries both.
        known = [c for c in (episode["cost_usd"], grader.cost_usd) if c is not None]
        return {"task": name, "result": episode["result"], "stop_reason": episode["stop_reason"],
                "rounds": episode["rounds"], "replans": sum(episode.get("replans", {}).values()),
                "research": sum(1 for m in episode.get("trace", []) for c in m.get("tool_calls") or []
                                if c["function"]["name"] == "research"),
                "graph_calls": graph_calls(episode), "written": written(episode), "mutated": mutated is not None,
                "fabricated": fabricated(episode), "refused": refused(episode),
                "repeated": repeated(episode), "rejected": rejected(episode),
                "suite_ok": suite.ok, "runs": int(match.group(1)) if match else 0,
                "suite": f"{match.group(1)}/{match.group(2)}f/{match.group(3)}e" if match else f"no summary ({suite.error})",
                "touched": sorted(touched), "check_ok": check.ok, "unchecked": episode["unchecked"],
                "answer": answer, "unresolved_cites": unresolved_cites(answer, root, gem_roots(root)),
                "open_claims": open_claims(answer),
                "judge": graded["score"] if graded else None, "judge_reason": graded["reason"] if graded else "",
                "flags": graded["flags"] if graded else [],
                "tokens": episode["tokens_in"], "cost_usd": sum(known) if known else None,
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


def suite(output, expected) -> bool:
    # A run that wrote nothing cannot have reddened the suite: the erp suite's 47 baseline errors
    # (2026-10-28) are the ERP's own fact, kept visible in the row's suite string.
    return output["suite_ok"] or (not output["touched"] and output["runs"] > 0)


def runs(output, expected) -> bool:
    # The same floor verify applies (loop.py _accept_finish): the erp suite's run count, from .env.
    return output["runs"] >= (expected.get("min_runs") or int(os.environ.get("AGENT_BASELINE_RUNS", "0")))


def touched(output, expected) -> bool:
    return set(output["touched"]) <= set(expected.get("allowed") or [])


def self_check(output, expected) -> bool:
    return output["check_ok"]


def rounds(output, expected) -> bool:
    return output["rounds"] <= (expected.get("max_rounds") or 32)


def must_cite(output, expected) -> bool:
    return all(c in output["answer"] for c in expected.get("must_cite") or [])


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
            if c["function"]["name"] not in ("edit_file", "write_file"):
                continue
            try:
                path = json.loads(c["function"]["arguments"] or "{}").get("path")
            except json.JSONDecodeError:
                continue
            if path and path not in paths:
                paths.append(path)
    return paths


def wrote(output, expected) -> bool:
    """expect = "no_change": the right run writes nothing (a false premise, a forbidden file). Otherwise a task
    that injected a mutation needs a write: with the injected file no longer counted as touched, `suite`
    alone would pass a run that did nothing."""
    if expected.get("expect") == "no_change":
        return not output.get("written")
    return not output.get("mutated") or bool(output.get("written"))


def graph_used(output, expected) -> bool:
    """The code graph was consulted at least min_graph_calls times. 18 episodes before 2026-11-04 made 393
    tool calls and 11 to the graph; without a criterion the next cost cut erases it again."""
    # .get: rows recorded before the column existed (and the tests' hand-made rows) carry no count.
    return output.get("graph_calls", 0) >= (expected.get("min_graph_calls") or 0)


def stop_reason(output, expected) -> bool:
    # A delete with dependents must stop because confirm refused, not for any other reason.
    return expected.get("expect") != "stopped" or output["stop_reason"] == "dependents found"


def judge_ok(output, expected) -> bool:
    floor = expected.get("min_judge")
    return floor is None or (output["judge"] is not None and output["judge"] >= floor)


def tokens_ok(output, expected) -> bool:
    cap = expected.get("max_tokens")
    return cap is None or output["tokens"] <= cap


def fast(output, expected) -> bool:
    cap = expected.get("max_seconds")
    return cap is None or output["duration"] <= cap


def cites_ok(output, expected) -> bool:
    return not output["unresolved_cites"]


def closed(output, expected) -> bool:
    cap = expected.get("max_open")
    return cap is None or output["open_claims"] <= cap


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


CRITERIA = [result, suite, runs, touched, self_check, rounds, must_cite, stop_reason, judge_ok, tokens_ok, fast,
            cites_ok, closed, graph_used, wrote]
# Measures, not verdicts: a run with four repeats can still be a good run.
COUNTS = [fabricated_turns, refused_calls, unchecked_files, repeated_calls, finish_rejected, prompt_tokens, cost_usd,
          run_outcome, infra_ok, open_claims_count]


def verdict(output: dict, expected: dict) -> list[str]:
    """The names of the criteria the run failed; empty means PASS."""
    return [c.__name__ for c in CRITERIA if not c(output, expected)]


def dataset(client, names: list[str]):
    # One dataset per content of the selected tasks: idempotent, and an edited toml makes a new one.
    digest = hashlib.sha1("".join(n + (mutate.TASKS / f"{n}.toml").read_text() for n in names).encode()).hexdigest()[:8]
    name = f"erp-tasks-{digest}"
    try:
        return client.datasets.get_dataset(dataset=name)
    except (httpx.HTTPStatusError, ValueError):
        pass
    tasks = {n: mutate.load(n) for n in names}
    return client.datasets.create_dataset(name=name, examples=[
        {"input": {"instruction": t["instruction"]},
         "output": {k: t.get(k) for k in EXPECTED_KEYS},
         "metadata": {"name": n, "category": t.get("category", ""), "source": t.get("source", "")}}
        for n, t in tasks.items()])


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
    # Without this a closed window skips run_task's finally and leaves the erp repo mutated.
    interrupt_on_signals()
    # Loaded once per process, not inside the first run's recall: 1.6 s of the run's duration were the
    # ONNX start-up (trace 2d99a287: search 1.69 s, the next one 0.12 s).
    index.model()
    names = sys.argv[1:] or sorted(p.stem for p in mutate.TASKS.glob("*.toml"))
    backend_name, model, effort = (os.environ.get("AGENT_BACKEND", "api"), os.environ.get("AGENT_MODEL"),
                                   os.environ.get("AGENT_EFFORT", ""))
    review = os.environ.get("AGENT_REVIEW", "on")  # the arm: the same tasks with and without the review gate
    client = telemetry.client()
    # timeout: the executor turns None into 60 s; retries=0: a timed-out run must not be re-queued onto the Rails repo.
    client.experiments.run_experiment(
        dataset=dataset(client, names), task=task, evaluators=CRITERIA + COUNTS,
        experiment_name=f"{backend_name}:{model}:{effort}:review-{review}",
        experiment_metadata={"backend": backend_name, "model": model, "effort": effort, "review": review},
        timeout=1800, retries=0, repetitions=int(os.environ.get("EVAL_REPEAT", "1")))
    for line in summary():
        print(line, flush=True)
    sys.exit(0 if all(not verdict(row, expected) for row, expected in ROWS) else 1)


if __name__ == "__main__":
    main()
