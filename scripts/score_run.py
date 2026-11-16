#!/usr/bin/env python3
"""The fixed rubric of the bench task: three grades from a run's logs and the tree it left, anchored on run ef572e63.

Speed and cost are linear between that run (263 s = 8, $0.64 = 7) and 10 (150 s, $0.30). Quality is 7 for a correct,
bounded, green delivery plus 3 x (criteria met / 8). The risk criteria 3 and 4 name this task's facts on purpose: they
grade the bench, and live here so that nothing about the task reaches the harness.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGET = 9.5
RESULT = re.compile(r"^result: (\w+) \(.*\) after (\d+) rounds, ([\d.]+)s, tokens (\d+) new \+ (\d+) cached, out (\d+), \$([\d.]+)", re.M)
READ_LINE = re.compile(r'^\[tool\] read_file ([^\s"]+) ok=True', re.M)
EVIDENCE = re.compile(r"^Evidence: (\d+) files read", re.M)
COPULAS = {"ser", "estar", "tener", "haber", "deber", "poder", "be", "is", "are", "have", "must", "should", "?", ""}
PRODUCTION_LINES = 20  # the diff that still reads as bounded: ef572e63 changed 7


def speed_grade(seconds: float) -> float:
    return 10.0 if seconds <= 150 else max(0.0, round(8 + (263 - seconds) / 56.5, 2))


def cost_grade(cost: float) -> float:
    return 10.0 if cost <= 0.30 else max(0.0, round(7 + (0.64 - cost) / (0.34 / 3), 2))


def quality_grade(met: int, bounded: bool) -> float:
    return min(5.0, round(7 + 3 * met / 8, 2)) if not bounded else round(7 + 3 * met / 8, 2)


def section(log: str, label: str) -> str:
    """The body of a report section: from its heading or `**label:**` to the next heading."""
    found = re.search(rf"(?:^##\s*\S*\s*{label}\b|\*\*{label}:\*\*)(.*?)(?=^##\s|\Z)", log, re.M | re.S)
    return found.group(1) if found else ""


def run_git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout


def criteria(plan_log: str, commit_log: str, all_logs: str, survivors: list[str]) -> dict[str, bool]:
    risks = section(plan_log, "Risks")
    understood = re.search(r"^\[note\] understood: verb: ([^;]*);", plan_log, re.M)
    verb = (understood.group(1) if understood else "").strip().lower()
    reads = set(READ_LINE.findall(all_logs))
    said = EVIDENCE.findall(commit_log)
    # What the plan said it would do, against what it tracked: one number of steps and one budget.
    steps = re.search(r"^Steps:\s+(\d+)", plan_log, re.M)
    items = re.search(r"\*\*Items:\*\* done \d+/(\d+)", plan_log)
    logged = re.search(r"budget (\d+) (?:more )?rounds", plan_log)
    printed = re.search(r"\*\*Budget:\*\* \d+ items → up to (\d+)", plan_log)
    unchecked = (re.findall(r"^⚠️ \*\*Unchecked:\*\* (.*)$", commit_log, re.M) or [""])[-1]
    return {
        "1 every executable file written is needed by a test": not survivors,
        "2 the run saw its new test red": bool(re.search(r"^\[note\] proof: \S+ red without the change", all_logs, re.M)),
        "3 the plan names cost 0 or nil": bool(re.search(r"\b(?:0|cero|nil|null|nulo|vac[ií]o|sin costo|zero)\b", risks, re.I)),
        "4 the plan names cached responses without the field": bool(
            re.search(r"cach", risks, re.I) and re.search(r"campo|field|ausen|absent|missing|antes del|before|sin el|previ", risks, re.I)),
        "5 files read matches the log": bool(said) and int(said[-1]) == len(reads),
        "6 one count of steps, one budget": bool(steps and items and logged and printed)
            and steps.group(1) == items.group(1) and logged.group(1) == printed.group(1),
        "7 Unchecked names the screen and real data": bool(
            re.search(r"screen|pantalla|browser|navegador", unchecked, re.I) and re.search(r"real", unchecked, re.I)),
        "8 Understood carries the verb of the change": verb not in COPULAS,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan_log")
    parser.add_argument("commit_log")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base", default="3d6e898")
    parser.add_argument("--no-proof", action="store_true", help="skip the reverts: the survivors are not measured")
    args = parser.parse_args()
    plan_log, commit_log = Path(args.plan_log).read_text(), Path(args.commit_log).read_text()
    all_logs = plan_log + commit_log
    final = RESULT.findall(commit_log)
    if not final:
        sys.exit(f"no result line in {args.commit_log}")
    outcome, rounds, seconds, new, cached, out, cost = final[-1]
    seconds, cost = float(seconds), float(cost)

    head = run_git(args.repo, "rev-parse", "HEAD").strip()
    commits = run_git(args.repo, "rev-list", "--count", f"{args.base}..{head}").strip()
    changed = run_git(args.repo, "diff", "--name-only", args.base, head).split()
    dirty = [line for line in run_git(args.repo, "status", "--short").splitlines() if "coverage/" not in line]
    os.environ["ERP_ROOT"] = args.repo
    from agentic_os_harness import cli, layout
    cli.load_env()
    from agentic_os_harness.engine import proof
    production = [path for path in changed if not layout.is_test(path)]
    stat = run_git(args.repo, "diff", "--numstat", args.base, head, "--", *production).splitlines() if production else []
    lines = sum(int(a) + int(d) for a, d, *_ in (row.split() for row in stat))

    survivors, checks = [], []
    if not args.no_proof:
        before = {path: proof.text_at(path, args.base) for path in changed}
        checks = proof.prove(changed, before)
        survivors = [c.path for c in checks if not c.red]

    gates_red = re.search(r"failures=[1-9]|errors=[1-9]|\bUnresolved after the replans\b", plan_log.split("[step] -> gates")[-1])
    blocking = re.search(r"\[(?:critical|bug_risk)\]", plan_log.split("[step] -> report")[-1])
    bounded = (outcome == "success" and not gates_red and not blocking and lines <= PRODUCTION_LINES
               and int(commits) >= 1 and not dirty)
    met = criteria(plan_log, commit_log, all_logs, survivors)
    grades = {"speed": speed_grade(seconds), "tokens": cost_grade(cost), "quality": quality_grade(sum(met.values()), bounded)}

    print(f"run: {outcome}, {rounds} rounds, {seconds} s, {new} new + {cached} cached, out {out}, ${cost:.2f}")
    print(f"tree: {commits} commits, {lines} production lines, {len(dirty)} dirty, bounded={bounded}")
    for check in checks:
        print(f"  revert {check.path}: {'red' if check.red else 'stays green'} - {check.said}")
    for name, passed in met.items():
        print(f"  [{'x' if passed else ' '}] {name}")
    print(json.dumps(grades))
    passed = all(grade >= TARGET for grade in grades.values())
    print("PASS" if passed else "BELOW 9.5")
    sys.exit(0 if passed else 2)


if __name__ == "__main__":
    main()
