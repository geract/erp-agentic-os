#!/usr/bin/env python3
"""The three grades of an eval experiment, on the bench's rubric (score_run.py): speed and cost per task, each as its
worst task; quality as the lower of the pass rate and twice the judge's mean. A task that ended without a row is 0 on all
three: experiment 31 lost three that way and its averages hid them.

    uv run python scripts/score_experiment.py 31
"""
import base64
import os
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import httpx
    from agentic_os_harness.cli import load_env
    from evals.run import verdict
    from score_run import TARGET, cost_grade, speed_grade
    load_env()
    given = sys.argv[1]
    experiment = base64.b64encode(f"Experiment:{given}".encode()).decode() if given.isdigit() else given
    rows = httpx.get(f"{os.environ['PHOENIX_COLLECTOR_ENDPOINT']}/v1/experiments/{experiment}/json", timeout=60).json()
    speeds, costs, judged, passed = [], [], [], 0
    for row in sorted(rows, key=lambda r: (r.get("output") or {}).get("task", "~")):
        out = row.get("output")
        if not out:
            speeds.append(0.0)
            costs.append(0.0)
            print(f"{row['input']['instruction'][:28]!r:32} no row: {row.get('error')}")
            continue
        why = verdict(out, row["reference_output"])
        passed += not why
        speeds.append(speed_grade(out["duration"]))
        costs.append(cost_grade(out["cost_usd"]) if out["cost_usd"] is not None else 0.0)
        if out["judge"] is not None:
            judged.append(out["judge"])
        print(f"{out['task'][:32]:32} {'PASS' if not why else 'FAIL ' + ','.join(why):22} {out['duration']:6.1f}s "
              f"speed {speeds[-1]:5.2f}  ${out['cost_usd'] or 0:.3f} tokens {costs[-1]:5.2f}  judge {out['judge']}")
    rate = 10 * passed / len(rows)
    grades = {"quality": round(min(rate, 2 * mean(judged)) if judged else rate, 2), "speed": min(speeds), "tokens": min(costs)}
    print(f"pass {passed}/{len(rows)}" + (f" · judge mean {mean(judged):.2f} (n={len(judged)})" if judged else ""))
    print(f"speed mean {mean(speeds):.2f} · tokens mean {mean(costs):.2f} (the grade is the worst task)")
    print(grades)
    ok = all(grade >= TARGET for grade in grades.values())
    print("PASS" if ok else f"BELOW {TARGET}")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
