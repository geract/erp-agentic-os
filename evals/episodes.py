"""What the recorded episodes say about the harness, counted.

evals/run.py grades one task run and evals/traces.py one trace's spans; this folds
var/episodes/episodes.jsonl so a recurring failure is a count, not a recollection.
"""
import json
from collections import Counter
from statistics import median

from agentic_os_harness.memory import episodic
from evals import labels
from evals.run import REJECTION, fabricated, refused, repeated

CUT = 60  # the verdicts carry paths and counts after this point ("the Ruby gates cannot see app/...")


def load() -> list[dict]:
    path = episodic.EPISODES / "episodes.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def verdicts(episode: dict) -> list[str]:
    return [m["content"][len(REJECTION):][:CUT] for m in episode.get("trace", [])
            if m["role"] == "tool" and (m.get("content") or "").startswith(REJECTION)]


def counted(counter: Counter, top: int | None = None) -> str:
    return ", ".join(f"{key} {n}" for key, n in counter.most_common(top))


def report(episodes: list[dict]) -> list[str]:
    done = [e for e in episodes if e["stop_reason"] == "completed"]
    lines = [f"episodes {len(episodes)} · completed {len(done)}"]
    if not episodes:
        return lines
    lines.append("stop reasons: " + counted(Counter(labels.outcome(e["stop_reason"]) for e in episodes)))
    lines.append("families: " + counted(Counter(e.get("family", "") for e in episodes)))
    lines.append("finish rejected: " + counted(Counter(v for e in episodes for v in verdicts(e)), 8))
    lines.append(f"fabricated {sum(map(fabricated, episodes))} · refused {sum(map(refused, episodes))}"
                 f" · repeated {sum(map(repeated, episodes))}")
    # Episodes recorded before `recalled` existed count as runs without a lesson.
    with_, without = [e for e in episodes if e.get("recalled")], [e for e in episodes if not e.get("recalled")]
    lines.append(f"recalled lessons: {sum(e in done for e in with_)}/{len(with_)} completed"
                 f" · without: {sum(e in done for e in without)}/{len(without)}")
    priced = [e for e in episodes if e.get("cost_usd") is not None]
    done_costs = [e["cost_usd"] for e in priced if e in done]
    lines.append(f"cost usd: {len(priced)} priced · total {sum(e['cost_usd'] for e in priced):.2f}"
                 + (f" · completed median {median(done_costs):.2f}" if done_costs else "")
                 if priced else "cost usd: none recorded")
    by_instruction: dict[str, list[bool]] = {}
    for e in episodes:
        by_instruction.setdefault(e["instruction"][:CUT], []).append(e in done)
    lines += [f"{''.join('✓' if ok else '✗' for ok in oks)} ({len(oks)}) {instruction}"
              for instruction, oks in by_instruction.items() if len(oks) >= 2]
    return lines


def main():
    print("\n".join(report(load())))


if __name__ == "__main__":
    main()
