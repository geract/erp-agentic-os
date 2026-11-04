"""What the runs of agentic-os-harness did, read back out of their own spans and written onto them.

evals/run.py grades the benchmark tasks; this grades the runs you launched by hand.
"""
import argparse
import json
from collections import Counter
from datetime import datetime, timedelta, UTC

from agentic_os_harness import telemetry
from agentic_os_harness.cli import load_env
from evals import labels

PROJECT = telemetry.PROJECT
PREFIX = "trace_eval."


def annotation(span_id: str, name: str, label: str = "", score: float = 0.0, explanation: str = "") -> dict:
    return {"span_id": span_id, "name": PREFIX + name, "annotator_kind": "CODE",
            "result": {"label": label, "score": score, "explanation": explanation}}


def rejections(spans: list[dict]) -> list[str]:
    # Engine._run_step records these on the step span as it rejects. Reading them back off the chat
    # spans is not possible: the CLI backend records the text it sent, and that is one round's delta.
    return [verdict for span in sorted(spans, key=lambda s: s["start_time"]) if span["span_kind"] == "CHAIN"
            for verdict in json.loads(span["attributes"].get("finish_rejected") or "[]")]


def repeats(spans: list[dict]) -> dict[str, int]:
    calls = Counter((s["name"], s["attributes"].get("input.value"))
                    for s in spans if s["span_kind"] == "TOOL")
    # Summed per tool, not overwritten by it: read_file repeated on two different paths is two
    # repeats, and keying the result by name alone reported trace 8c74d70b's 5 as 4.
    extra: Counter = Counter()
    for (name, _), count in calls.items():
        if count > 1:
            extra[name] += count - 1
    return dict(extra)


def annotations(spans: list[dict]) -> list[dict]:
    """The annotations for one trace. Empty when the trace is not a run: a classify call, a test."""
    steps = [s for s in spans if s["span_kind"] in ("CHAIN", "AGENT")]
    if not steps:
        return []
    run = next((s for s in spans if s["name"] == "run"), None)
    run_id = run["context"]["span_id"] if run else None
    target = run_id or min(steps, key=lambda s: s["start_time"])["context"]["span_id"]
    if run:
        stop = str(run["attributes"].get("stop_reason") or "")
        found = [annotation(target, "stop", labels.outcome(stop), float(stop == "completed"), stop)]
    else:
        # Engine.run ends the run span whatever happens, so its absence means the process never got there.
        last = max(spans, key=lambda s: s["end_time"])
        found = [annotation(target, "stop", "unfinished", 0.0,
                            f"no run span; last span was {last['name']}, ended {last['end_time']}")]
    tokens = sum(int(s["attributes"].get("llm.token_count.prompt") or 0) for s in spans if s["name"] == "chat")
    repeated = repeats(spans)
    rejected = rejections(spans)
    found.append(annotation(target, "prompt_tokens", "", float(tokens)))
    found.append(annotation(target, "repeated_calls", ", ".join(sorted(repeated)), float(sum(repeated.values()))))
    found.append(annotation(target, "finish_rejected", labels.gate(rejected[-1]) if rejected else labels.ACCEPTED,
                            float(len(rejected)), "\n".join(rejected)))
    return found


def main():
    load_env()
    parser = argparse.ArgumentParser(prog="evals.traces")
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()
    client = telemetry.client()
    print("annotation configs: " + ", ".join(f"{c['name']} {what}" for c, what in zip(labels.CONFIGS, labels.register(client))))
    spans = client.spans.get_spans(project_identifier=PROJECT, limit=args.limit,
                                   start_time=datetime.now(UTC) - timedelta(hours=args.hours))
    # Truncation would silently drop the oldest runs of the window and their annotations with them.
    if len(spans) >= args.limit:
        raise SystemExit(f"{len(spans)} spans reached --limit; narrow --hours or raise --limit")
    traces: dict[str, list[dict]] = {}
    for span in spans:
        traces.setdefault(span["context"]["trace_id"], []).append(span)
    records, ignored = [], 0
    for trace_id, group in sorted(traces.items(), key=lambda kv: min(s["start_time"] for s in kv[1])):
        found = annotations(group)
        if not found:
            ignored += 1
            continue
        records.extend(found)
        result = {a["name"][len(PREFIX):]: a["result"] for a in found}
        print(f"{trace_id[:12]} {result['stop']['label']:<30} tokens={int(result['prompt_tokens']['score']):>7} "
              f"repeated={int(result['repeated_calls']['score'])} rejected={int(result['finish_rejected']['score'])}",
              flush=True)
    if records:
        client.spans.log_span_annotations(span_annotations=records, sync=True)
    print(f"{len(records)} annotations on {len(traces) - ignored} runs, {ignored} traces ignored (no step span)")


if __name__ == "__main__":
    main()
