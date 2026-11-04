import json
from pathlib import Path

EPISODES = Path(__file__).resolve().parents[2] / "var" / "episodes"


def record(episode: dict):
    EPISODES.mkdir(parents=True, exist_ok=True)
    with open(EPISODES / "episodes.jsonl", "a") as stream:
        stream.write(json.dumps(episode) + "\n")


def load(trace_id: str) -> dict | None:
    path = EPISODES / "episodes.jsonl"
    if not path.exists():
        return None
    found = None
    for line in path.read_text().splitlines():
        episode = json.loads(line)
        if episode.get("trace_id", "").startswith(trace_id):
            found = episode
    return found
