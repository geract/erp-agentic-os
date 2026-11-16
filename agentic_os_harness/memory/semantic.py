import os
import sys

from agentic_os_harness.research import index

RECALLED = 3
# Instruction against instruction: the same task reworded scores 0.92, a sub-task of it 0.79, a
# neighbouring task on the same screen 0.69 (measured on the 98fa6cf0 family).
DUPLICATE = 0.85
# The top three came back whatever they scored, and the guidance they pad is re-sent every round:
# on trace 878d3cd9 the third scored 0.717, below the same-topic mark, for 23.6k input tokens.
RELEVANT = 0.75


def off() -> bool:
    # The evals set it: 148 of 159 eval episodes recalled the lesson an earlier run of the same task wrote.
    return os.environ.get("AGENT_MEMORY") == "off"


def remember(lessons: str, source: str, instruction: str) -> int:
    if not lessons.strip() or off():
        return 0
    try:
        # Keyed by the task, not by the lesson: a lesson about the very same task scored 0.747 against
        # its instruction and a foreign one 0.661, so recall on trace 98fa6cf0 returned nothing.
        nearest = index.search(instruction, 1, kinds=["lesson"])
        vector = index.embed([instruction])[0]
        with index.connect() as conn:
            if nearest and nearest[0]["score"] >= DUPLICATE:
                # The same task run again: the newer lesson describes the loop as it is now.
                conn.execute("update chunks set source = %s, content = %s, embedding = %s where id = %s",
                             (source, lessons, vector, nearest[0]["id"]))
                return 0
            conn.execute("insert into chunks (source, kind, content, embedding) values (%s, 'lesson', %s, %s)",
                         (source, lessons, vector))
    except Exception as exc:  # the episode on disk is the record; memory must never lose a run
        # Silent, this returned 0 forever against a misconfigured database: memory looked empty
        # instead of broken.
        print(f"semantic memory not stored: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0
    return 1


def recall(instruction: str) -> list[dict]:
    if off():
        return []
    try:
        return [r for r in index.search(instruction, RECALLED, kinds=["lesson"]) if r["score"] >= RELEVANT]
    except Exception as exc:
        print(f"semantic recall unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
        return []
