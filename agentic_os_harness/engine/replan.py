MAX_REPLANS = 2  # master plan: at most two replans per step


def replan(plan, step, tracker, outcome: str) -> str | None:
    """A red verify goes back to fix with the failure in its evidence; anything else stops the run."""
    if step.name != "verify" or tracker.replans.get(step.name, 0) >= MAX_REPLANS:
        return None
    last = tracker.test_summaries[-1] if tracker.test_summaries else None
    if last is None or not (last["failures"] or last["errors"]):
        return None
    tracker.replans[step.name] = tracker.replans.get(step.name, 0) + 1
    tracker.writes_before_fix = tracker.writes
    for s in plan.steps:
        if s.name in ("fix", "verify"):
            s.status = "pending"
    fix = next(s for s in plan.steps if s.name == "fix")
    fix.evidence = (f"replan {tracker.replans[step.name]}: {outcome} after {tracker.writes} writes - "
                    f"{tracker.last_failure}")
    return "fix"
