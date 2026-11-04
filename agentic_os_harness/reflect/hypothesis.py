def line(tracker) -> str:
    """Only where the signal is sharp (master plan): the second time verify sends the run back to fix."""
    if tracker.replans.get("verify", 0) < 2:
        return ""
    written = ", ".join(sorted(tracker.written)) or "the files you wrote"
    return (f"Hypothesis: the previous fix at {written} did not turn the suite green; the defect is elsewhere "
            "or the fix is wrong - re-read the failing test and the code it exercises before editing.")
