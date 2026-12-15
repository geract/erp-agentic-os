from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import ROUNDS_PER_ITEM

# Four: at two, a review finding or a red gate left over paused three runs of the 2026-12-02 bench (cases 2, 23, 30).
MAX_REPLANS = 4


def failing_item(plan, failure: str):
    """The plan item whose target the failure names (a runner prints paths from its component: rails from api/)."""
    def printed(target: str) -> str:
        found = layout.component_of(target)
        return found.inside(target) if found else target
    return next((i for i in plan.items if any(printed(t) in failure for t in i.targets)), None)


def fix_tools() -> str:
    """The checks a replanned fix can run on the files it touches, as the message names them."""
    names = [check.name for check in layout.checks() if check.role != "rules"]
    return planner.SAID.get("fix_tools") or (", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else "".join(names))


def replan(plan, step, tracker, outcome: str, history=None) -> str | None:
    """Whatever the harness's gates step found (a red suite, a new offence or type error, a missing render test, a
    blocking review finding) goes back to fix with the reason as a message the model reads next round; run 80f36044
    only saw the reason in fix's evidence, after the fact. Anything else stops the run."""
    if step.name != "gates" or tracker.replans.get(step.name, 0) >= MAX_REPLANS:
        return None
    tracker.replans[step.name] = tracker.replans.get(step.name, 0) + 1
    tracker.writes_before_fix = tracker.writes
    tracker.extend(ROUNDS_PER_ITEM)  # the red test or the finding is one more item's worth of work
    for s in plan.steps:
        if s.name in planner.REOPENED_STEPS:
            s.status = "pending"
    fix = next(s for s in plan.steps if s.name in planner.BUILD_STEPS)
    note = f"replan {tracker.replans[step.name]}: {outcome} after {tracker.writes} writes"
    if tracker.last_failure:
        note += f" - {tracker.last_failure}"
    item = failing_item(plan, tracker.last_failure)
    if item is not None:
        note += f" (plan item {item.n}: {', '.join(item.targets)})"
    # Joined to what fix wrote: alone, the note was all that trace b020f329's answer printed under "## fix".
    fix.evidence = f"{fix.evidence}\n\n{note}" if fix.evidence else note
    if history is not None:
        # Run dcc41ecc's message said "run run_eslint on the files you wrote first" of a tool fix did not have, and gave
        # no way out when nothing should be written.
        history.append({"role": "user", "content": (
            f"The gates step found: {outcome}. Fix it in this step: {fix_tools()} take the "
            "paths of the files you touch and show the result; then finish_step with one line per plan item (the earlier "
            "lines stand, add what changed). When nothing should be written (the finding predates the run or is not this "
            "task's), finish_step with a notes line `gates: <why>` and the report carries it as unresolved.")})
    return fix.name
