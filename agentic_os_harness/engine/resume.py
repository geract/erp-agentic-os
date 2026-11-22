"""How a run reads the episode it resumes (--resume): which of four ways it continues it, and what that episode hands
the new run before its first step."""
from agentic_os_harness.engine import planner


def modes(instruction: str, resume: dict | None) -> tuple[dict | None, bool, bool | None]:
    """(prior, revising, after_build): the episode this run continues on the same trace, whether it revises that
    episode's plan, and whether it records a finished build (True for a pull request, False for commits)."""
    # The same instruction again (the approval, or a retry after the budget) continues the recorded episode.
    # New words on a planned episode of a writing family revise its plan on the same trace (revising): plans
    # 49125e2c, 8ed23ed6 and 3d14e304 were three runs from zero for one task, 38, 56 and 82 files read.
    revising = bool(resume) and instruction != resume["instruction"] and resume.get("result") == "planned" \
        and resume.get("family") in planner.WRITING_FAMILIES
    # "pr" or "commits" typed on a finished build (the report's Next line): the commit family over what it wrote.
    after_build = planner.follows_build(instruction, resume)
    prior = resume if resume and (instruction == resume["instruction"] or revising or after_build is not None) else None
    return prior, revising, after_build


def carry_over(plan, tracker, history, instruction: str, resume: dict | None, prior, revising: bool, after_build):
    """What the recorded episode hands this run, by the way it is resumed. A run with no episode behind it takes nothing."""
    if after_build is not None:
        _from_build(tracker, history, instruction, resume)
    elif prior and not revising:
        _from_unfinished(plan, tracker, resume)
    elif revising:
        _from_plan(plan, tracker, history, instruction, resume)
    elif resume:
        _from_answer(history, instruction, resume)


def _from_build(tracker, history, instruction, resume):
    # The build's report is the context the commits and the pull request are written from; its files
    # are the scope, so the user's own changes in the tree stay out of every commit.
    written = resume.get("written") or []
    report = next((s["evidence"] for s in reversed(resume["steps"]) if s["status"] == "done" and s["evidence"]), "")
    history[0]["content"] = (f"{instruction}\n\nThe build this run records (trace {resume['trace_id'][:8]}) "
                             f"answered the instruction:\n{resume['instruction']}\n\nand reported:\n{report}\n\n"
                             f"Review and commit only the files it wrote: {', '.join(written)}.")
    tracker.commit_scope = set(written)
    tracker.written_before = set(written)


def _from_unfinished(plan, tracker, resume):
    # A run that spent its budget leaves its finished steps' evidence in the episode; the
    # next attempt starts where it stopped instead of paying for locate twice (878d3cd9: 31 rounds).
    done = {s["name"]: s["evidence"] for s in resume["steps"] if s["status"] == "done"}
    for step in plan.steps:
        if step.name in done:
            step.status, step.evidence = "done", done[step.name]
    # Run 20261107-123610: item 11 could not close because two of its three files were written by the
    # run before; the earlier writes complete items, the gates still judge only this run's.
    tracker.written_before = set(resume.get("written") or [])
    if resume.get("items") is None:
        # An episode recorded before items existed (3d14e304): its plan is the plan step's evidence, and
        # what it wrote says which items are done.
        plan.items = planner.items(done.get(planner.PLAN_STEP.get(plan.family, ""), ""), plan.family)
    else:
        plan.items = [planner.PlanItem(**i) for i in resume["items"]]
    planner.refresh_items(plan, tracker)
    plan.understood = resume.get("understood")
    # What the plan run read: the review's neighbours come from it; an edit still needs its own read.
    tracker.read_before = set(resume.get("files_read") or []) | set(resume.get("ranges_read") or [])
    if planner.pending_items(plan):
        # The build stopped with plan items unwritten: it continues at them, not at the report.
        for step in plan.steps:
            if step.name in planner.REOPENED_STEPS:
                step.status = "pending"


def _from_plan(plan, tracker, history, instruction, resume):
    earlier = "\n".join(s["evidence"] for s in resume["steps"] if s["status"] == "done" and s["evidence"])
    history[0]["content"] = (f"{instruction}\n\nThe plan an earlier run (trace {resume['trace_id'][:8]}) wrote "
                             f"for a related instruction:\n{earlier}\nRevise it for the instruction above: keep "
                             "the steps that stand, add what it names, keep the Discarded lines that still "
                             "hold, and write the whole revised plan as this step's evidence.")
    plan.understood = resume.get("understood")
    # Its files are read already: owed again, the gate would have them re-read for nothing.
    tracker.files_read.update(resume.get("files_read") or [])
    tracker.ranges_read.update(resume.get("ranges_read") or [])
    tracker.seen_paths.update(resume.get("files_read") or [])


def _from_answer(history, instruction, resume):
    # A new instruction on an old trace continues the answer, not the plan: with every step
    # marked done, trace 2be4e835 re-printed the old evidence after 0 rounds.
    earlier = "\n".join(s["evidence"] for s in resume["steps"] if s["status"] == "done" and s["evidence"])
    history[0]["content"] = (f"{instruction}\n\nAn earlier episode (trace {resume['trace_id'][:8]}) answered "
                             f"a related question with:\n{earlier}\nExtend it: do not repeat its claims; "
                             "read and cite the files it did not.")
