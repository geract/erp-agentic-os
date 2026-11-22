"""The commit family, run by the harness: the diff of every file in scope, one call that names the logical units, one
commit per unit, and the branch a pull request is opened from."""
import json

from agentic_os_harness import prompts
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.research.agent import parse
from agentic_os_harness.tools import git


# What the commit grouping call reads of each file's diff: the unit and the message need the gist. Whole diffs and the
# build's report were 7,129 new tokens of run ef572e63's last call, for two groups.
COMMIT_FILE_DIFF = 600


class CommitSteps:
    # Mixed into Engine: the grouping call is the light model's (self.light), the git calls go through self._dispatch_gates.
    def _run_commit_review(self, step, history, tracker) -> str:
        """review of the commit family, run by the harness: git_status and the diff of every file in scope into the
        transcript, kept for the grouping call. Run 80f36044 spent 2 chats and $0.07 asking the model to make these calls."""
        scope = sorted(tracker.commit_scope) or git.changed_paths()
        if not scope:
            return "nothing to commit: the working tree is clean"
        tracker.commit_scope = set(scope)
        runs = [("git_status", {})] + [("git_diff", {"path": path}) for path in scope]
        results = self._dispatch_gates(runs, history, tracker, step.name)
        for (name, args), result in zip(runs, results, strict=True):
            if name == "git_diff" and result.ok:
                tracker.commit_diffs[args["path"]] = result.content
        step.status = "done"
        step.evidence = "\n".join(f"{path}: {len(tracker.commit_diffs.get(path, '').splitlines())} diff lines" for path in scope)
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"

    def _run_commit(self, step, plan, history, tracker) -> str:
        """commit, run by the harness: one call names the logical units and their messages (planner.commit_groups
        checks every file lands in exactly one), then one git_commit per unit. The model's commit step of run 80f36044
        took 3 rounds for the same three groups; a reply that fails the check is asked once more, then the units are
        the code bases."""
        scope = sorted(tracker.commit_scope or tracker.status_paths)
        user = self._commit_context(scope, history, tracker.commit_diffs)
        groups, error = None, ""
        for _attempt in range(2):
            message, _ = self.light.chat([{"role": "system", "content": prompts.get("commit-groups")},
                                          {"role": "user", "content": user + (f"\n\nYour previous answer was rejected: "
                                                                               f"{error}. Answer again." if error else "")}],
                                         tools=None)
            groups, error = planner.commit_groups(parse(message.get("content") or ""), scope)
            if groups:
                break
            self.on_event("note", f"commit groups rejected: {error}")
        if not groups:
            goal = next((line.split("**Goal:**", 1)[1].strip() for line in history[0]["content"].splitlines()
                         if "**Goal:**" in line), plan.instruction)
            by_side: dict[str, list[str]] = {}
            for path in scope:
                by_side.setdefault(BudgetTracker.side_of(path) or "repo", []).append(path)
            groups = [{"message": goal[:100], "paths": paths} for paths in by_side.values()]
            self.on_event("note", f"commit groups: one per code base ({len(groups)})")
        runs = [("git_commit", {"message": g["message"], "paths": g["paths"]}) for g in groups]
        results = self._dispatch_gates(runs, history, tracker, step.name)
        failed = next((r for r in results if not r.ok), None)
        step.evidence = "\n".join(f"{r.content.splitlines()[0] if r.content else r.error} - {', '.join(args['paths'])}"
                                  for (_, args), r in zip(runs, results, strict=True))
        if failed is not None:
            return f"git_commit failed: {failed.error}"
        step.status = "done"
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"

    @staticmethod
    def _commit_context(scope: list[str], history, diffs: dict[str, str]) -> str:
        """What the grouping call reads: the files, what was asked, and the head of each diff, without the build's report."""
        asked = history[0]["content"].split("\n\nand reported:", 1)[0]
        shown = "\n".join(f"## diff {path}\n{text[:COMMIT_FILE_DIFF]}" for path, text in diffs.items())
        return "Files to commit, each in exactly one group:\n" + "\n".join(scope) + "\n\nContext:\n" + asked + "\n\n" + shown

    def _run_branch(self, step, plan, history, tracker) -> str:
        """branch, run by the harness: plan.branch from the current branch of every repository the commits will
        touch. The model never names a branch; the (base, name) pairs are what publish opens the PR against."""
        scope = tracker.commit_scope or tracker.status_paths
        touched = sorted({found[0] for found in map(git.repo_for, scope) if found})
        if not touched:
            return "nothing to branch for: no changed file sits in a repository"
        calls, results = [], []
        for i, prefix in enumerate(touched):
            result = git.git_branch(prefix, plan.branch)
            self.on_event("tool", f"git_branch {prefix or '.'} {plan.branch} ok={result.ok} {result.error}".rstrip())
            if not result.ok:
                return f"git_branch failed in {prefix or 'the repository'}: {result.error}"
            tracker.branches[prefix] = (result.content, plan.branch)
            calls.append({"id": f"auto_branch_{i}", "type": "function",
                          "function": {"name": "git_branch", "arguments": json.dumps({"repo": prefix, "name": plan.branch})}})
            results.append({"role": "tool", "tool_call_id": f"auto_branch_{i}", "name": "git_branch", "subject": "",
                            "content": f"{result.content} -> {plan.branch}"})
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        history.extend(results)
        step.status = "done"
        step.evidence = "\n".join(f"{prefix or '.'}: {base} -> {name}" for prefix, (base, name) in tracker.branches.items())
        tracker.note_step_done()
        self.on_event("step", f"<- {step.name} done")
        return "done"
