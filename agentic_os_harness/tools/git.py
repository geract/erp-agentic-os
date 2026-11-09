import re
import shutil
from pathlib import Path

from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult, run_command

# git status --short lines. run_command's truncate strips the output, so a first line " M path" arrives as "M path":
# the status column is one or two characters here. The diff --stat lines after them never match.
SHORT_PATH = re.compile(r"^[ \w?!]{1,2} (\S+)$", re.M)
STAT_LINE = re.compile(r"^ (\S+)( +\|)", re.M)
# Where the branch the harness created came from, kept by git itself: publish runs in the same process today,
# but a branch is a fact of the repository and the base belongs next to it.
BASE_KEY = "agenticbase"


def _git(cwd: Path, *args: str) -> ToolResult:
    # Every argument is fixed here: the model hands over paths and a message, never a git option.
    return run_command(["git", *args], cwd=str(cwd), timeout=60)


def gh_bin() -> str | None:
    # The launching shell has no Homebrew on PATH (node.py:21 met the same): gh is looked up where brew puts it.
    return next((p for p in (shutil.which("gh"), "/opt/homebrew/bin/gh", "/usr/local/bin/gh") if p and Path(p).exists()), None)


def repo_for(path: str) -> tuple[str, Path, str] | None:
    """(prefix, repository, path inside it) for a path named from erp/; None outside the repositories."""
    for prefix, cwd in files.repos():
        if not prefix:
            return "", cwd, path
        if path.startswith(prefix + "/"):
            return prefix, cwd, path[len(prefix) + 1:]
    return None


def repo_named(prefix: str | None) -> tuple[str, Path] | None:
    """The repository a tool argument names: its prefix, or the only one when the argument is empty."""
    known = files.repos()
    if not prefix and len(known) == 1:
        return known[0]
    return next(((p, cwd) for p, cwd in known if p == prefix), None)


def git_status() -> ToolResult:
    # Paths come back named from erp/: prefixed with the sibling repository they sit in, bare when erp/ is the repository.
    parts, duration = [], 0.0
    for prefix, cwd in files.repos():
        status = _git(cwd, "status", "--short")
        if not status.ok:
            return status
        stat = _git(cwd, "diff", "--stat")
        duration += status.duration + stat.duration
        lines = [f"{line[:3]}{prefix}/{line[3:]}" if prefix else line for line in status.content.splitlines() if line.strip()]
        parts.append("\n".join(lines))
        parts.append(STAT_LINE.sub(rf" {prefix}/\1\2", stat.content) if prefix else stat.content)
    content = "\n".join(p for p in parts if p.strip()).strip() or "working tree clean"
    return ToolResult(True, content, duration=duration)


def changed_paths() -> list[str]:
    return SHORT_PATH.findall(git_status().content)


def git_diff(path: str) -> ToolResult:
    target = files.resolve(path)
    if target is None or repo_for(path) is None:
        return ToolResult(False, error=f"{path} is outside the repositories")
    if not target.is_file():
        return ToolResult(False, error=f"{path} is not a file")
    _, cwd, inside = repo_for(path)
    if _git(cwd, "ls-files", "--error-unmatch", "--", inside).ok:
        return _git(cwd, "diff", "--", inside)
    # A new file has nothing in the index to diff against; against /dev/null it is shown whole,
    # and --no-index exits 1 whenever the two sides differ.
    diff = _git(cwd, "diff", "--no-index", "--", "/dev/null", inside)
    if diff.error == "git exited 1" and not diff.timed_out:
        diff.ok, diff.error = True, ""
    return diff


def git_commit(message: str, paths: list[str]) -> ToolResult:
    if not message.strip():
        return ToolResult(False, error="the commit message is empty")
    if not paths:
        return ToolResult(False, error="name the files to commit")
    located = {path: repo_for(path) for path in paths}
    outside = [path for path, found in located.items() if found is None or files.resolve(path) is None]
    if outside:
        return ToolResult(False, error=f"outside the repositories: {', '.join(outside)}")
    prefixes = {found[0] for found in located.values()}
    if len(prefixes) > 1:
        return ToolResult(False, error=f"{' and '.join(sorted(prefixes))} are separate repositories: one commit per repository")
    _, cwd, _ = next(iter(located.values()))
    inside = [found[2] for found in located.values()]
    added = _git(cwd, "add", "--", *inside)
    if not added.ok:
        return added
    committed = _git(cwd, "commit", "-m", message.strip(), "--", *inside)
    if not committed.ok:
        return committed
    shown = _git(cwd, "log", "-1", "--stat", "--format=%h %s")
    return ToolResult(True, shown.content, duration=committed.duration + shown.duration, size=len(paths))


def current_branch(cwd: Path) -> ToolResult:
    return _git(cwd, "rev-parse", "--abbrev-ref", "HEAD")


def git_branch(prefix: str, name: str) -> ToolResult:
    """Create name from the current branch of the repository prefix names and switch to it; the content is
    the base it came from. The harness calls this, never the model."""
    found = repo_named(prefix)
    if found is None:
        return ToolResult(False, error=f"no repository named {prefix!r}")
    _, cwd = found
    base = current_branch(cwd)
    if not base.ok:
        return base
    created = _git(cwd, "checkout", "-q", "-b", name)
    if not created.ok:
        return created
    kept = _git(cwd, "config", f"branch.{name}.{BASE_KEY}", base.content.strip())
    return ToolResult(kept.ok, base.content.strip(), error=kept.error,
                      duration=base.duration + created.duration + kept.duration, size=1)


def gh_pr_create(title: str, body: str, repo: str = "") -> ToolResult:
    """Push the branch git_branch created and open a pull request against its base with gh. repo names the
    sibling repository (api, frontend) and is left empty when erp/ itself is the repository."""
    if not title.strip():
        return ToolResult(False, error="the title is empty")
    if not body.strip():
        return ToolResult(False, error="the body is empty")
    found = repo_named(repo)
    if found is None:
        return ToolResult(False, error=f"no repository named {repo!r}: " + ", ".join(p or "the root" for p, _ in files.repos()))
    prefix, cwd = found
    label = f"{prefix}/" if prefix else str(cwd)
    if not _git(cwd, "remote", "get-url", "origin").ok:
        return ToolResult(False, error=f"{label} has no git remote: git remote add origin <url>")
    branch = current_branch(cwd)
    if not branch.ok:
        return branch
    head = branch.content.strip()
    base = _git(cwd, "config", f"branch.{head}.{BASE_KEY}")
    if not base.ok or not base.content.strip():
        return ToolResult(False, error=f"{head} is not a branch the harness created: nothing to publish from {label}")
    base = base.content.strip()
    listed = _git(cwd, "ls-remote", "--exit-code", "--heads", "origin", base)
    if not listed.ok:
        return ToolResult(False, listed.content, error=f"base branch {base} is not on origin: git -C {cwd} push -u origin {base}")
    gh = gh_bin()
    if gh is None:
        return ToolResult(False, error="gh not found (tried PATH, /opt/homebrew/bin, /usr/local/bin): brew install gh")
    pushed = _git(cwd, "push", "-u", "origin", head)
    if not pushed.ok:
        return pushed
    opened = run_command([gh, "pr", "create", "--base", base, "--head", head, "--title", title.strip(), "--body", body],
                         cwd=str(cwd), timeout=120)
    if not opened.ok:
        return opened
    url = next((line.strip() for line in opened.content.splitlines() if line.strip().startswith("http")), opened.content.strip())
    return ToolResult(True, url, duration=pushed.duration + opened.duration, size=1)
