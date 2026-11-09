import re
from pathlib import Path

from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult, run_command

# git status --short lines. run_command's truncate strips the output, so a first line " M path" arrives as "M path":
# the status column is one or two characters here. The diff --stat lines after them never match.
SHORT_PATH = re.compile(r"^[ \w?!]{1,2} (\S+)$", re.M)
STAT_LINE = re.compile(r"^ (\S+)( +\|)", re.M)


def _git(cwd: Path, *args: str) -> ToolResult:
    # Every argument is fixed here: the model hands over paths and a message, never a git option.
    return run_command(["git", *args], cwd=str(cwd), timeout=60)


def repo_for(path: str) -> tuple[str, Path, str] | None:
    """(prefix, repository, path inside it) for a path named from erp/; None outside the repositories."""
    for prefix, cwd in files.repos():
        if not prefix:
            return "", cwd, path
        if path.startswith(prefix + "/"):
            return prefix, cwd, path[len(prefix) + 1:]
    return None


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
