import os
import re
import subprocess
from pathlib import Path

from agentic_os_harness import layout
from agentic_os_harness.tools.format import LINE_MAX, ToolResult, VIEW_WINDOW, WINDOW_CHARS, ruby_bin

SEARCH_DIRS = layout.dirs("search")  # where an unscoped search_repo looks: each component's, as its profile lists them
MAX_LISTED = 50  # matching lines a scoped search shows
MAX_UNSCOPED = 15  # files a repo-wide search lists; more and it answers with the directories
EXCERPT = 80  # characters shown on each side of a match when search_repo is given a path
SKIPPED_DIRS = {"node_modules", ".git"}
# Shorter than this a file comes whole: read_file already sends up to 600 lines in one window, and of 90 outlines in the
# 2026-12-02 bench 32 were asked again whole, a round each (case 29 planned around a form it had only outlined). Back at
# 200 (iteration 3, with effort medium) the bench's pilot cases met the bar in 3 of 5, against 5 of 5 here.
OUTLINE_MIN_LINES = 600
OUTLINE_MAX = 80  # declarations an outline lists; past this, only the top-level ones
OUTLINE_LINE = re.compile(r"^\s{0,2}(?:export\s+|default\s+|async\s+|declare\s+)*"
                          r"(?:function|class|interface|type|enum|const|let|def|module|attribute|scope)\b")

def root() -> Path:
    return layout.root()


def repos() -> list[tuple[str, Path]]:
    """The git repositories under the root, by the prefix their files carry (layout.repos)."""
    return layout.repos(root())


def resolve(path: str) -> Path | None:
    candidate = (root() / path).resolve()
    return candidate if candidate.is_relative_to(root()) else None


def long_enough_for_outline(path: str) -> bool:
    target = resolve(path)
    if target is None or not target.is_file():
        return False
    with open(target, "rb") as stream:
        return sum(1 for _ in stream) > OUTLINE_MIN_LINES


def _outline(path: str, lines: list[str]) -> ToolResult:
    """The declarations of a long file with their lines. Whole, the five long files of run ef572e63's plan took about a
    third of its context, and every later round paid for them again; it edited one line in each."""
    found = [(i, line) for i, line in enumerate(lines, 1) if OUTLINE_LINE.match(line)]
    if len(found) > OUTLINE_MAX:
        found = [(i, line) for i, line in found if not line[0].isspace()][:OUTLINE_MAX]
    body = "\n".join(f"{i:5d}: {_cut(line, path)[:160]}" for i, line in found)
    head = (f"(outline of {path}: {len(lines)} lines. Read what you need with start_line and end_line, several in one reply, "
            "or search_repo with this path; read_file without a range gives the whole file.)")
    return ToolResult(True, f"{head}\n{body}", size=len(body))


def read_file(path: str, start_line: int = 1, end_line: int | None = None, outline: bool = False) -> ToolResult:
    target = resolve(path)
    if target is None:
        return ToolResult(False, error=f"{path} is outside the repository")
    if not target.is_file():
        return _not_a_file(path, target)
    lines = target.read_text(errors="replace").splitlines()
    if outline:
        return _outline(path, lines)
    start = max(int(start_line), 1)
    if end_line is not None:
        # The range the graph showed for one method or symbol: the lines of that definition, nothing around it.
        end = min(int(end_line), len(lines))
        if end < start:
            return ToolResult(False, error=f"{path}: end_line {end_line} is before start_line {start}")
        size = _window_size(lines, path, start, end - start + 1)
    else:
        # A file that fits in two windows comes whole: the second window costs a round, and a round re-reads
        # the whole session (trace 619dbe42: 5 successive rounds for one 750-line component).
        size = _window_size(lines, path, start, len(lines) if start == 1 and len(lines) <= 2 * VIEW_WINDOW else VIEW_WINDOW)
    window = lines[start - 1:start - 1 + size]
    if not window:
        return ToolResult(False, error=f"{path} has {len(lines)} lines; start_line {start} is past the end")
    body = "\n".join(f"{start + i:5d}\t{_cut(line, path)}" for i, line in enumerate(window))
    if end_line is not None:
        body += f"\n(lines {start}-{start + len(window) - 1} of {len(lines)}; the whole file: read_file without end_line)"
        return ToolResult(True, body, size=len(body))
    remaining = len(lines) - (start - 1 + len(window))
    if remaining > 0:
        # Every window left, so one reply can ask for them all: the model cannot know how many until told.
        nexts, following = [], start + len(window)
        while following <= len(lines):
            nexts.append(following)
            following += _window_size(lines, path, following, VIEW_WINDOW)
        starts = ", ".join(str(s) for s in nexts)
        body += (f"\n(file continues: {remaining} more lines - call read_file with start_line={starts}"
                 f"{', in the same reply' if ', ' in starts else ''})")
    return ToolResult(True, body, size=len(body))


def _cut(line: str, path: str) -> str:
    if len(line) <= LINE_MAX:
        return line
    return (f"{line[:LINE_MAX]} ... [{len(line) - LINE_MAX} more characters on this line; "
            f'search_repo with path "{path}" shows the text around a match]')


def _window_size(lines: list[str], path: str, start: int, limit: int) -> int:
    """How many lines the window at `start` holds: up to `limit`, fewer once they pass WINDOW_CHARS, never none."""
    chars = size = 0
    for line in lines[start - 1:start - 1 + limit]:
        chars += len(_cut(line, path)) + 7  # as printed: the line number, a tab, the newline
        if size and chars > WINDOW_CHARS:
            break
        size += 1
    return size


def write_file(path: str, content: str) -> ToolResult:
    target = resolve(path)
    if target is None:
        return ToolResult(False, error=f"{path} is outside the repository")
    if target.exists():
        return ToolResult(False, error=f"{path} exists - change it with edit_file")
    return _write_checked(target, path, content)


def edit_file(path: str, old: str, new: str) -> ToolResult:
    target = resolve(path)
    if target is None:
        return ToolResult(False, error=f"{path} is outside the repository")
    if not target.is_file():
        return _not_a_file(path, target)
    text = target.read_text()
    count = text.count(old)
    if count != 1:
        return ToolResult(False, error=f"old matches {count} times in {path}; it must match exactly once - "
                                       "copy the text as it appears in the file, without line numbers")
    return _write_checked(target, path, text.replace(old, new, 1))


def _not_a_file(path: str, target: Path) -> ToolResult:
    # Three runs guessed the right file name in the wrong directory and then created a stub.
    same_name = sorted(str(p.relative_to(root())) for d in SEARCH_DIRS if (root() / d).is_dir()
                       for p in (root() / d).rglob(target.name))
    hint = f"; files named {target.name}: {', '.join(same_name)}" if same_name else ""
    return ToolResult(False, error=f"{path} is not a file{hint}")


def _write_checked(target: Path, path: str, content: str) -> ToolResult:
    """Write code its component's toolchain accepts: content that does not parse is refused before it lands (Prism for
    Ruby, the project's own typescript for TS), and the file once written is read by the project's rules, where the
    profile names any."""
    # The toolchain that reads the file's suffix, wherever the file sits: a .rb outside api/ is Ruby all the same.
    reader = next((c for c in layout.components() if c.suffixes and path.endswith(c.suffixes)), None)
    parses = getattr(layout.adapter(reader), "parses", None) if reader else None
    refused = parses(path, content) if parses else None
    if refused is not None:
        return refused
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    after_write = getattr(layout.adapter(reader), "after_write", None) if reader else None
    said = after_write(path, target, len(content)) if after_write else None
    if said is not None:
        return said
    return ToolResult(True, f"wrote {len(content)} bytes to {path}", size=len(content))


def _dependents(node_ids: list[str]) -> list[str]:
    from agentic_os_harness.graph import build, local
    graph = local.graph()
    inside = set(node_ids)
    found = set()
    for node in node_ids:
        found.update(d for d in build.impact(graph, node) if d not in inside)
    return sorted(found)


def delete_file(path: str) -> ToolResult:
    from agentic_os_harness.graph import local
    target = resolve(path)
    if target is None or not target.is_file():
        return ToolResult(False, error=f"{path} is not a file")
    nodes = [n for n, d in local.graph().nodes(data=True) if d.get("file") == path]
    dependents = _dependents(nodes)
    if dependents:
        return ToolResult(False, error=f"{path} has {len(dependents)} dependents; a delete stops here",
                          content="\n".join(dependents[:MAX_LISTED]))
    target.unlink()
    return ToolResult(True, f"deleted {path} ({len(nodes)} graph nodes, no dependents)", size=len(path))


def remove_method(path: str, name: str) -> ToolResult:
    target = resolve(path)
    if target is None or not target.is_file():
        return ToolResult(False, error=f"{path} is not a file")
    dependents = _dependents([name])
    if dependents:
        return ToolResult(False, error=f"{name} has {len(dependents)} dependents; a delete stops here",
                          content="\n".join(dependents[:MAX_LISTED]))
    span = subprocess.run([ruby_bin(), str(Path(__file__).resolve().parents[2] / "extract" / "remove_method.rb"),
                           str(target), name], capture_output=True, text=True)
    if span.returncode != 0:
        return ToolResult(False, error=span.stderr.strip() or f"{name} not found in {path}")
    start, end = (int(n) for n in span.stdout.split())
    lines = target.read_text().splitlines(keepends=True)
    kept = lines[:start - 1] + lines[end:]
    # The blank line that separated the method from what precedes it goes with the method.
    if start >= 2 and kept[start - 2].strip() == "":
        del kept[start - 2]
    return _write_checked(target, path, "".join(kept))


def list_files(path: str = ".") -> ToolResult:
    target = resolve(path)
    if target is None:
        return ToolResult(False, error=f"{path} is outside the repository")
    if not target.is_dir():
        return ToolResult(False, error=f"{path} is not a directory")
    entries = sorted(target.iterdir(), key=lambda e: (e.is_file(), e.name))
    names = [e.name + ("/" if e.is_dir() else "") for e in entries][:200]
    return ToolResult(True, "\n".join(names))


def _search_lines(pattern: str, path: str) -> ToolResult:
    # In Python, not grep -o: with the context inside the expression (".{0,120}(p).{0,120}") the grep on this
    # machine answered "exceeds complexity limits", and a bare -o prints a minified line whole.
    target = resolve(path)
    if target is None:
        return ToolResult(False, error=f"{path} is outside the repository")
    if not target.exists():
        return ToolResult(False, error=f"{path} is not a file or directory")
    try:
        expression = re.compile(pattern)
    except re.error as exc:
        return ToolResult(False, error=f"pattern is not a regular expression: {exc}")
    found = []
    walked = [(str(target.parent), [], [target.name])] if target.is_file() else os.walk(target)
    for directory, subdirs, names in walked:
        subdirs[:] = sorted(d for d in subdirs if d not in SKIPPED_DIRS)
        for name in sorted(names):
            file = Path(directory) / name
            try:
                raw = file.read_bytes()
            except OSError:
                continue
            if b"\0" in raw[:1024]:  # binary, as grep -I
                continue
            shown = str(file.relative_to(root()))
            for number, line in enumerate(raw.decode(errors="replace").splitlines(), 1):
                for match in expression.finditer(line):
                    if len(found) == MAX_LISTED:
                        return ToolResult(True, "\n".join(found) + "\n(more lines match - narrow the pattern or the path)")
                    first, last = max(match.start() - EXCERPT, 0), min(match.end() + EXCERPT, len(line))
                    excerpt = line[first:last]
                    if len(excerpt) > 4 * EXCERPT:  # a match as long as the line (".*") is not shown whole
                        excerpt = excerpt[:4 * EXCERPT] + " ..."
                    found.append(f"{shown}:{number}: {'... ' if first else ''}{excerpt}{' ...' if last < len(line) else ''}")
    return ToolResult(True, "\n".join(found) if found else f"No lines match in {path}.")


def search_repo(pattern: str, path: str = "") -> ToolResult:
    if path:
        return _search_lines(pattern, path)
    dirs = [d for d in SEARCH_DIRS if (root() / d).is_dir()]
    # -E: without it grep read the pipe in "a|b" as a literal and answered "No files match." (trace 878d3cd9, round 9).
    proc = subprocess.run(["grep", "-rlIE", "-e", pattern, "--", *dirs],
                          cwd=root(), capture_output=True, text=True)
    if proc.returncode > 1:
        return ToolResult(False, error=proc.stderr.strip() or "grep failed")
    matches = proc.stdout.splitlines()
    if not matches:
        # "No files match." for a host that sat in frontend/build read as "it is nowhere" (trace fcbf202c),
        # and the only tool left that could look inside the bundle was read_file.
        return ToolResult(True, f"No files match in {', '.join(dirs)}. "
                                "Any other directory or file is searched by passing it as path.")
    if len(matches) > MAX_UNSCOPED:
        # Past this a listing is a debt: locate owes a read or a notes line for each file (trace 361d0044 listed
        # 31 for Current\.organization; experiment 46's refactor 21 includers). The map lets the model choose the
        # directory, and `<pattern> in <dir>` then lists the lines.
        counts: dict[str, int] = {}
        for match in matches:
            counts[match.rsplit("/", 1)[0]] = counts.get(match.rsplit("/", 1)[0], 0) + 1
        body = "\n".join(f"{directory}: {count} files" for directory, count in sorted(counts.items()))
        return ToolResult(True, f"{len(matches)} files match in {len(counts)} directories:\n{body}\n"
                                f"Search again as `{pattern} in <dir>` for the matching lines of one directory.")
    return ToolResult(True, "\n".join(matches))
