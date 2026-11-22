import subprocess
from pathlib import Path

from agentic_os_harness import layout

SKIP = ("frozen_string_literal", "rubocop:")
TS_SKIP = ("eslint-", "@ts-", "prettier-", "/ <reference")
WORDS = 600      # about 800 tokens of English prose
OVERLAP = 80
RAILS_GEMS = ("actioncable", "actionmailbox", "actionmailer", "actionpack", "actiontext", "actionview",
              "activejob", "activemodel", "activerecord", "activestorage", "activesupport", "railties")


def commented(marker: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The source directories and the suffixes of the components whose code comments with `marker` (# or //): what a
    toolchain's adapter says of its language, or a profile of a component it describes by itself (`comment`)."""
    found = [c for c in layout.components()
             if (c.options.get("comment") or getattr(layout.adapter(c), "COMMENT", "")) == marker]
    return tuple(c.under(d) for c in found for d in c.source), tuple(dict.fromkeys(s for c in found for s in c.suffixes))


def comments(root: str, dirs: tuple[str, ...] | None = None) -> list[dict]:
    """Each contiguous # comment block of the given dirs with the line of code it explains; without dirs, of every
    component that comments that way (the ERP's api/app and api/lib)."""
    out = []
    found, suffixes = commented("#")
    for d in found if dirs is None else dirs:
        # Named dirs are a gem's (rails_source): Ruby, whatever the project's own components are.
        for path in sorted(p for p in (Path(root) / d).rglob("*") if p.suffix in ((".rb",) if dirs is not None else suffixes)):
            rel = str(path.relative_to(root))
            block, start = [], 0
            for i, line in enumerate(path.read_text(errors="replace").splitlines() + [""], 1):
                stripped = line.strip()
                if stripped.startswith("#") and not any(s in stripped for s in SKIP):
                    start = start or i
                    block.append(stripped.lstrip("#").strip())
                elif block:
                    out.append({"source": f"{rel}:{start}", "content": " ".join(block) + (f"\n{stripped}" if stripped else "")})
                    block, start = [], 0
    return out


def ts_comments(root: str, dirs: tuple[str, ...] | None = None) -> list[dict]:
    """The // and /* */ blocks of the components that comment that way (the ERP's frontend) with the line of code they
    explain, shaped like comments()."""
    out = []
    found, suffixes = commented("//")
    for d in found if dirs is None else dirs:
        for path in sorted(p for p in (Path(root) / d).rglob("*") if p.suffix in (suffixes or (".ts", ".tsx"))):
            rel = str(path.relative_to(root))
            block, start, inside = [], 0, False
            for i, line in enumerate(path.read_text(errors="replace").splitlines() + [""], 1):
                stripped = line.strip()
                if inside or stripped.startswith(("//", "/*")):
                    inside = (inside or stripped.startswith("/*")) and "*/" not in stripped
                    text = stripped.lstrip("/").lstrip("*").removesuffix("*/").strip("/ ").strip()
                    if text and not text.startswith(TS_SKIP):
                        start = start or i
                        block.append(text)
                    elif not block and not text:
                        start = start or i  # the bare /** that opens a block is where the block starts
                elif block:
                    out.append({"source": f"{rel}:{start}", "content": " ".join(block) + (f"\n{stripped}" if stripped else "")})
                    block, start = [], 0
                else:
                    start = 0
    return out


def rails_source(root: str) -> list[dict]:
    """The why-comments of the Rails framework itself, at the version the app's Gemfile.lock pins."""
    paths = subprocess.run(["bundle", "list", "--paths"], cwd=str(Path(root) / layout.served("ruby").path),
                           capture_output=True, text=True, check=True).stdout.split()
    gems = [Path(p) for p in paths if Path(p).name.rsplit("-", 1)[0] in RAILS_GEMS]
    return [{**c, "source": f"{gem.name}/{c['source']}"} for gem in gems for c in comments(str(gem), ("lib",))]


def sections(path: Path, label: str) -> list[dict]:
    out, heading, body, start, fenced = [], "", [], 1, False
    mark = "=" if path.suffix == ".rdoc" else "#"
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines + [f"{mark} end"], 1):
        # A `# comment` inside a ``` block is code, not a heading: the guides are full of them.
        fenced ^= line.startswith("```")
        if line.startswith(mark) and not fenced:
            if body and "".join(body).strip():
                out.append({"source": f"{label}:{start}", "content": (heading + "\n" + "\n".join(body)).strip()})
            heading, body, start = line, [], i
        else:
            body.append(line)
    return out


# Each component's own guidance, wherever its tools keep it: AGENTS.md and CLAUDE.md for agents, the design docs. A
# profile lists a component's own (`docs`): the ERP adds its Cursor rules, and leaves out the frontend's README, which
# is the Ecme template's (frontend/CLAUDE.md).
DOCS = ("AGENTS.md", "CLAUDE.md", "README.md", "docs/**/*.md")


def project_docs(root: str) -> list[dict]:
    return [c for component in layout.components() for pattern in component.options.get("docs") or DOCS
            for path in sorted((Path(root) / component.path).glob(pattern)) if path.is_file()
            for c in markdown_chunks(path, str(path.relative_to(root)))]


def markdown_chunks(path: Path, label: str | None = None) -> list[dict]:
    """One chunk per heading; a section longer than a PDF window is cut like one."""
    out = []
    for s in sections(path, label or f"{path.parent.name}/{path.name}"):
        words = s["content"].split()
        out += [s] if len(words) <= WORDS else windowed([(None, w) for w in words], s["source"])
    return out


def commits(root: str) -> list[dict]:
    out = []
    for prefix, repo in layout.repos(Path(root)):
        log = subprocess.run(["git", "-C", str(repo), "log", "--format=%x1e%h %ci%n%B"],
                             capture_output=True, text=True, check=True).stdout
        out += [{"source": f"commit:{prefix}:{entry.split()[0]}" if prefix else f"commit:{entry.split()[0]}",
                 "content": entry.strip()}
                for entry in log.split("\x1e") if entry.strip()]
    return out


def windowed(words: list[tuple], source: str) -> list[dict]:
    out, i = [], 0
    while i < len(words):
        window = words[i:i + WORDS]
        out.append({"source": source, "page": window[0][0], "content": " ".join(w for _, w in window)})
        i += WORDS - OVERLAP
    return out


def pdf_chunks(path: Path) -> list[dict]:
    from pypdf import PdfReader
    words: list[tuple[int, str]] = []
    for number, page in enumerate(PdfReader(str(path)).pages, 1):
        words.extend((number, w) for w in (page.extract_text() or "").split())
    return windowed(words, path.name)
