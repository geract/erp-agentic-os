"""An independent read of the changes a run is about to deliver, in jerareview's four categories."""
import json
import os
import re
from pathlib import Path

import httpx

from agentic_os_harness import layout, prompts, telemetry
from agentic_os_harness.engine.backends import LLMError
from agentic_os_harness.research.agent import parse
from agentic_os_harness.tools import git

CATEGORIES = ("critical", "bug_risk", "refactoring", "typo")
# jerareview reads every changed file in full and exempts only the large ones: past this, the diff has to do.
# Lowered from 30,000: run e6ff15da's review took 17,394 new tokens to find nothing, mostly a 750-line view around one line.
WHOLE_FILE_LIMIT = 4_000
BUNDLE_LIMIT = 60_000


RELATIVE_IMPORT = re.compile(r"""from\s+['"](\.{1,2}/[\w./-]+)['"]""")
ALIAS_IMPORT = re.compile(r"""from\s+['"]@/([\w./-]+)['"]""")  # tsconfig.json: "@/*" -> "./src/*"
CONSTANT = re.compile(r"\b[A-Z]\w+")


DEF = re.compile(r"^(\s*)def (?:self\.)?(\w+[?!=]?)")


def called_methods(text: str, callers: str) -> str:
    """Of a Ruby file too long to send whole, the methods the written files call and the ones those call in turn. Run
    ad907ae9's serializer called warehouse_location.full_path; the model (6,102 characters) was dropped at
    WHOLE_FILE_LIMIT, so no reviewer saw that full_path walks parent once per row."""
    lines = text.splitlines()
    blocks: dict[str, str] = {}
    for i, line in enumerate(lines):
        found = DEF.match(line)
        if not found:
            continue
        indent, end = found.group(1), i
        for j in range(i + 1, len(lines)):
            if lines[j].rstrip() == indent + "end":
                end = j
                break
            if lines[j].startswith(indent + "def "):
                break  # an endless def: the next method starts before any `end` of this one
        blocks[found.group(2)] = "\n".join(lines[i:end + 1])
    wanted: list[str] = []
    while True:
        more = [name for name in blocks
                if name not in wanted and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", callers)]
        if not more:
            return "\n\n".join(blocks[name] for name in blocks if name in wanted)
        wanted += more
        callers = "\n".join(blocks[name] for name in more)


def _text(path: str) -> str | None:
    try:
        return (Path(os.environ["ERP_ROOT"]) / path).read_text()
    except (OSError, UnicodeDecodeError):
        return None  # deleted or binary: the diff said what it could


def neighbours(paths: list[str], read) -> list[str]:
    """Among the files the run read, those the written ones lean on: what a view imports (relative or @/ paths), the
    policy behind a controller's policy_scope/authorize, the serializer or model a Ruby file names. Run b7162acf's
    review saw InventoryPage.tsx and not the InventorySidebar.tsx it renders, whose onSelect allows no way back."""
    found: list[str] = []
    read = sorted(set(read) - set(paths))
    for path in paths:
        text = _text(path)
        if text is None:
            continue
        if layout.in_frontend(path):
            base = os.path.dirname(path)
            targets = [os.path.normpath(os.path.join(base, rel)) for rel in RELATIVE_IMPORT.findall(text)]
            targets += [f"{layout.FRONTEND_DIR}/src/{alias}" for alias in ALIAS_IMPORT.findall(text)]
            for target in targets:
                for candidate in (target, f"{target}.ts", f"{target}.tsx", f"{target}/index.ts", f"{target}/index.tsx"):
                    if candidate in read and candidate not in found:
                        found.append(candidate)
        elif layout.in_api(path) and path.endswith(".rb"):
            constants = set(CONSTANT.findall(text))
            for other in read:
                if not other.endswith(".rb") or other in found:
                    continue
                stem = other.rsplit("/", 1)[-1][:-3]
                constant = "".join(part.capitalize() for part in stem.split("_"))
                subject = constant.removesuffix("Policy").removesuffix("Serializer")
                if constant in constants or (stem.endswith("_policy") and
                                             (f"policy_scope({subject}" in text or f"authorize {subject}" in text)):
                    found.append(other)
    return found


def collect(paths: list[str], read=(), earlier=None, written=None) -> str:
    """What the reviewer reads, in the order that survives the BUNDLE_LIMIT cut: the diff of every file in `paths`
    (the run's writes, not git's changed files: run_tests regenerates api/coverage/*, and the 60,000-character
    bundle of trace 0d3684f7 was the diff of .resultset.json), then the findings an earlier review made (a delta
    review says which still stand), then, as context, the files the run read that the written ones lean on
    (neighbours), and last the written files whole while they fit: a finding can sit in a line the diff never
    touched. Run 80f36044's bundles were cut at 60,000 characters with the whole files first: the first review
    never saw the test file and neither saw a neighbour."""
    parts = []
    diffs = {}
    for path in paths:
        diff = git.git_diff(path)
        diffs[path] = diff.content or diff.error
        parts.append(f"## diff {path}\n{diffs[path]}")
    if earlier:
        parts.append("## earlier findings (on the files before these diffs: report each one that still stands, with "
                     "the same category, and nothing that these diffs resolved)\n"
                     + "\n".join(f"[{f['category']}] {f['file']}:{f['line']} - {f['description']}" for f in earlier))
    leaning = list(written or paths)
    for path in neighbours(leaning, read):
        text = _text(path)
        if text is not None and len(text) <= WHOLE_FILE_LIMIT:
            parts.append(f"## context {path}\n{text}")
        elif text is not None and path.endswith(".rb"):
            called = called_methods(text, "\n".join(filter(None, map(_text, leaning))))[:WHOLE_FILE_LIMIT]
            if called:
                parts.append(f"## context {path} (the methods the change calls)\n{called}")
    for path in paths:
        text = _text(path)
        # A new file's diff is the file: sent twice in run a3's bundle.
        if text is None or (len(text) <= WHOLE_FILE_LIMIT and text.strip() in diffs[path]):
            continue
        section = (f"## file {path}\n{text}" if len(text) <= WHOLE_FILE_LIMIT
                   else f"## file {path}: {len(text)} chars, diff only")
        if sum(len(p) + 1 for p in parts) + len(section) > BUNDLE_LIMIT:
            break
        parts.append(section)
    return "\n".join(parts)


def findings(llm, family: str, bundle: str, why: list[str] | None = None) -> list[dict] | None:
    """The reviewer's findings, or None when it could not answer, with the reason appended to `why`: 147 of 154
    recorded builds carried "Review: unavailable" and nothing said whether the call failed or the answer did."""
    user = f"family: {family}\n\n{bundle[:BUNDLE_LIMIT]}"
    with telemetry.tracer().start_as_current_span("review", openinference_span_kind="evaluator") as span:
        span.set_input(user)
        try:
            message, _ = llm.chat([{"role": "system", "content": prompts.get("review")}, {"role": "user", "content": user}],
                                  tools=None)
        except (httpx.HTTPError, LLMError) as exc:
            (why if why is not None else []).append(str(exc))
            return None
        content = message.get("content") or ""
        data = parse(content)
        if not isinstance(data.get("findings"), list):
            (why if why is not None else []).append(f"unparseable: {content[:120]}")
            return None
        found = [{"category": f["category"], "file": str(f.get("file", "")), "line": f.get("line"),
                  "inherited": bool(f.get("inherited")), "description": str(f.get("description", ""))}
                 for f in data["findings"] if isinstance(f, dict) and f.get("category") in CATEGORIES]
        span.set_output(json.dumps(found))
        return found
