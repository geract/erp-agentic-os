"""An independent read of the changes a run is about to deliver, in jerareview's four categories."""
import json
import os
from pathlib import Path

import httpx

from agentic_os_harness import prompts, telemetry
from agentic_os_harness.engine.backends import LLMError
from agentic_os_harness.research.agent import parse
from agentic_os_harness.tools import git

CATEGORIES = ("critical", "bug_risk", "refactoring", "typo")
# jerareview reads every changed file in full and exempts only the large ones: past this, the diff has to do.
WHOLE_FILE_LIMIT = 30_000
BUNDLE_LIMIT = 60_000


def collect(paths: list[str]) -> str:
    """The diff of every file the run wrote and, when it fits, the file itself: a finding can sit in a line
    the diff never touched but whose meaning the change altered. The run's writes, not git's changed files:
    run_tests regenerates api/coverage/*, and the 60,000-character bundle of trace 0d3684f7 was the diff of
    .resultset.json; the reviewer never saw jsonApi.ts and answered "0 findings" ($0.132 of the run)."""
    parts = []
    for path in paths:
        diff = git.git_diff(path)
        parts.append(f"## diff {path}\n{diff.content or diff.error}")
        try:
            text = (Path(os.environ["ERP_ROOT"]) / path).read_text()
        except (OSError, UnicodeDecodeError):
            continue  # deleted or binary: the diff said what it could
        parts.append(f"## file {path}\n{text}" if len(text) <= WHOLE_FILE_LIMIT
                     else f"## file {path}: {len(text)} chars, diff only")
    return "\n".join(parts)


def findings(llm, family: str, bundle: str) -> list[dict] | None:
    """The reviewer's findings, or None when it could not answer: then the mechanical gates decide alone."""
    user = f"family: {family}\n\n{bundle[:BUNDLE_LIMIT]}"
    with telemetry.tracer().start_as_current_span("review", openinference_span_kind="evaluator") as span:
        span.set_input(user)
        try:
            message, _ = llm.chat([{"role": "system", "content": prompts.get("review")}, {"role": "user", "content": user}],
                                  tools=None)
        except (httpx.HTTPError, LLMError):
            return None
        data = parse(message.get("content") or "")
        if not isinstance(data.get("findings"), list):
            return None
        found = [{"category": f["category"], "file": str(f.get("file", "")), "line": f.get("line"),
                  "inherited": bool(f.get("inherited")), "description": str(f.get("description", ""))}
                 for f in data["findings"] if isinstance(f, dict) and f.get("category") in CATEGORIES]
        span.set_output(json.dumps(found))
        return found
