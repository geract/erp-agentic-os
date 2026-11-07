import argparse
import json
import os
import re
import signal
import sys
from pathlib import Path

# A file as the model cites it: the path the tools printed, or only its name ("PosTerminal.tsx").
PATH = r"[\w-]+(?:[./][\w-]+)*\.[A-Za-z]\w*"
SPAN = r"\d+(?:-\d+)?"
# One cite, with or without its file: "x.rb:40 ...; :87-89 ..." means x.rb both times (trace 03895bd5).
# Not right after "[": a cite the model already wrote as a link keeps that link. The spans that follow
# belong to the same file ("x.rb:156-162, 323-349)") only up to a separator or the closing bracket:
# in "x.rb:40, 2 rows" the 2 is a count.
MORE = rf"(?:,\s?:?{SPAN}(?=\s*[,;)\]]|\.?\s*$))*"
CITE = re.compile(rf"(?<![\w/.\[-])({PATH})?:({SPAN})({MORE})")
# A cite the model wrapped in backticks: linked inside them, Markdown would print the link's source.
CODED = re.compile(rf"`((?:{PATH})?:{SPAN}(?:,\s?:?{SPAN})*)`")
# The labels of the plan / report shape (planner.PLAN_REPORT), as the model writes them: "**Goal:**", "Discarded:".
SECTION = re.compile(r"^\*{0,2}(Goal|Prior art|Discarded):?\*{0,2}:?\s*")
NUMBERED = re.compile(r"\d+\.\s")


def read_paths(episode: dict) -> set[str]:
    paths = set()
    for message in episode.get("trace") or []:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != "read_file":
                continue
            try:
                paths.add(json.loads(function.get("arguments") or "{}")["path"])
            except (ValueError, KeyError, TypeError):
                continue  # arguments the model garbled named no file
    return paths


class Linker:
    """Markdown links for the cites of one step's evidence, each resolved to the file it means."""

    def __init__(self, paths: set[str]):
        # "components/X.tsx" beside "frontend/src/components/X.tsx" is one file named twice.
        self.paths = {path for path in paths if not any(other.endswith("/" + path) for other in paths)}
        self.current = None

    def link(self, line: str) -> str:
        # A ":17" takes the file of the cite before it on the same line, and shows that file's name:
        # in prose a bare line number says nothing. On a line that names no file it stays as written.
        self.current = None
        return CITE.sub(self._link, line)

    def _link(self, cite: re.Match) -> str:
        name, span, more = cite.groups()
        if name:
            hits = [path for path in self.paths if path == name or path.endswith("/" + name)]
            # Two files of that name, or none the run saw: no link beats a link to the wrong file.
            self.current = hits[0] if len(hits) == 1 else None
        if not self.current:
            return cite.group(0)
        return self._span(span) + re.sub(SPAN, lambda extra: self._span(extra.group(0)), more.replace(":", ""))

    def _span(self, span: str) -> str:
        first, _, last = span.partition("-")
        return f"[{self.current.rsplit('/', 1)[-1]}:{span}]({self.current}#L{first}{'-L' + last if last else ''})"


def interrupt_on_signals():
    # SIGHUP (the terminal window was closed) and SIGTERM end Python without running finally or
    # atexit: run 4d2f9733571b left no episode and no exported span. As KeyboardInterrupt they unwind.
    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, _raise_interrupt)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def load_env():
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def printer(kind: str, text: str):
    print(f"[{kind}] {text}", flush=True)


def render_answer(episode: dict) -> str:
    # The model's own Markdown, because the answer is read in a chat that renders it, with every cite
    # a link to its line. Rebuilt here as a table per topic, an explanation read as a file index (trace
    # 2ab51d7e: 93 claims in 17 broken tables); as numbered text, 57 fragments of which 17 named no
    # file (trace 03895bd5). ANSI colour never survived `nohup > log`.
    # Only the last finished step's evidence: printed one under the other as "## reproduce … ## verify", trace
    # 0d3684f7's answer opened with 47 unrelated suite errors and said the fix twice. The rest is the gate's.
    done = [step for step in episode["steps"] if step.get("evidence") and step.get("status", "done") == "done"]
    if not done:
        return ""
    evidence = done[-1]["evidence"]
    linker = Linker(read_paths(episode) | {path for path in re.findall(PATH, evidence) if "/" in path})
    # The plan / report shape (gates._report_shape's mark): run 6f26f9ac printed Goal, Prior art, five steps and
    # Discarded as one block. Each label becomes a heading with a blank line around it, the steps get one too.
    report = "**Goal:**" in evidence
    out = [evidence_line(episode), ""]
    code = False
    headed = False
    for line in evidence.splitlines():
        fence = line.lstrip().startswith("```")
        code ^= fence
        if code or fence or not line.strip():
            out.append(line)
            continue
        line = linker.link(CODED.sub(r"\1", line))
        section = SECTION.match(line) if report else None
        if section:
            out += [""] * (out[-1] != "") + [f"## {section.group(1)}", ""]
            line = line[section.end():]
            if not line:
                continue
        elif report and NUMBERED.match(line):
            if not headed:
                out += [""] * (out[-1] != "") + ["## Steps"]
                headed = True
            out += [""] * (out[-1] != "")
        # Two trailing spaces are a Markdown line break: with bare newlines run 45f7691c printed
        # as one paragraph. Code blocks and blank lines pass as they are.
        out.append(line + "  ")
    return "\n".join(out) + "\n\n" + "\n\n".join(footer_lines(episode))


def evidence_line(episode: dict) -> str:
    """What the harness itself counted, above the model's text: jerabot's `Evidence:` line."""
    gates = episode.get("gates") or {}
    return (f"Evidence: {len(episode.get('files_read') or read_paths(episode))} files read · "
            f"{len(episode.get('written') or [])} written · graph calls {episode.get('graph_calls', 0)} · gates: "
            + ("; ".join(f"{name} {said}" for name, said in gates.items()) if gates else "none run"))


def footer_lines(episode: dict) -> list[str]:
    """Files, Rollback, Verify and Unchecked, computed from the episode: the model never writes a rollback command."""
    from agentic_os_harness import layout
    from agentic_os_harness.tools import git
    written = episode.get("written") or []
    created = set(episode.get("created") or [])
    read = [p for p in (episode.get("files_read") or sorted(read_paths(episode))) if p not in written]
    planned = episode.get("result") == "planned"
    files = [f"written: {', '.join(written)}"] if written else []
    files += [f"read: {', '.join(read)}"] if read else []
    lines = ["**Files:** " + (" · ".join(files) or "none")]
    if written:
        per_repo: dict[str, list[str]] = {}
        for path in written:
            if path in created:
                continue
            found = git.repo_for(path)
            per_repo.setdefault(str(found[1]) if found else "?", []).append(found[2] if found else path)
        undo = [f"git -C {repo} checkout -- {' '.join(paths)}" for repo, paths in per_repo.items()]
        undo += [f"rm {' '.join(sorted(created))}"] if created else []
        lines.append("**Rollback:** `" + " && ".join(undo) + "`")
    else:
        lines.append("**Rollback:** nothing written" + (" yet" if planned else ""))
    gates = episode.get("gates") or {}
    if planned:
        lines.append(f"**Verify:** after the build, the gates of what it writes: {layout.API_DIR}/ suite, rubocop and "
                     f"self_check; {layout.FRONTEND_DIR}/ tsc and eslint, vitest where installed")
    else:
        lines.append("**Verify:** " + ("; ".join(f"{name}: {said}" for name, said in gates.items()) if gates else "no gate ran"))
    unchecked = list(episode.get("unchecked") or [])
    if any("vitest is not installed" in said for said in gates.values()):
        unchecked.append("vitest is not installed: no frontend test ran")
    if any(layout.in_frontend(p) for p in written):
        unchecked.append("the screen was not rendered")
    if episode.get("result") == "stopped":
        unchecked.append(f"stopped ({episode.get('stop_reason')})")
    if planned:
        unchecked.append("nothing built yet: approve with --resume " + episode.get("trace_id", "")[:8])
    lines.append("**Unchecked:** " + ("; ".join(unchecked) if unchecked else "none"))
    return lines


def print_answer(episode: dict):
    rendered = render_answer(episode)
    if rendered:
        print("\n" + rendered, flush=True)


def main():
    load_env()
    interrupt_on_signals()
    parser = argparse.ArgumentParser(prog="agentic-os-harness")
    parser.add_argument("instruction", nargs="*")
    parser.add_argument("--resume", metavar="TRACE",
                        help="continue the recorded episode whose trace id starts with TRACE from its first unfinished step")
    parser.add_argument("--yes", action="store_true",
                        help="build without stopping for approval after the plan step (bug, add, refactor, delete)")
    args = parser.parse_args()
    from agentic_os_harness.engine.loop import Engine
    if args.resume:
        from agentic_os_harness.memory import episodic
        previous = episodic.load(args.resume)
        if previous is None:
            sys.exit(f"no recorded episode has a trace id starting with {args.resume}")
        instruction = " ".join(args.instruction) or previous["instruction"]
        if instruction == previous["instruction"] and all(s["status"] in ("done", "skipped") for s in previous["steps"]):
            sys.exit(f"episode {previous['trace_id'][:8]} already completed; "
                     "pass a new instruction after --resume to continue it")
    elif args.instruction:
        instruction, previous = " ".join(args.instruction), None
    else:
        repl()
        return
    # The lesson is written for the next run, and the reader was waiting on it: 13.8 s of trace fcbf202c's
    # 146.4 s passed between the last step and the answer. Deferred, it runs while the answer is read.
    engine = Engine(on_event=printer, defer_postmortem=True)
    episode = engine.run(instruction, resume=previous, approve=args.yes)
    printer("note", f"answer ready, trace {episode['trace_id']}")
    print_answer(episode)
    engine.wait()
    print("\n" + closing_lines(episode))
    sys.exit(0 if episode["result"] in ("success", "planned") else 1)


def closing_lines(episode: dict) -> str:
    # The engine's note prints above the answer and marks where it starts. Repeated here, the trace id
    # sits beside the bill: run e21bf786 had 36 lines of answer between the two.
    return f"[note] episode recorded, trace {episode['trace_id']}\n{result_line(episode)}"


def result_line(episode: dict) -> str:
    # "tokens 1072880+18434" read as a million tokens of files; 895,978 were cache reads at a tenth of the
    # price and the run cost $1.94 (trace 619dbe42). The bill is what the line says now.
    cached = episode.get("tokens_cached") or 0
    cost = episode.get("cost_usd")
    return (f"result: {episode['result']} ({episode['stop_reason']}) "
            f"after {episode['rounds']} rounds, {episode['duration']}s, "
            f"tokens {episode['tokens_in'] - cached} new + {cached} cached, out {episode['tokens_out']}, "
            + (f"${cost:.2f}" if cost is not None else "$?"))


def repl():
    import readline  # noqa: F401 - line editing and history for input()
    from agentic_os_harness.engine.loop import Engine
    print("agentic-os-harness REPL - /diff /reset /quit")
    engine = Engine(on_event=printer)
    while True:
        try:
            line = input("agentic-os-harness> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line == "/quit":
            return
        if line == "/reset":
            engine = Engine(on_event=printer)
            print("session reset")
            continue
        if line == "/diff":
            from agentic_os_harness.tools import git
            print(git.git_status().content)
            continue
        episode = engine.run(line)
        print_answer(episode)
        print(f"result: {episode['result']} ({episode['stop_reason']})")


if __name__ == "__main__":
    main()
