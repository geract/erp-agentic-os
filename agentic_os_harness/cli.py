import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

from agentic_os_harness.tools.format import probe, psql_bin

# A gate line that is not a verdict on green code: red counts, a runner that exited, a tool that never ran. Not a tool
# that exited over offences the gate judged old ("ruby exited 1; 0 new in the files this run wrote", tracking._track).
# Nor a suite whose red the gate measured as there before the run ("failures=1 errors=0; 0 new (already red …)").
NOT_GREEN = re.compile(r"(?:failures|errors)=[1-9](?![^\n]*; 0 new)|env exited \d|exited \d+(?![^\n]*; 0 new in the files)|"
                       r"could not run|"
                       r"not installed|No such file|command not found|timed out|the suite is red")

# Where the user's word on a plan lands while the run waits for it (wait_for_approval): var/approvals/<trace8>.
APPROVALS = Path(__file__).resolve().parents[1] / "var" / "approvals"
YES = {"ok", "okay", "yes", "y", "si", "sí", "dale", "adelante", "implementa", "implementar", "go", "approve", "approved",
       "build", "procede", "va"}
NO = {"no", "cancel", "cancela", "stop", "para", "alto"}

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
SECTION = re.compile(r"^\*{0,2}(Goal|Prior art|Risks|Discarded):?\*{0,2}:?\s*")
NUMBERED = re.compile(r"\d+\.\s")
# One fixed icon per section, the same as in the jerabot plan: a reader with ADHD finds a section by its mark.
ICON = {"Goal": "🎯", "Prior art": "🔁", "Risks": "🚧", "Steps": "🪜", "Discarded": "✂️"}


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
    from agentic_os_harness import layout
    for key, value in layout.env_file().items():
        os.environ.setdefault(key, value)


def printer(kind: str, text: str):
    print(f"[{kind}] {text}", flush=True)


def preflight() -> tuple[list[str], list[str]]:
    """What every run needs, checked before a token is spent: the claude binary and Phoenix (prompts.get is the first
    call), then what the profile lists under [[preflight]] (the ERP: Postgres for the suite, api/.env for its secrets)
    are problems that end the process; tooling a component lacks is a warning from its adapter, because a run that
    writes nothing there owes none of its gates. 21 of 373 recorded episodes died on one of these after the plan was
    read; run b1a595b7 wrote two vitest tests nobody could run."""
    import httpx
    from agentic_os_harness import layout
    from agentic_os_harness.engine.backends import claude_bin
    problems, warnings = [], []
    if not os.access(claude_bin(), os.X_OK):
        problems.append(f"claude not runnable: {claude_bin()} (set CLAUDE_BIN or put claude on PATH)")
    endpoint = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006")
    try:
        httpx.get(endpoint, timeout=1)
    except httpx.HTTPError as exc:
        problems.append(f"phoenix unreachable at {endpoint} ({type(exc).__name__}): start it with `phoenix serve`")
    root = os.environ.get("AGENT_ROOT") or os.environ.get("ERP_ROOT", "")
    for needed in layout.profile().tables.get("preflight") or []:
        if needed.get("cmd"):
            before = len(problems)
            # psql is found the way psql_bin finds it: the launching shell need not carry Postgres on its PATH.
            probe([psql_bin() if needed["cmd"][0] == "psql" else needed["cmd"][0], *needed["cmd"][1:]], problems)
            if len(problems) > before and needed.get("label"):
                problems[-1] = f"{needed['label']}: " + problems[-1]
        if needed.get("file") and not os.path.isfile(os.path.join(root, needed["file"])):
            problems.append(f"{os.path.join(root, needed['file'])} missing: {needed.get('why', 'the project needs it')}")
    for component in layout.components():
        said = getattr(layout.adapter(component), "preflight", None)
        warnings += said(component) if said else []
    return problems, warnings


def wait_for_approval(trace_id: str) -> str | None:
    """The user's word on the plan, read from var/approvals/<trace8> when it appears: "ok" for an approval (YES, in
    either language), None for a refusal or when AGENT_APPROVAL_WAIT seconds pass, else the words as a plan revision.
    The build then continues in the plan's own session: run 80f36044's build, a second process, re-read 10 of the
    plan's files over 7 rounds before its first edit."""
    APPROVALS.mkdir(parents=True, exist_ok=True)
    target = APPROVALS / trace_id[:8]
    deadline = time.monotonic() + int(os.environ.get("AGENT_APPROVAL_WAIT", "3600"))
    while time.monotonic() < deadline:
        if target.exists():
            words = target.read_text().strip()
            target.unlink()
            lowered = words.lower().rstrip(".!")
            if not words or lowered in YES:
                return "ok"
            if lowered in NO:
                return None
            return words
        time.sleep(2)
    return None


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
    if report:
        out += summary_lines(episode, evidence) + [""]
    if episode.get("understood"):
        # The harness's reading of the instruction, above the plan: a wrong reading is corrected on the first
        # plan, not the third (49125e2c → 8ed23ed6 → 3d14e304).
        from agentic_os_harness.engine import planner
        out += ["**Understood:** " + planner.understood_line(episode["understood"]) + "  ", ""]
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
            out += [""] * (out[-1] != "") + [f"## {ICON[section.group(1)]} {section.group(1)}", ""]
            line = line[section.end():]
            if not line:
                continue
        elif report and NUMBERED.match(line):
            if not headed:
                out += [""] * (out[-1] != "") + [f"## {ICON['Steps']} Steps"]
                headed = True
            out += [""] * (out[-1] != "")
        # Two trailing spaces are a Markdown line break: with bare newlines run 45f7691c printed
        # as one paragraph. Code blocks and blank lines pass as they are.
        out.append(line + "  ")
    return "\n".join(out) + "\n\n" + "\n\n".join(footer_lines(episode))


def evidence_line(episode: dict) -> str:
    """What the harness itself counted, above the model's text: jerabot's `Evidence:` line."""
    gates = episode.get("gates") or {}
    # Ranges too: run ef572e63 said 5 files read of the 10 its log shows.
    read = set(episode.get("files_read") or []) | set(episode.get("ranges_read") or []) or read_paths(episode)
    return (f"Evidence: {len(read)} files read · "
            f"{len(episode.get('written') or [])} written · graph calls {episode.get('graph_calls', 0)} · gates: "
            + ("; ".join(f"{name} {said}" for name, said in gates.items()) if gates else "none run"))


def summary_lines(episode: dict, evidence: str) -> list[str]:
    """Five lines read alone before the plan or report they sum up (jerabot SKILL.md "How the plan is drawn")."""
    goal = next((line.split("**Goal:**", 1)[1].strip() for line in evidence.splitlines() if "**Goal:**" in line), "")
    written = episode.get("written") or []
    # The items the report accounts for, so this line and **Items:** never disagree; a step that names no file is a check.
    items = episode.get("items") or []
    closing = sum(1 for i in items if i.get("status") == "gate")
    steps = (sum(1 for i in items if i.get("status") not in ("gate", "skipped")) if items
             else sum(1 for line in evidence.splitlines() if NUMBERED.match(line)))
    return ["```", f"Goal:      {goal}",
            f"Files:     {len(written)} written · {len(read_only(episode)) + len(read_in_part(episode))} read",
            f"Steps:     {steps}" + (f" + {closing} closing check{'s' if closing > 1 else ''}" if closing else ""),
            f"Rollback:  {rollback_text(episode)}", f"Verify:    {verify_text(episode)}", "```"]


def read_only(episode: dict) -> list[str]:
    written = episode.get("written") or []
    return [p for p in (episode.get("files_read") or sorted(read_paths(episode))) if p not in written]


def read_in_part(episode: dict) -> list[str]:
    """Files seen only as an outline or a range: the report does not claim to have read them whole."""
    return sorted(set(episode.get("ranges_read") or []) - set(episode.get("files_read") or [])
                  - set(episode.get("written") or []))


def rollback_text(episode: dict) -> str:
    """The command that undoes what the run wrote, computed from the episode: the model never writes it."""
    from agentic_os_harness.tools import git
    written = episode.get("written") or []
    if not written:
        return "nothing written" + (" yet" if episode.get("result") == "planned" else "")
    commits = episode.get("commits") or []
    if commits:
        # Run b7162acf's commit report said `checkout -- … && rm <tests>` of a clean tree: nothing to check out, and
        # the rm deleted two committed files. Committed, the undo is a revert, newest first.
        found = git.repo_for(written[0])
        repo = str(found[1]) if found else "?"
        return f"git -C {repo} revert --no-edit {' '.join(reversed(commits))}"
    created = set(episode.get("created") or [])
    per_repo: dict[str, list[str]] = {}
    for path in written:
        if path in created:
            continue
        found = git.repo_for(path)
        per_repo.setdefault(str(found[1]) if found else "?", []).append(found[2] if found else path)
    undo = [f"git -C {repo} checkout -- {' '.join(paths)}" for repo, paths in per_repo.items()]
    undo += [f"rm {' '.join(sorted(created))}"] if created else []
    return " && ".join(undo)


def verify_text(episode: dict) -> str:
    from agentic_os_harness import layout
    if episode.get("result") == "planned":
        return (layout.profile().tables.get("plan") or {}).get("verify") or (
            "after the build, the gates of what it writes: " + "; ".join(
                f"{c.path or c.name}/ {', '.join(check.label for check in layout.checks(c.name))}"
                for c in layout.components() if layout.checks(c.name)))
    gates = episode.get("gates") or {}
    return "; ".join(f"{name}: {said}" for name, said in gates.items()) if gates else "no gate ran"


def footer_lines(episode: dict) -> list[str]:
    """Files, Rollback, Verify and Unchecked, each behind the icon its section has in the plan."""
    from agentic_os_harness.engine.planner import WRITING_FAMILIES
    written = episode.get("written") or []
    read = read_only(episode)
    planned = episode.get("result") == "planned"
    files = [f"written: {', '.join(written)}"] if written else []
    files += [f"read: {', '.join(read)}"] if read else []
    files += [f"read in part: {', '.join(part)}"] if (part := read_in_part(episode)) else []
    lines = ["📁 **Files:** " + (" · ".join(files) or "none")]
    lines += item_lines(episode)
    lines.append("↩️ **Rollback:** " + (f"`{rollback_text(episode)}`" if written else rollback_text(episode)))
    gates = episode.get("gates") or {}
    lines.append("✅ **Verify:** " + verify_text(episode))
    unchecked = list(episode.get("unchecked") or [])
    if any("vitest is not installed" in said for said in gates.values()):
        unchecked.append("vitest is not installed: no frontend test ran")
    if episode.get("render_tested") is False:
        unchecked.append("the screen was not rendered: a written view has no test that renders it")
    if episode.get("result") == "stopped":
        unchecked.append(f"stopped ({episode.get('stop_reason')})")
    if episode.get("result") == "paused":
        unchecked.append(f"{episode.get('stop_reason')}: continue with --resume " + episode.get("trace_id", "")[:8])
    if episode.get("blocked"):
        unchecked.append(episode["blocked"])
    if planned:
        unchecked.append("nothing built yet: approve with --resume " + episode.get("trace_id", "")[:8])
    lines.append("⚠️ **Unchecked:** " + ("; ".join(unchecked) if unchecked else "none"))
    if written and episode.get("result") == "success" and episode.get("family") in WRITING_FAMILIES:
        # The build is done and nothing is in git: the user says which way, and the answer is the next --resume.
        # Not with a gate that is red or never ran, nor without a review: run b1a595b7 was offered commits over
        # "ruby exited 1", "tsc could not run" and "Review: unavailable".
        trace = episode.get("trace_id", "")[:8]
        not_ready = [f"{name}: {said}" for name, said in gates.items() if NOT_GREEN.search(said)]
        if episode.get("review", []) is None and os.environ.get("AGENT_REVIEW", "on") != "off":
            not_ready.append("review unavailable")
        if not_ready:
            lines.append(f"**Next:** not ready for commits: {'; '.join(not_ready)} → `--resume {trace}`")
        else:
            lines.append(f"**Next:** commits on the current branch → `--resume {trace} commits` · pull request → "
                         f"`--resume {trace} pr`")
    return lines


def item_lines(episode: dict) -> list[str]:
    """The approved plan's items: how many are done, which were deferred and why, which wait for --resume, and,
    before the build, the budget they size (the user judges it before approving)."""
    from agentic_os_harness.engine.budget import BASE_ROUNDS, ROUNDS_PER_ITEM, SECONDS_PER_ROUND
    items = [i for i in episode.get("items") or [] if i.get("status") not in ("gate", "skipped")]
    if not items:
        return []
    done = sum(1 for i in items if i["status"] == "done")
    deferred = [f"{i['n']} ({i['reason']})" for i in items if i["status"] == "deferred"]
    pending = [str(i["n"]) for i in items if i["status"] == "pending"]
    lines = [f"**Items:** done {done}/{len(items)}" + (" · deferred: " + "; ".join(deferred) if deferred else "")]
    if episode.get("result") == "planned":
        rounds = BASE_ROUNDS + ROUNDS_PER_ITEM * len(items)
        lines.append(f"**Budget:** {len(items)} items → up to {rounds} more rounds, ~{round(rounds * SECONDS_PER_ROUND / 60)} min "
                     "at the measured pace")
    elif pending:
        lines.append(f"**Pending:** {', '.join(pending)} — continue with `--resume {episode.get('trace_id', '')[:8]}`")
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
    parser.add_argument("--no-wait", action="store_true",
                        help="end the process after the plan instead of waiting for var/approvals/<trace> (--resume builds on)")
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
                     "pass a new instruction after --resume to continue it (commits or pr after a build)")
    elif args.instruction:
        instruction, previous = " ".join(args.instruction), None
    else:
        repl()
        return
    problems, warnings = preflight()
    for warning in warnings:
        printer("note", f"preflight: {warning}")
    if problems:
        sys.exit("preflight failed, nothing run:\n  " + "\n  ".join(problems))
    # With its warnings counted: run 4dd8ee02 read "pauses at the gates", then a bare "preflight ok".
    printer("note", "preflight ok" + (f" ({len(warnings)} warning{'s' if len(warnings) > 1 else ''})" if warnings else ""))
    # The lesson is written for the next run, and the reader was waiting on it: 13.8 s of trace fcbf202c's
    # 146.4 s passed between the last step and the answer. Deferred, it runs while the answer is read.
    engine = Engine(on_event=printer, defer_postmortem=True)
    shown: list[dict] = []

    def announce(episode: dict):
        # The answer prints before the deferred lesson is waited on; a plan prints while the run waits for the
        # approval, and the result line below it is what the log reader waits for (the process stays alive).
        printer("note", f"answer ready, trace {episode['trace_id']}")
        print_answer(episode)
        engine.wait()
        print("\n" + closing_lines(episode), flush=True)
        shown.append(episode)
    approval = None if args.yes or args.no_wait else wait_for_approval
    episode = engine.run(instruction, resume=previous, approve=args.yes, approval=approval, on_planned=announce)
    if not shown or shown[-1] is not episode:
        announce(episode)
    sys.exit(0 if episode["result"] in ("success", "planned", "paused") else 1)


def closing_lines(episode: dict) -> str:
    # The engine's note prints above the answer and marks where it starts. Repeated here, the trace id
    # sits beside the bill: run e21bf786 had 36 lines of answer between the two.
    return f"[note] episode recorded, trace {episode['trace_id']}\n{result_line(episode)}"


def result_line(episode: dict) -> str:
    # "tokens 1072880+18434" read as a million tokens of files; 895,978 were cache reads at a tenth of the
    # price and the run cost $1.94 (trace 619dbe42). The bill is what the line says now.
    cached = episode.get("tokens_cached") or 0
    cost = episode.get("cost_usd")
    # A pause already says so in its reason: "paused (paused (gates: …))" read as two pauses (run 4dd8ee02).
    reason = episode["stop_reason"]
    outcome = reason if reason.startswith(f"{episode['result']} (") else f"{episode['result']} ({reason})"
    return (f"result: {outcome} "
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
        print(closing_lines(episode))


if __name__ == "__main__":
    main()
