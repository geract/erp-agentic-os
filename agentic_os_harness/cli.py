import argparse
import os
import signal
import sys
import time

from agentic_os_harness import layout
from agentic_os_harness.render import (CITE, CODED, ICON, MORE, NOT_GREEN, NUMBERED, PATH, SECTION, SPAN, Linker,  # noqa: F401 - re-exported
                                       closing_lines, evidence_line, footer_lines, item_lines, print_answer, read_in_part,
                                       read_only, read_paths, render_answer, result_line, rollback_text, summary_lines,
                                       verify_text)
from agentic_os_harness.tools.format import probe, psql_bin

# Where the user's word on a plan lands while the run waits for it (wait_for_approval): var/approvals/<trace8>.
APPROVALS = layout.state() / "approvals"
YES = {"ok", "okay", "yes", "y", "si", "sí", "dale", "adelante", "implementa", "implementar", "go", "approve", "approved",
       "build", "procede", "va"}
NO = {"no", "cancel", "cancela", "stop", "para", "alto"}


def interrupt_on_signals():
    # SIGHUP (the terminal window was closed) and SIGTERM end Python without running finally or
    # atexit: run 4d2f9733571b left no episode and no exported span. As KeyboardInterrupt they unwind.
    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, _raise_interrupt)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def load_env():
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


def engine_class(previous: dict | None):
    """AGENT_ENGINE: `steps` (default) is the step engine; `skill` runs the jerabot skill itself (engine/skill.py), the
    reference the step engine is tuned against. A resume stays on the engine that recorded the episode."""
    from agentic_os_harness.engine.loop import Engine
    from agentic_os_harness.engine.skill import SkillEngine
    if previous is not None:
        return SkillEngine if previous.get("family") == "skill" else Engine
    return SkillEngine if os.environ.get("AGENT_ENGINE", "steps") == "skill" else Engine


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
    engine = engine_class(previous)(on_event=printer, defer_postmortem=True)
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
