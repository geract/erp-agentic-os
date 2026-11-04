import argparse
import os
import signal
import sys
from pathlib import Path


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


def main():
    load_env()
    interrupt_on_signals()
    parser = argparse.ArgumentParser(prog="agentic-os-harness")
    parser.add_argument("instruction", nargs="*")
    parser.add_argument("--resume", metavar="TRACE",
                        help="continue the recorded episode whose trace id starts with TRACE from its first unfinished step")
    args = parser.parse_args()
    from agentic_os_harness.engine.loop import Engine
    if args.resume:
        from agentic_os_harness.memory import episodic
        previous = episodic.load(args.resume)
        if previous is None:
            sys.exit(f"no recorded episode has a trace id starting with {args.resume}")
        episode = Engine(on_event=printer).run(previous["instruction"], resume=previous)
    elif args.instruction:
        episode = Engine(on_event=printer).run(" ".join(args.instruction))
    else:
        repl()
        return
    print(f"\nresult: {episode['result']} ({episode['stop_reason']}) "
          f"after {episode['rounds']} rounds, {episode['duration']}s, "
          f"tokens {episode['tokens_in']}+{episode['tokens_out']}")
    sys.exit(0 if episode["result"] == "success" else 1)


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
        print(f"result: {episode['result']} ({episode['stop_reason']})")


if __name__ == "__main__":
    main()
