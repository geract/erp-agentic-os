import functools
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass

from agentic_os_harness import layout

EMPTY_OUTPUT_MESSAGE = "The command ran successfully and did not produce any output."
# 300, whole file up to 600 lines (991 of the ERP's 1,006 code files): every extra window is a round, and a
# round re-reads the whole session (trace 619dbe42: ~120k cache-read tokens per round at 100 lines a window).
VIEW_WINDOW = 300
# Lines do not bound a file that is not source. Trace fcbf202c read a minified bundle whole (36 lines, the
# longest 245,474 characters): 834,780 characters, 478,503 tokens, and the live session re-read them every
# round after, $5.12 of the run's $5.43. No line under api/ passes 1,000 characters and 14 of frontend/src
# do (inline SVG paths); the largest of the ERP's 1,007 code files is 75,901 characters, the p99 32,807.
LINE_MAX = 1000
WINDOW_CHARS = 40_000
HEAD_LINES = 60
TAIL_LINES = 40


@functools.cache
def ruby_bin() -> str:
    """The ruby the API pins, else the first on PATH, that can load prism. macOS ships 2.6 without it, so the
    bare name picks an interpreter every extract/ script fails on, and the failure reads as a clean file."""
    seen = []
    # The gems sit under the ruby of api/.ruby-version. A launching shell that carried RBENV_VERSION=4.0.1
    # put another one first on PATH, and bin/rails died in bundler/setup before any test ran (trace 9ecb9e07).
    try:
        pin = str(layout.root() / layout.served("ruby").path / ".ruby-version")
    except LookupError:  # no root set, or a project without a Ruby component: the first ruby on PATH with prism
        pin = ""
    pinned = None
    if os.path.isfile(pin):
        with open(pin) as version:
            pinned = os.path.join(os.environ.get("RBENV_ROOT") or os.path.expanduser("~/.rbenv"),
                                  "versions", version.read().strip(), "bin", "ruby")
    for path in (pinned, shutil.which("ruby"), *(f"{d}/ruby" for d in ("/usr/local/bin", "/opt/homebrew/bin"))):
        if not path or path in seen or not os.access(path, os.X_OK):
            continue
        seen.append(path)
        if subprocess.run([path, "-rprism", "-e", ""], capture_output=True).returncode == 0:
            return path
    raise RuntimeError(f"no ruby with prism found (tried {', '.join(seen) or 'nothing on PATH'}); "
                       "the repo's Ruby tooling cannot run")


def ruby_env() -> dict[str, str]:
    """The environment for a Ruby tool's children. ruby_bin() pins the parent only: Rails runs
    `system("bin/rails db:test:prepare")` when the test schema is stale, bin/rails is `#!/usr/bin/env ruby`, and
    the launching shell's 4.0.1 died loading 4.0.9's bootsnap, so every suite read "Migrations are pending" (trace 839b72d9)."""
    env = {key: value for key, value in os.environ.items() if key != "RBENV_VERSION"}
    env["PATH"] = os.pathsep.join([os.path.dirname(ruby_bin()), env.get("PATH", "")])
    return env


@functools.cache
def node_bin() -> str:
    """The node the graph's TypeScript extractor and the TS parse gate run on. A shell without nvm's PATH
    (a hook, a sandbox) has no `node`, and the graph build then failed outright on 2026-11-04."""
    seen = []
    home = os.path.expanduser("~")
    versions = sorted((f"{home}/.nvm/versions/node/{v}/bin/node" for v in os.listdir(f"{home}/.nvm/versions/node"))
                      if os.path.isdir(f"{home}/.nvm/versions/node") else [], reverse=True)
    for path in (shutil.which("node"), "/opt/homebrew/bin/node", "/usr/local/bin/node", f"{home}/.volta/bin/node", *versions):
        if not path or path in seen or not os.access(path, os.X_OK):
            continue
        seen.append(path)
        return path
    raise RuntimeError("no node binary found (tried PATH, /opt/homebrew/bin, /usr/local/bin, ~/.volta, ~/.nvm); "
                       "the frontend cannot be graphed or parse-checked")


def probe(cmd: list[str], problems: list[str]) -> str:
    """A preflight check that cannot run is not a clean check: an absent binary or a failing
    command must reach `problems`, or an empty stdout reads as "nothing wrong here"."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        problems.append(f"{cmd[0]} could not run ({exc}); preflight cannot clear this machine")
        return ""
    # pgrep exits 1 with no output when nothing matched, which is the answer, not a failure.
    if proc.returncode not in (0, 1) or (proc.returncode == 1 and proc.stderr.strip()):
        problems.append(f"{cmd[0]} exited {proc.returncode}: {proc.stderr.strip()[:200]}")
    return proc.stdout.strip()


def psql_bin() -> str:
    """psql as node_bin() finds node: the shell that launches a run need not carry Postgres on its PATH
    (2026-11-06: six eval rows died in preflight on `psql: No such file`). The bare name stays as the last resort
    so the error names the binary."""
    candidates = (shutil.which("psql"), "/Applications/Postgres.app/Contents/Versions/latest/bin/psql")
    return next((c for c in candidates if c and os.access(c, os.X_OK)), "psql")


@dataclass
class ToolResult:
    ok: bool
    content: str = ""
    error: str = ""
    duration: float = 0.0
    size: int = 0
    timed_out: bool = False

    def render(self) -> str:
        if self.ok:
            return ensure_visible(self.content)
        text = f"ERROR: {self.error}"
        if self.content.strip():
            text += "\n" + self.content
        return text


def ensure_visible(text: str) -> str:
    return text if text.strip() else EMPTY_OUTPUT_MESSAGE


def truncate(text: str, head: int = HEAD_LINES, tail: int = TAIL_LINES) -> str:
    lines = text.splitlines()
    if len(lines) <= head + tail:
        return text
    omitted = len(lines) - head - tail
    return "\n".join(lines[:head] + [f"... {omitted} lines omitted ..."] + lines[-tail:])


def run_command(cmd: list[str], cwd: str, timeout: int, env: dict[str, str] | None = None) -> ToolResult:
    start = time.monotonic()
    # Rails test forks workers: on timeout the whole group must die, or a hung worker keeps a
    # test-database transaction open and every later suite waits on its lock.
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True, env=env)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # What each process was doing is the only clue to a hang: Rails names every worker after the
        # test it runs, and episodes 957f8d7a, 6cb3c8f6 and f78797e4 got nothing but "timed out".
        alive = subprocess.run(["ps", "-o", "pid=,command=", "-g", str(proc.pid)],
                               capture_output=True, text=True).stdout
        os.killpg(proc.pid, signal.SIGKILL)  # SIGTERM did not kill a worker hung in grpc
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:  # a process outside the group still holds the pipes
            proc.wait()
            stdout, stderr = "", ""
        output = truncate(stdout)
        if stderr.strip():
            output += "\n" + truncate(stderr, 5, 5)
        return ToolResult(False, content=f"{output}\nStill running at the timeout:\n{alive}",
                          error=f"{cmd[0]} timed out after {timeout}s",
                          duration=time.monotonic() - start, size=len(stdout) + len(stderr), timed_out=True)
    except BaseException:
        # An interrupt leaves the workers behind: start_new_session put them outside our group,
        # so the signal that reached us never reaches them.
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise
    # Each stream is truncated on its own: Rails test writes the failures and the summary to
    # stdout, and gem deprecation noise on stderr must not push them out of the window.
    output = truncate(stdout)
    if stderr.strip():
        output += "\n" + truncate(stderr, 5, 5)
    return ToolResult(proc.returncode == 0, content=output,
                      error="" if proc.returncode == 0 else f"{cmd[0]} exited {proc.returncode}",
                      duration=time.monotonic() - start, size=len(stdout) + len(stderr))
