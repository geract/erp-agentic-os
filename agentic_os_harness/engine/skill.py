"""The skill engine: a run is the jerabot skill itself, launched the way the 2026-12-02 bench launched its jerabot arm
(~/projects/erp-bench-tuning/bench.sh: `claude -p "/jerabot <case>"`, then `OK` on the same session). Same model, same
Claude Code tools, same SKILL.md: what is left between the two is the model's own run-to-run variance.

Only with AGENT_ENGINE=skill, or to resume an episode it recorded: it is the reference the step engine (engine/loop.py,
the default) is tuned against, not a replacement for it. On that bench the step engine matched the skill on 7 of 30 cases."""
import hashlib
import json
import os
import shlex
import signal
import subprocess
import tempfile
import time
import uuid

from opentelemetry import trace
from opentelemetry.trace import format_span_id, format_trace_id
from phoenix.otel import using_session

from agentic_os_harness import layout, telemetry
from agentic_os_harness.engine.backends import claude_bin
from agentic_os_harness.memory import episodic

# bench.sh's CPATH: the skill's Bash tool finds ruby, node and uv where the user's own login shell does.
CLEAN_PATH = "/opt/homebrew/bin:{home}/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin"
APPROVE = "OK"  # the word bench.sh sends the jerabot arm after its first turn
MAX_TURNS = 6  # a plan revised this many times in one process is left for the user's next --resume


def clean_env() -> dict[str, str]:
    """The environment bench.sh gives the skill (`env -i …`): nothing of a launching Claude session (its socket, session
    id, IDE IPC) and none of the harness's own variables reach the child."""
    home = os.environ.get("HOME", os.path.expanduser("~"))
    user = os.environ.get("USER", "")
    env = {"HOME": home, "USER": user, "LOGNAME": user, "SHELL": "/bin/zsh", "TERM": "xterm-256color",
           "LANG": "en_US.UTF-8", "PATH": CLEAN_PATH.format(home=home)}
    if os.environ.get("TMPDIR"):
        env["TMPDIR"] = os.environ["TMPDIR"]
    return env


def is_plan(answer: str, written: list[str]) -> bool:
    """A turn that wrote nothing and closes with a Rollback line is a plan waiting for the user's word (jerabot gate 3:
    every plan carries `Rollback:`; a diagnosis or a refuted presupposition carries none)."""
    return not written and "Rollback:" in answer


def snapshot(root) -> dict[str, tuple[str, str]]:
    """Every path git sees changed under the root, with its status and a hash of its bytes: what a turn wrote is what
    differs between the snapshot before it and the one after. The profile's noise (api/coverage/, rewritten by every
    `rails test`) is never the skill's change."""
    noise = tuple((layout.profile().tables.get("evals") or {}).get("noise") or ())
    done = subprocess.run(["git", "-C", str(root), "status", "--porcelain=v1", "-z", "-uall"],
                          capture_output=True, text=True)
    if done.returncode:
        return {}
    found, entries = {}, iter(done.stdout.split("\0"))
    for entry in entries:
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        if "R" in status or "C" in status:
            next(entries, None)  # a rename carries its old path in the next field
        if noise and path.startswith(noise):
            continue
        file = os.path.join(str(root), path)
        digest = hashlib.sha1(open(file, "rb").read()).hexdigest() if os.path.isfile(file) else "absent"
        found[path] = (status, digest)
    return found


def changed(before: dict, after: dict) -> tuple[list[str], list[str]]:
    """(written, created) between two snapshots."""
    written = sorted(p for p in before.keys() | after.keys() if before.get(p, ("", ""))[1] != after.get(p, ("", ""))[1])
    created = [p for p in written if after.get(p, ("", ""))[0] == "??" and p not in before]
    return written, created


class SkillEngine:
    """The same contract as engine.loop.Engine for cli.py: run() returns the episode, wait() blocks on nothing."""

    def __init__(self, on_event=None, defer_postmortem=False):
        self.on_event = on_event or (lambda kind, text: None)
        self.session = str(uuid.uuid4())
        self.skill = os.environ.get("AGENT_SKILL", "jerabot")
        self.model = os.environ.get("AGENT_MODEL", "opus")
        self.effort = os.environ.get("AGENT_EFFORT", "high")
        self.timeout = int(os.environ.get("AGENT_SKILL_TIMEOUT", "3600"))

    def wait(self):
        pass

    def run(self, instruction: str, resume: dict | None = None, approve: bool = True, approval=None, on_planned=None) -> dict:
        """approve=True sends OK to a plan at once (--yes); with `approval` (a callable taking the trace id) the planned
        episode is recorded, handed to `on_planned` and the user's word is waited for; with neither the run ends as
        planned and --resume <trace> continues the same skill session."""
        prior = resume if resume and resume.get("family") == "skill" else None
        with using_session(self.session), telemetry.tracer().start_as_current_span(
                "run", context=self._parent(prior), openinference_span_kind="agent") as span:
            span.set_input(instruction)
            task = self._task(instruction, prior)
            try:
                episode = self._converse(task, approve, approval, on_planned)
            except KeyboardInterrupt:
                span.set_attribute("stop_reason", "interrupted")
                self._record(task, "interrupted")
                raise
            span.set_output(f"{episode['result']} ({episode['stop_reason']})")
            span.set_attributes({"family": "skill", "rounds": episode["rounds"], "stop_reason": episode["stop_reason"]})
            return episode

    @staticmethod
    def _parent(prior):
        # The OK continues the run it approves: one trace in Phoenix, as engine/loop.py does for a resumed episode.
        if not prior or not prior.get("span_id"):
            return None
        try:
            ids = int(prior["trace_id"], 16), int(prior["span_id"], 16)
        except ValueError:
            return None
        return trace.set_span_in_context(trace.NonRecordingSpan(trace.SpanContext(
            *ids, is_remote=True, trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED))))

    def _task(self, instruction: str, prior: dict | None) -> dict:
        """What the episode is written from, seeded with the episode a --resume continues."""
        context = trace.get_current_span().get_span_context()
        prior = prior or {}
        first = instruction if not prior else (APPROVE if instruction == prior["instruction"] else instruction)
        return {"trace_id": prior.get("trace_id") or (format_trace_id(context.trace_id) if context.trace_id
                                                       else uuid.uuid4().hex),
                "span_id": format_span_id(context.span_id) if context.span_id else uuid.uuid4().hex[:16],
                "instruction": prior.get("instruction", instruction), "session_id": prior.get("session_id"),
                "words": first if prior else f"/{self.skill} {instruction}",
                "answer": prior.get("answer", ""), "turns": list(prior.get("turns") or []),
                "written": set(prior.get("written") or []), "created": set(prior.get("created") or []),
                "rounds": prior.get("rounds", 0), "duration": prior.get("duration", 0.0), "error": "",
                "tokens_in": prior.get("tokens_in", 0), "tokens_cached": prior.get("tokens_cached", 0),
                "tokens_out": prior.get("tokens_out", 0), "cost_usd": prior.get("cost_usd") or 0.0, "model": self.model}

    def _converse(self, task: dict, approve: bool, approval, on_planned) -> dict:
        self.on_event("note", f"skill engine: /{self.skill} on {self.model} (effort {self.effort})")
        for _ in range(MAX_TURNS):
            written = self._turn(task)
            if task["error"]:
                return self._record(task, "llm error")
            if not is_plan(task["answer"], written):
                return self._record(task, "completed")
            if approve:
                task["words"] = APPROVE
                continue
            planned = self._record(task, "awaiting approval")
            if approval is None:
                self.on_event("note", f"plan ready: nothing written; approve with --resume {task['trace_id'][:8]}")
                return planned
            if on_planned is not None:
                on_planned(planned)
            self.on_event("note", f"plan ready: waiting for approval of trace {task['trace_id'][:8]} (ok, new words, or no); "
                                  f"--resume {task['trace_id'][:8]} builds on if this process ends first")
            answer = approval(task["trace_id"])
            if answer is None:
                self.on_event("note", "no approval: the run ends as planned")
                return planned
            self.on_event("note", "approved: building on in the same session" if answer == "ok" else "plan revision requested")
            task["words"] = APPROVE if answer == "ok" else answer
        return self._record(task, "awaiting approval")

    def _turn(self, task: dict) -> list[str]:
        """One `claude -p` call on the task's session: its answer, bill and the files it changed go into the task."""
        root = layout.root()
        before = snapshot(root)
        started = time.monotonic()
        result, stderr = self._call(root, task["words"], task["session_id"])
        seconds = time.monotonic() - started
        written, created = changed(before, snapshot(root))
        task["written"].update(written)
        task["created"].update(created)
        task["duration"] += seconds
        if result is None or result.get("is_error"):
            task["error"] = (result or {}).get("result") or stderr[-600:] or "claude gave no result"
            return written
        usage = result.get("usage") or {}
        task["session_id"] = result.get("session_id") or task["session_id"]
        task["answer"] = result.get("result") or ""
        task["rounds"] += result.get("num_turns") or 0
        task["tokens_in"] += sum(usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                           "cache_read_input_tokens"))
        task["tokens_cached"] += usage.get("cache_read_input_tokens", 0)
        task["tokens_out"] += usage.get("output_tokens", 0)
        task["cost_usd"] += result.get("total_cost_usd") or 0.0
        task["model"] = next(iter(result.get("modelUsage") or {}), task["model"])
        # Whether a turn wrote before the user's OK is in the record: the skill's gate 3 forbids it.
        task["turns"].append({"words": task["words"], "seconds": round(seconds, 1), "num_turns": result.get("num_turns"),
                              "written": written})
        self.on_event("note", f"turn {len(task['turns'])}: {result.get('num_turns')} tool turns, {seconds:.0f}s, "
                              f"{len(written)} files changed")
        return written

    def _call(self, root, words: str, session: str | None) -> tuple[dict | None, str]:
        """bench.sh's claude_in: a clean login shell, cd to the root, claude -p with the arm's flags."""
        flags = ["--model", self.model, "--effort", self.effort, "--output-format", "stream-json", "--verbose",
                 "--dangerously-skip-permissions"] + (["--resume", session] if session else [])
        command = (f"cd {shlex.quote(str(root))} && {shlex.quote(os.environ.get('CLAUDE_BIN') or claude_bin())} "
                   f"-p {shlex.quote(words)} " + " ".join(shlex.quote(f) for f in flags))
        with tempfile.TemporaryFile("w+") as err:
            proc = subprocess.Popen(["/bin/zsh", "-lc", command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=err, text=True, env=clean_env(), start_new_session=True)
            try:
                out, _ = proc.communicate(timeout=self.timeout)
            except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                return None, f"claude timed out after {self.timeout}s"
            err.seek(0)
            stderr = err.read()
        result = None
        for line in out.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue  # a login shell may print before claude does
            if isinstance(event, dict) and event.get("type") == "result":
                result = event
        return result, stderr if result else f"claude exited {proc.returncode}: {stderr}"

    def _record(self, task: dict, stop_reason: str) -> dict:
        result = {"completed": "success", "awaiting approval": "planned"}.get(stop_reason, "stopped")
        status = {"success": "done", "planned": "pending"}.get(result, "failed")
        episode = {
            "trace_id": task["trace_id"], "span_id": task["span_id"], "instruction": task["instruction"],
            "family": "skill", "session_id": task["session_id"], "answer": task["answer"], "turns": task["turns"],
            "steps": [{"name": "skill", "goal": f"/{self.skill}", "status": status, "evidence": task["answer"]}],
            "items": [], "understood": None, "result": result, "stop_reason": stop_reason,
            "rounds": task["rounds"], "duration": round(task["duration"], 1), "error": task["error"],
            "replans": {}, "rejections": [], "unchecked": [], "blocked": "", "review": None, "hypothesis": "",
            "recalled": [], "graph_calls": 0, "written": sorted(task["written"]), "created": sorted(task["created"]),
            "commits": [], "render_tested": None, "files_read": [], "ranges_read": [], "gates": {}, "trace": [],
            "lessons": "", "tokens_in": task["tokens_in"], "tokens_cached": task["tokens_cached"],
            "tokens_out": task["tokens_out"], "cost_usd": task["cost_usd"], "model": task["model"],
        }
        episodic.record(episode)
        return episode
