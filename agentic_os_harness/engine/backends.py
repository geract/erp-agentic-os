import functools
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx
from openinference.instrumentation import get_llm_invocation_parameter_attributes
from opentelemetry import trace
from phoenix.otel import SpanAttributes

from agentic_os_harness import telemetry
from agentic_os_harness.memory import working

ROOT = Path(__file__).resolve().parents[2]


@functools.cache
def claude_bin() -> str:
    """The claude binary, as format.ruby_bin finds ruby: CLAUDE_BIN, then PATH, then where the installer puts it. The
    bare name depends on the launching shell's PATH, and 19 recorded runs died on `[Errno 2] No such file: 'claude'`."""
    if os.environ.get("CLAUDE_BIN"):
        return os.environ["CLAUDE_BIN"]
    home = os.path.expanduser("~")
    for path in (shutil.which("claude"), f"{home}/.local/bin/claude", "/opt/homebrew/bin/claude", "/usr/local/bin/claude"):
        if path and os.access(path, os.X_OK):
            return path
    return "claude"
# Characters a live session has been sent before the next step boundary restarts it on the compacted transcript:
# about 50k tokens. Run b7162acf's build ended at 117k tokens a call, 2.89M cache-read tokens over the task.
REBASE_CHARS = 200_000

RESULT_LABEL = "tool result:"
# Measured on the locate step of trace 878d3cd9: one call per round took 34 rounds and 1.6M input
# tokens; letting independent calls travel together took 9 rounds and 214k for the same 14 files.
CALL_RULE = ("To use a tool, write exactly <function=NAME{json arguments}></function>; only such blocks "
             "are executed. You MAY write several such blocks in one reply when the calls do not depend "
             "on each other; all of them are executed and all their results come back together. "
             "Do not write anything after the last block: tool results come from the tools, never from you. "
             "When the step's goal is met, call finish_step with the evidence.")


def assistant_line(message: dict) -> str:
    """An earlier assistant turn replayed to a rebased session: its text and the calls it made, by name and subject."""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        try:
            args = json.loads(function.get("arguments") or "{}")
        except ValueError:
            args = {}
        subject = next((str(args[k]) for k in ("path", "pattern", "name", "question", "table", "paths") if args.get(k)), "")
        calls.append(f"{function.get('name', '')} {subject}".strip())
    content = (message.get("content") or "").strip()
    return "assistant (earlier turn): " + " ".join(part for part in (content, ", ".join(calls)) if part)


def result_line(message: dict) -> str:
    # Several calls can travel in one round now, so a bare label left N results with nothing saying
    # which call each answered. The label keeps its prefix: cut_fabricated splits on it. The subject
    # (the path, pattern or node asked for) travels too: a compacted read_file is otherwise nameless.
    name = message.get("name")
    subject = message.get("subject")
    return f"{RESULT_LABEL}{' ' + name if name else ''}{' ' + subject if name and subject else ''}\n{message['content']}"


def cli_prompt(messages, tools) -> tuple[str, str]:
    system = [m["content"] for m in messages if m["role"] == "system"]
    if tools:
        system.append("Tools available in this step:\n"
                      + "\n".join(json.dumps(t["function"]) for t in tools) + "\n" + CALL_RULE)
    lines = []
    for m in messages:
        if m["role"] == "user":
            lines.append(f"user: {m['content']}")
        elif m["role"] == "assistant":
            lines.append(f"assistant: {m.get('content') or ''}")
        elif m["role"] == "tool":
            lines.append(result_line(m))
    return "\n\n".join(system), "\n\n".join(lines)


class LLMError(Exception):
    pass


def cut_fabricated(content: str) -> str:
    # The model sometimes keeps writing the transcript after its call: a "tool result:" it invented
    # (4 of 6 turns in episode 20260917-105406) and reasoning on top of it. Nothing after the label is real.
    return content.split(RESULT_LABEL, 1)[0]


def traced_chat(model: str, call, messages, tools):
    with telemetry.tracer().start_as_current_span("chat", openinference_span_kind="llm") as span:
        backend_ = getattr(call, "__self__", None)
        span.set_attribute(SpanAttributes.LLM_MODEL_NAME, model)
        span.set_attribute(SpanAttributes.LLM_PROVIDER, getattr(backend_, "provider", ""))
        # Effort is the lever runs are compared on (9efb861f vs 51a1bad2); it travelled only as experiment metadata.
        span.set_attributes(get_llm_invocation_parameter_attributes(getattr(backend_, "params", {})))
        message, usage = call(messages, tools)
        # Phoenix prices a span by llm.model_name, and the alias sent above ("opus") matched no price:
        # 8.7M tokens at $0.00. The CLI's result names the canonical model and the billed figure itself.
        if usage.get("model"):
            span.set_attribute(SpanAttributes.LLM_MODEL_NAME, usage["model"])
        if usage.get("cost_usd") is not None:
            span.set_attribute(SpanAttributes.LLM_COST_TOTAL, usage["cost_usd"])
        # The CLI backend sends only what the live session has not seen; recording `messages` showed
        # a compacted view that was neither what went over the wire nor what the model held.
        sent = getattr(backend_, "last_sent", None)
        span.set_input(messages if sent is None else sent)
        # OpenAI-compatible usage says prompt/completion; the claude CLI says input/output plus cache buckets.
        prompt = usage.get("prompt_tokens") or (usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                                                + usage.get("cache_read_input_tokens", 0))
        span.set_attributes({SpanAttributes.LLM_TOKEN_COUNT_PROMPT: prompt,
                             SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: usage.get("completion_tokens") or usage.get("output_tokens", 0),
                             SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: usage.get("cache_read_input_tokens", 0),
                             # Without this bucket the prompt total conflates fresh input with cache
                             # writes, which are billed differently: no cost is derivable from the span.
                             SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: usage.get("cache_creation_input_tokens", 0),
                             # Thinking is billed inside output_tokens; without this split the effort
                             # setting cannot be judged from a trace (9efb861f: 10,460 out, share unknown).
                             SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING:
                                 (usage.get("output_tokens_details") or {}).get("thinking_tokens", 0)})
        span.set_output(message.get("content") or "")
        return message, usage


class ClaudeCLI:
    # The account's own Claude Code binary; tool calls travel as text and TEXT_CALL parses them.
    # A run is one live `claude -p --input-format stream-json` process: real turns, so the model
    # cannot continue a flat transcript with results it invents (episode 20260917-115206). Print
    # sessions are not written to disk by this CLI (2.1.231), so --resume was not an option.
    TURN_TIMEOUT = 300
    # Seconds without any event before a turn is taken for stalled. Experiment 31: four turns (d02, d05 twice, d15) got
    # `rate_limit_event` at +1 s and nothing after it, and each waited the whole TURN_TIMEOUT: 1,200 of the run's 2,579 s.
    # With --include-partial-messages a healthy turn was never silent for more than 3.0 s (three turns measured); without
    # them a reply is silent while its text is written, 40 s for 6,390 tokens in the same experiment.
    STALL_TIMEOUT = 30
    # Characters of text past which a turn is cut. d05 of experiment 32 streamed text for the whole TURN_TIMEOUT (its
    # last event a `</invoke>` delta) while its 179 other chats wrote 12,460 characters at most.
    RUNAWAY_CHARS = 24_000
    provider = "claude-cli"

    def __init__(self, model=None, effort=None):
        self.model = model or os.environ.get("AGENT_MODEL", "opus")
        self.effort = effort or os.environ.get("AGENT_EFFORT", "high")
        self.tokens_in = 0
        self.tokens_cached = 0
        self.tokens_out = 0
        self.cost_usd = 0.0
        self.session_cost = 0.0
        self.proc = None
        self.events = None
        self.stderr = []
        self.sent = 0
        self.sent_chars = 0  # what the live session has been sent since it started: rebase() reads it
        self.replay = False  # the next turn replays the compacted transcript to a session that has not seen it
        self.tools_sent = None
        self.guidance_sent = None
        self.plan_sent = None
        self.last_sent = None

    @property
    def params(self) -> dict:
        return {"effort": self.effort}

    def chat(self, messages, tools):
        return traced_chat(self.model, self._chat, messages, tools)

    def _chat(self, messages, tools):
        if tools is None:
            return self._one_shot(messages)
        return self._turn(messages, tools)

    def _base_cmd(self) -> list[str]:
        return [claude_bin(), "-p", "--model", self.model, "--effort", self.effort, "--tools", "", "--strict-mcp-config"]

    def _one_shot(self, messages):
        system, prompt = cli_prompt(messages, None)
        cmd = self._base_cmd() + ["--output-format", "json", "--no-session-persistence", "--system-prompt", system]
        try:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.TURN_TIMEOUT,
                                  cwd=ROOT)
        except subprocess.TimeoutExpired as exc:
            raise LLMError(f"claude timed out after {self.TURN_TIMEOUT}s; stderr: {(exc.stderr or '')[-300:]}") from exc
        except OSError as exc:
            # A binary that is absent or off PATH is a provider error like any other, and only
            # LLMError reaches _run's handler: raw, it loses the episode the run is recorded in.
            raise LLMError(f"claude could not run: {exc}") from exc
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise LLMError(f"claude exited {proc.returncode}: {(proc.stderr or proc.stdout)[:300]}") from exc
        return self._answer(data)

    def warm(self, system: str):
        # The process boot is ~1 s of the first chat (chat 1 vs chat 3 of traces 197e8e62 and 6486630e);
        # paid here, it overlaps classify, which waits on a process of its own.
        if self.proc is None:
            self._start(system + "\n\n" + CALL_RULE)

    def _start(self, system: str):
        cmd = self._base_cmd() + ["--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                                  "--include-partial-messages", "--no-session-persistence", "--system-prompt", system]
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         text=True, cwd=ROOT)
        except OSError as exc:
            raise LLMError(f"claude could not run: {exc}") from exc
        self.session_cost = 0.0
        self.events = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc.stdout, self.events.put, None), daemon=True).start()
        threading.Thread(target=self._pump, args=(self.proc.stderr, self.stderr.append, ""), daemon=True).start()

    @staticmethod
    def _pump(stream, sink, end):
        for line in stream:
            sink(line)
        sink(end)

    def _turn(self, messages, tools):
        self.last_sent = self._unsent(messages, tools)
        self.sent_chars += len(self.last_sent)
        try:
            self.proc.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": self.last_sent}}) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise LLMError(f"claude exited {self.proc.poll()}: {''.join(self.stderr)[-300:]}") from exc
        return self._reply()

    def _unsent(self, messages, tools) -> str:
        """What the live session has not been sent yet, as one user turn; the session is started when there is none."""
        systems = [m for m in messages if m["role"] == "system"]
        history = [m for m in messages if m["role"] != "system"]
        if self.proc is None:
            self._start(systems[0]["content"] + "\n\n" + CALL_RULE)
        # The session keeps every earlier turn, so the guidance, the plan block and the schemas only need
        # repeating when they change: re-sent each round they cost 13.6k of 49k cache-write tokens in trace
        # 98fa6cf0 and 23.5k input tokens in trace 878d3cd9. The round counter always travels.
        parts = []
        guidance, plan = systems[1]["content"], systems[2]["content"]
        if guidance != self.guidance_sent:
            parts.append(guidance)
            self.guidance_sent = guidance
        if plan != self.plan_sent:
            parts.append(plan)
            self.plan_sent = plan
        parts += [m["content"] for m in systems[3:]]
        block = "Tools in this step:\n" + "\n".join(json.dumps(t["function"]) for t in tools)
        if block != self.tools_sent:
            parts.append(block)
            self.tools_sent = block
        for m in history[self.sent:]:
            if m["role"] == "user":
                parts.append(f"user: {m['content']}")
            elif m["role"] == "tool":
                parts.append(result_line(m))
            elif m["role"] == "assistant" and self.replay:
                parts.append(assistant_line(m))  # a live session has its own turns; a rebased one has not
        self.replay = False
        self.sent = len(history)
        return "\n\n".join(parts)

    def _reply(self):
        """The turn's result, read off the session's events: ended early when it stalls, runs away or invents a result."""
        deadline = time.monotonic() + self.TURN_TIMEOUT
        # Trace 9efb861f: a turn died at 300 s and the error said nothing else, so whether the CLI
        # was rate limited, retrying or still generating stayed undetermined. The last event tells.
        last = "no event"
        text, interrupted = "", False
        while True:
            left = max(0.0, deadline - time.monotonic())
            try:
                line = self.events.get(timeout=min(left, self.STALL_TIMEOUT))
            except queue.Empty as exc:
                self.proc.kill()
                why = (f"stalled: no event for {self.STALL_TIMEOUT}s" if left > self.STALL_TIMEOUT
                       else f"timed out after {self.TURN_TIMEOUT}s")
                raise LLMError(f"claude {why}; last event: {last}; stderr: {''.join(self.stderr)[-300:]}") from exc
            if line is None:
                raise LLMError(f"claude exited {self.proc.poll()}: {''.join(self.stderr)[-300:]}")
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                if interrupted and event.get("is_error"):
                    trace.get_current_span().set_attribute("interrupted_chars", len(text))
                    return self._answer({**event, "is_error": False, "result": text}, running=True)
                return self._answer(event, running=True)
            delta = (event.get("event") or {}).get("delta") or {} if event.get("type") == "stream_event" else {}
            if delta.get("type") == "text_delta":
                text += delta.get("text") or ""
                # Nothing after an invented result is real (cut_fabricated), and past the cap the turn is a runaway:
                # an interrupt ends it in 0.1 s and keeps the session, where a kill loses both it and the turn's cost.
                if not interrupted and (RESULT_LABEL in text or len(text) > self.RUNAWAY_CHARS):
                    interrupted = self._interrupt()
            last = f"{event.get('type')} at +{time.monotonic() - deadline + self.TURN_TIMEOUT:.0f}s {line.strip()[:200]}"

    def _interrupt(self) -> bool:
        try:
            self.proc.stdin.write(json.dumps({"type": "control_request", "request_id": f"interrupt-{time.monotonic_ns()}",
                                              "request": {"subtype": "interrupt"}}) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return False  # the turn then ends as it would have: by its result, a stall or the timeout
        return True

    def _answer(self, data, running=False):
        if data.get("is_error"):
            raise LLMError(str(data.get("result")))
        usage = data.get("usage") or {}
        self.tokens_in += (usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                           + usage.get("cache_read_input_tokens", 0))
        # Kept apart: 895,978 of trace 619dbe42's 1,072,880 input tokens were cache reads, priced at a tenth.
        self.tokens_cached += usage.get("cache_read_input_tokens", 0)
        self.tokens_out += usage.get("output_tokens", 0)
        # `usage` is the turn's, but total_cost_usd is the live session's running total: summed per turn it
        # priced trace 197e8e62 at $0.269 for $0.160. A one-shot process starts from zero, so it is the whole.
        total = data.get("total_cost_usd") or 0.0
        cost = total - self.session_cost if running else total
        if running:
            self.session_cost = total
        self.cost_usd += cost
        models = list(data.get("modelUsage") or {})
        usage = {**usage, "cost_usd": cost, "model": models[0] if len(models) == 1 else self.model}
        return {"role": "assistant", "content": cut_fabricated(data.get("result") or "")}, usage

    def restart(self):
        """A new session: the next turn sends the system prompt again and whatever the history holds by then."""
        self.close()
        self.sent = self.sent_chars = 0
        self.session_cost = 0.0  # total_cost_usd counts from zero in a new process
        self.guidance_sent = self.plan_sent = self.tools_sent = None
        self.replay = True

    def rebase(self, history, step: str) -> tuple[int, int] | None:
        """Restart the live session once it has been sent more than REBASE_CHARS: the next turn replays the compacted
        transcript (working.compact, every long result summarised) instead of the whole one the session held.
        Returns (characters held, characters the replay will carry), or None when the session stays."""
        if self.proc is None or self.sent_chars < REBASE_CHARS:
            return None
        before = self.sent_chars
        self.close()
        self.sent = self.sent_chars = 0
        self.guidance_sent = self.plan_sent = self.tools_sent = None
        self.replay = True
        view = working.compact(history, len(history))
        after = sum(len(f"user: {m['content']}" if m["role"] == "user" else result_line(m) if m["role"] == "tool"
                        else assistant_line(m)) for m in view if m["role"] != "system")
        return before, after

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
        self.proc = None


class LLM:
    provider = "api"
    params = {"temperature": 0.1, "max_tokens": 4096}

    def __init__(self, model=None):
        self.base = os.environ["AGENT_API_BASE"].rstrip("/")
        self.model = model or os.environ["AGENT_MODEL"]
        self.tokens_in = 0
        self.tokens_out = 0
        # OpenAI-compatible usage carries no price; 0.0 would record the run as free.
        self.cost_usd = None
        self.client = httpx.Client(
            timeout=120,
            headers={"Authorization": f"Bearer {os.environ['AGENT_API_KEY']}"})

    def chat(self, messages, tools):
        return traced_chat(self.model, self._chat, messages, tools)

    def _chat(self, messages, tools):
        # `name` is carried on tool messages so the CLI transcript can say which call each result
        # answered; it is ours, not part of the request this provider is asked to accept.
        wire = [{k: v for k, v in m.items() if k not in ("name", "subject")} for m in messages]
        payload = {"model": self.model, "messages": wire, **self.params}
        if tools:
            payload["tools"] = tools
        response = self.client.post(f"{self.base}/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage") or {}
        self.tokens_in += usage.get("prompt_tokens", 0)
        self.tokens_out += usage.get("completion_tokens", 0)
        return data["choices"][0]["message"], usage


class Router:
    # The routing policy: the first candidate that answers is the answer; each one that failed is a
    # recorded attempt, on the active span and in the error raised when none is left.
    def __init__(self, candidates):
        self.candidates = list(candidates)
        self.failed = set()
        self.attempts = []

    @property
    def model(self):
        return self.candidates[0].model

    @property
    def tokens_in(self):
        return sum(c.tokens_in for c in self.candidates)

    @property
    def tokens_cached(self):
        return sum(getattr(c, "tokens_cached", 0) for c in self.candidates)

    @property
    def tokens_out(self):
        return sum(c.tokens_out for c in self.candidates)

    @property
    def cost_usd(self):
        known = [c.cost_usd for c in self.candidates if getattr(c, "cost_usd", None) is not None]
        return sum(known) if known else None

    def chat(self, messages, tools):
        for i, candidate in enumerate(self.candidates):
            if i in self.failed:
                continue
            started = time.monotonic()
            try:
                return candidate.chat(messages, tools)
            except (httpx.HTTPError, LLMError) as exc:
                # A candidate that failed stays out for the rest of the run: a timed-out CLI turn costs
                # 300 s (trace 9efb861f), and paying it again every round spends the wall-clock budget on it.
                self.failed.add(i)
                self.attempts.append({"provider": candidate.provider, "model": candidate.model, "error": str(exc),
                                      "seconds": round(time.monotonic() - started, 1)})
                trace.get_current_span().set_attribute("model_attempts", json.dumps(self.attempts))
        raise LLMError(f"all {len(self.candidates)} candidates failed: "
                       + "; ".join(f"{a['provider']}:{a['model']} -> {a['error']}" for a in self.attempts))

    def warm(self, system: str):
        for candidate in self.candidates:
            if hasattr(candidate, "warm"):
                candidate.warm(system)

    def restart(self):
        for candidate in self.candidates:
            if hasattr(candidate, "restart"):
                candidate.restart()

    def rebase(self, history, step: str):
        for candidate in self.candidates:
            if hasattr(candidate, "rebase"):
                done = candidate.rebase(history, step)
                if done:
                    return done
        return None

    def close(self):
        for candidate in self.candidates:
            if hasattr(candidate, "close"):
                candidate.close()


def _candidate(provider: str, model, effort=None):
    return ClaudeCLI(model, effort) if provider == "claude-cli" else LLM(model)


def backend(model=None, effort=None):
    primary = _candidate(os.environ.get("AGENT_BACKEND", "api"), model, effort)
    fallbacks = [pair.split(":", 1) for pair in os.environ.get("AGENT_FALLBACKS", "").split(",") if ":" in pair]
    return Router([primary, *(_candidate(provider, name, effort) for provider, name in fallbacks)])
