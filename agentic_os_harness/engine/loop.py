import contextvars
import json
import queue
import os
import re
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import httpx
from openinference.instrumentation import get_llm_invocation_parameter_attributes
from opentelemetry import trace
from opentelemetry.trace import format_span_id, format_trace_id
from phoenix.otel import SpanAttributes, using_session

from agentic_os_harness import layout, prompts, telemetry
from agentic_os_harness.engine import planner, replan
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.graph import build
from agentic_os_harness.memory import episodic, semantic, working
from agentic_os_harness.reflect import hypothesis
from agentic_os_harness.research import corpus, index
from agentic_os_harness.tools import files, registry
from agentic_os_harness.tools.git import SHORT_PATH

ROOT = Path(__file__).resolve().parents[2]
TEST_SUMMARY = re.compile(r"SUMMARY runs=(\d+) failures=(\d+) errors=(\d+)")
PATH_LINE = re.compile(r"[\w/.-]+\.(?:rb|ts|tsx):\d+")
LESSON_PATH = re.compile(r"\b(?:api|frontend)/[\w./-]+\.\w+")
# The files the code graph is built from (graph/build.py collect): a write anywhere else leaves it as it was.
GRAPHED = re.compile(rf"^{layout.API_DIR}/(?:app|lib)/.*\.rb$|^{layout.API_DIR}/db/(?:schema|seeds)\.rb$"
                     rf"|^{layout.FRONTEND_DIR}/src/.*\.(?:ts|tsx)$")
STAT_PATH = re.compile(r"^ (\S+) +\|", re.M)       # git diff --stat / log --stat
# Llama sometimes writes the call as text instead of a structured tool_call.
TEXT_CALL = re.compile(r"<function=(\w+)>?(\{.*?\})>?</function>", re.DOTALL)


def refused(family: str, name: str, args: dict) -> str:
    # Runs created stub files for classes they could not find, and rewrote assertions to match the bug.
    if family == "bug" and name == "write_file":
        return "a bug fix changes existing files; nothing new is created for this task"
    if family == "bug" and name == "edit_file" and layout.is_test(args.get("path", "")):
        return "the bug is in the code under test; the tests are read-only for this task"
    # The runs >= baseline floor in verify catches deleted tests, not weakened assertions.
    if family == "refactor" and name in ("edit_file", "write_file") and layout.is_test(args.get("path", "")):
        return "a refactor preserves behaviour; the tests are read-only for this task"
    return ""


def unchecked_writes(tracker) -> list[str]:
    """Files this run wrote that none of its gates can read: Ruby for the API, TypeScript for the frontend."""
    return sorted(path for path in tracker.written if not path.endswith((".rb", ".ts", ".tsx")))


RESULT_LABEL = "tool result:"
# Measured on the locate step of trace 878d3cd9: one call per round took 34 rounds and 1.6M input
# tokens; letting independent calls travel together took 9 rounds and 214k for the same 14 files.
CALL_RULE = ("To use a tool, write exactly <function=NAME{json arguments}></function>; only such blocks "
             "are executed. You MAY write several such blocks in one reply when the calls do not depend "
             "on each other; all of them are executed and all their results come back together. "
             "Do not write anything after the last block: tool results come from the tools, never from you. "
             "When the step's goal is met, call finish_step with the evidence.")


def result_line(message: dict) -> str:
    # Several calls can travel in one round now, so a bare label left N results with nothing saying
    # which call each answered. The label keeps its prefix: cut_fabricated splits on it.
    name = message.get("name")
    return f"{RESULT_LABEL}{' ' + name if name else ''}\n{message['content']}"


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
    provider = "claude-cli"

    def __init__(self, model=None, effort=None):
        self.model = model or os.environ.get("AGENT_MODEL", "opus")
        self.effort = effort or os.environ.get("AGENT_EFFORT", "high")
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost_usd = 0.0
        self.session_cost = 0.0
        self.proc = None
        self.events = None
        self.stderr = []
        self.sent = 0
        self.tools_sent = None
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
        return ["claude", "-p", "--model", self.model, "--effort", self.effort, "--tools", "", "--strict-mcp-config"]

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
                                  "--no-session-persistence", "--system-prompt", system]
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
        systems = [m for m in messages if m["role"] == "system"]
        history = [m for m in messages if m["role"] != "system"]
        if self.proc is None:
            self._start(systems[0]["content"] + "\n\n" + CALL_RULE)
        # The session keeps every earlier turn, so the plan block and the schemas only need repeating
        # when they change: re-sent each round they cost 13.6k of 49k cache-write tokens in trace
        # 98fa6cf0 and 23.5k input tokens in trace 878d3cd9. The round counter always travels.
        parts = []
        plan = systems[1]["content"]
        if plan != self.plan_sent:
            parts.append(plan)
            self.plan_sent = plan
        parts += [m["content"] for m in systems[2:]]
        block = "Tools in this step:\n" + "\n".join(json.dumps(t["function"]) for t in tools)
        if block != self.tools_sent:
            parts.append(block)
            self.tools_sent = block
        for m in history[self.sent:]:
            if m["role"] == "user":
                parts.append(f"user: {m['content']}")
            elif m["role"] == "tool":
                parts.append(result_line(m))
        self.sent = len(history)
        self.last_sent = "\n\n".join(parts)
        try:
            self.proc.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": self.last_sent}}) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise LLMError(f"claude exited {self.proc.poll()}: {''.join(self.stderr)[-300:]}") from exc
        deadline = time.monotonic() + self.TURN_TIMEOUT
        # Trace 9efb861f: a turn died at 300 s and the error said nothing else, so whether the CLI
        # was rate limited, retrying or still generating stayed undetermined. The last event tells.
        last = "no event"
        while True:
            try:
                line = self.events.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty as exc:
                self.proc.kill()
                raise LLMError(f"claude timed out after {self.TURN_TIMEOUT}s; last event: {last}; "
                               f"stderr: {''.join(self.stderr)[-300:]}") from exc
            if line is None:
                raise LLMError(f"claude exited {self.proc.poll()}: {''.join(self.stderr)[-300:]}")
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                return self._answer(event, running=True)
            last = f"{event.get('type')} at +{time.monotonic() - deadline + self.TURN_TIMEOUT:.0f}s {line.strip()[:200]}"

    def _answer(self, data, running=False):
        if data.get("is_error"):
            raise LLMError(str(data.get("result")))
        usage = data.get("usage") or {}
        self.tokens_in += (usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                           + usage.get("cache_read_input_tokens", 0))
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
        wire = [{k: v for k, v in m.items() if k != "name"} for m in messages]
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


class Engine:
    defer_postmortem = False
    pending = None  # the thread closing the last deferred episode

    def __init__(self, on_event=None, defer_postmortem=False):
        self.defer_postmortem = defer_postmortem
        self.llm = backend()
        light = os.environ.get("AGENT_MODEL_LIGHT")
        # classify and postmortem are one-word / three-line answers; the judge and researcher keep the main model.
        # Fixed at high, not AGENT_EFFORT: that is the experiment's arm and must not move classify and postmortem.
        self.light = backend(light, effort="high") if light else self.llm
        self.on_event = on_event or (lambda kind, text: None)
        self.session = str(uuid.uuid4())  # the REPL reuses one Engine: its episodes share a session

    def run(self, instruction: str, resume: dict | None = None) -> dict:
        with using_session(self.session), telemetry.tracer().start_as_current_span("run", openinference_span_kind="agent") as span:
            span.set_input(instruction)
            try:
                episode = self._run(instruction, resume)
            except KeyboardInterrupt:
                # _run records the episode and re-raises, so without this the span carries no
                # attribute at all and an interrupted run reads exactly like a crashed one (239d70be).
                span.set_output("stopped (interrupted)")
                span.set_attribute("stop_reason", "interrupted")
                raise
            span.set_output(f"{episode['result']} ({episode['stop_reason']})")
            span.set_attributes({"family": episode["family"], "rounds": episode["rounds"],
                                 "stop_reason": episode["stop_reason"],
                                 "unchecked": json.dumps(episode["unchecked"])})
            return episode

    def _run(self, instruction: str, resume: dict | None = None) -> dict:
        started = time.monotonic()
        tracker = BudgetTracker()
        history = [{"role": "user", "content": instruction}]
        family, steps, recalled = "", [], []
        try:
            system = prompts.get("system", ERP_ROOT=os.environ["ERP_ROOT"])
            # classify waits ~3 s on its own process (trace 6486630e: 3.64 s, then recall 1.68 s, then the
            # session boot inside chat 1): recall and the boot need no family, so they run under it.
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(contextvars.copy_context().run, semantic.recall, instruction)
                if hasattr(self.llm, "warm"):
                    self.llm.warm(system)
                family = planner.family_for(self.light, instruction, resume)
            recalled = pending.result()
            if family is None:
                family = "bug"
                self.on_event("note", "classifier reply unparseable; assuming family=bug")
            plan = planner.build_plan(family)
            steps = plan.steps
            if resume:
                # A run that spent its budget leaves its finished steps' evidence in the episode; the
                # next attempt starts where it stopped instead of paying for locate twice (878d3cd9: 31 rounds).
                done = {s["name"]: s["evidence"] for s in resume["steps"] if s["status"] == "done"}
                for step in plan.steps:
                    if step.name in done:
                        step.status, step.evidence = "done", done[step.name]
            for step in plan.steps:
                self.on_event("plan", f"{step.name}: {step.goal}")

            guidance = prompts.get(f"family-{family}")
            if recalled:
                guidance += "\n\nLessons from earlier episodes (nearest first):\n" + "\n".join(
                    f"- {r['content']} ({r['source']})" for r in recalled)
                self.on_event("note", f"recalled {len(recalled)} lessons")
            # Trace c615c360: the lesson named the one file the answer cited, and reading it cost a
            # round (1.81 s chat + 0.66 s tools, and 8k tokens re-sent in the next).
            seeded = self._read_lesson_files(recalled, history, tracker) if family == "question" and not resume else []
            if seeded:
                guidance += ("\n\nRead for you before your first reply, because a lesson names them, in this order: "
                             + ", ".join(seeded) + ". Their results follow the question; do not read them again. "
                             "When they settle the question, your first reply is finish_step.")
            stop_reason = "completed"
            i = next((k for k, s in enumerate(plan.steps) if s.status != "done"), len(plan.steps))
            while i < len(plan.steps):
                step = plan.steps[i]
                step.status = "running"
                self.on_event("step", f"-> {step.name}")
                with telemetry.tracer().start_as_current_span(step.name, openinference_span_kind="chain") as span:
                    span.set_input(step.goal)
                    # The seeded reads sit before the step boundary; they must not compact away.
                    boundary = len(history) - (len(seeded) + 1 if seeded else 0)
                    outcome = self._run_step(step, plan, history, tracker, system, guidance, boundary)
                    seeded = []
                    span.set_output(outcome)
                if outcome == "done":
                    i += 1
                    continue
                step.status = "failed"
                target = replan.replan(plan, step, tracker, outcome)
                if target is None:
                    stop_reason = outcome
                    break
                self.on_event("plan", f"replan {tracker.replans[step.name]}: back to {target}")
                i = next(k for k, s in enumerate(plan.steps) if s.name == target)
        except (httpx.HTTPError, LLMError) as exc:
            # The episode is the only record of the run; a provider error must not lose it.
            return self._episode(instruction, family, steps, "llm error", tracker, started, history, str(exc), recalled)
        except KeyboardInterrupt:
            # Ctrl+C, and SIGHUP/SIGTERM through cli.interrupt_on_signals: record the run, then unwind.
            self._episode(instruction, family, steps, "interrupted", tracker, started, history, recalled=recalled)
            raise
        finally:
            for backend_ in {id(self.llm): self.llm, id(self.light): self.light}.values():
                if hasattr(backend_, "close"):
                    backend_.close()
        return self._episode(instruction, family, plan.steps, stop_reason, tracker, started, history, recalled=recalled)

    def _run_step(self, step, plan, history, tracker, system, guidance, boundary=0) -> str:
        rejected, refusals = "", []
        while True:
            reason = tracker.exhausted()
            if reason:
                return reason
            tracker.start_round()
            # Trace 878d3cd9 spent 31 of 40 rounds in locate: nothing the model saw said how many it had.
            # Apart from the plan block, which the CLI backend holds back while it is unchanged.
            messages = [{"role": "system", "content": system},
                        {"role": "system", "content": self._plan_state(plan, step, guidance, tracker)},
                        {"role": "system", "content": f"Round {tracker.rounds} of {tracker.max_rounds}."}]
            messages.extend(working.compact(history, boundary))
            message, _ = self.llm.chat(messages, registry.tools_for_step(step.name))
            calls = message.get("tool_calls") or []
            if not calls:
                calls = [{"id": f"text_{i}", "type": "function",
                          "function": {"name": name, "arguments": arguments}}
                         for i, (name, arguments) in enumerate(TEXT_CALL.findall(message.get("content") or ""))]
            if not calls:
                content = message.get("content") or ""
                # A block whose JSON never closed parses as no call at all, and the generic nudge sent
                # the model hunting for the wrong mistake: round 38 of trace 878d3cd9 was spent this way.
                nudge = ("A <function=...> block was there but no arguments could be read from it: the JSON "
                         "must open and close on the same block. Write the call again."
                         if "<function=" in content else
                         "Use one of the provided tools, or finish_step when the goal is met.")
                history.append({"role": "assistant", "content": content})
                history.append({"role": "user", "content": nudge})
                tracker.end_round()
                continue
            history.append({"role": "assistant", "content": message.get("content") or "",
                            "tool_calls": calls})
            done = False
            red = False
            blocked = False
            repeated = False
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = None
                if name == "finish_step":
                    verdict = self._accept_finish(step, args or {}, tracker, plan.family)
                    if verdict is True:
                        step.status = "done"
                        step.evidence = (args or {}).get("evidence", "")
                        tracker.note_step_done()
                        done = True
                        content = "Step accepted."
                        self.on_event("step", f"<- {step.name} done")
                    else:
                        content = f"Step not accepted yet: {verdict}"
                        self.on_event("note", f"{step.name} not accepted: {verdict}")
                        refusals.append(verdict)
                        # evals/traces.py reads the rejections back from here. It cannot read them off
                        # the chat spans: the CLI backend records what it sent, which is plain text and
                        # only the round's delta, so earlier rounds' rejections are not in the last one.
                        trace.get_current_span().set_attribute("finish_rejected", json.dumps(refusals))
                        # 62 episodes: after a rejection the model called a tool 13 times and repeated
                        # the same rejection twice; neither repeat was ever accepted afterwards.
                        repeated = verdict == rejected
                        rejected = verdict
                        # Dependents are a fact of the graph, not something more rounds can change.
                        blocked = step.name == "confirm" and bool(tracker.impact)
                elif args is None:
                    content = "ERROR: the arguments were not valid JSON"
                elif why := refused(plan.family, name, args):
                    content = f"ERROR: {why}"
                elif name == "edit_file" and args.get("path") not in tracker.files_read:
                    # The finish gates check reads after the fact; this stops the blind edit itself.
                    content = (f"ERROR: read {args.get('path')} with read_file before editing it; "
                               "edits to files this run has not read are refused")
                else:
                    result = registry.dispatch(name, args, step.name, llm=self.llm)
                    rejected = ""  # a tool ran: the next rejection is a fresh one, not a repeat
                    self._track(name, args, result, tracker)
                    content = result.render()
                    # Without the subject, sixteen distinct reads in one step print as the same line
                    # and exploration is indistinguishable from a stuck loop (run 20260920-203815).
                    subject = next((str(args[k]) for k in ("path", "pattern", "name", "question", "table", "paths")
                                    if args.get(k)), "")
                    self.on_event("tool", f"{name} {subject} ok={result.ok} {result.duration:.1f}s {result.error}".replace("  ", " "))
                    # A red suite after the last write is the step's verdict; replan decides what follows.
                    red = red or (step.name == "verify" and name in ("run_tests", "run_vitest")
                          and self._red_after_write(tracker))
                history.append({"role": "tool", "tool_call_id": call.get("id", name),
                                "name": name, "content": content})
            tracker.end_round()
            if done:
                return "done"
            if blocked:
                return "dependents found"
            if red:
                return "verify red"
            if repeated:
                return f"finish rejected twice: {rejected}"

    def _red_after_write(self, tracker) -> bool:
        last = tracker.test_summaries[-1] if tracker.test_summaries else None
        return bool(last and (last["failures"] or last["errors"]) and last["writes_at"] == tracker.writes)

    def _plan_state(self, plan, current, guidance, tracker) -> str:
        lines = [f"Current plan (family: {plan.family}):"]
        for step in plan.steps:
            marker = "running" if step is current else step.status
            lines.append(f"  [{marker}] {step.name} - {step.goal}")
        lines.append(f"Current step: {current.name}. Goal: {current.goal}. "
                     "Only this step's tools are available.")
        # Without it the finished step's findings live only in the transcript: round 33 of trace
        # 878d3cd9 spent 8k output tokens re-deriving the plan the previous round had just written.
        # Only the step just finished, because this block is re-sent whenever it changes.
        done = [s for s in plan.steps if s.status == "done" and s.evidence]
        if done:
            lines.append(f"Evidence from {done[-1].name}:\n{done[-1].evidence}")
        lines.append(guidance)
        hypothesis_line = hypothesis.line(tracker)
        if hypothesis_line:
            lines.append(hypothesis_line)
        return "\n".join(lines)

    def _accept_finish(self, step, args, tracker, family="bug"):
        evidence = (args.get("evidence") or "").strip()
        if not evidence:
            return "evidence must not be empty"
        if step.name == "reproduce" and not tracker.test_summaries:
            return "run the test suite first"
        if step.name == "review":
            if not tracker.status_seen:
                return "call git_status first"
            # git_status names the files; the step's goal is to have read each one's change.
            missing = sorted(tracker.status_paths - tracker.diffed - tracker.files_read)
            if missing:
                return "git_diff or read_file each changed file first: " + ", ".join(missing)
        if step.name == "commit" and not tracker.commits:
            return "no commit has been made yet"
        if step.name in ("fix", "delete") and tracker.writes <= tracker.writes_before_fix:
            return "no file has been written yet"
        if step.name == "confirm":
            if tracker.impact is None:
                return "run graph_impact on what you will delete first"
            if tracker.impact:
                return "graph_impact found dependents; the delete stops here"
        if step.name in ("locate", "diagnose") and not any(
                path in evidence for path in tracker.files_read if not layout.is_test(path)):
            return "cite a file you read outside the tests: the code the failing test exercises"
        last = tracker.test_summaries[-1] if tracker.test_summaries else None
        green = last is not None and not (last["failures"] or last["errors"])
        # A green suite names no file, so reproduce can cite nothing: episode ca8dcbdd spent its
        # whole budget on a suite that was green twice. There its SUMMARY line is the evidence.
        if step.name != "verify" and not (step.name == "reproduce" and green) and \
                not any(path in evidence for path in tracker.seen_paths):
            return ("evidence must cite a file the tools showed, exactly as shown "
                    "(a path you read or wrote, or file:line from the test output)")
        if step.name == "verify":
            # Each code base has its own gates: the Ruby ones unless the run wrote only frontend files,
            # the vitest/tsc/eslint ones whenever it wrote any.
            frontend = [p for p in tracker.written if layout.in_frontend(p)]
            if len(frontend) < len(tracker.written) or not frontend:
                verdict = self._verify_rails(tracker, family)
                if verdict is not True:
                    return verdict
            if frontend:
                verdict = self._verify_frontend(tracker, family)
                if verdict is not True:
                    return verdict
            unchecked = unchecked_writes(tracker)
            if unchecked and not all(path in evidence for path in unchecked):
                return ("the Ruby and TypeScript gates cannot see " + ", ".join(unchecked)
                        + ": name each one in the evidence and say what proves it instead")
            # The suite, rubocop and self_check never read the diff. An independent one-shot read of
            # it (jerareview's four categories) is the last gate; AGENT_REVIEW=off is the control arm.
            if os.environ.get("AGENT_REVIEW", "on") != "off":
                from agentic_os_harness.reflect import review  # imports LLMError from this module
                if tracker.review_at != tracker.writes:
                    # One review per state of the tree: a finish_step repeated without a write pays no second call.
                    tracker.review, tracker.review_at = review.findings(self.llm, family, review.collect()), tracker.writes
                    self.on_event("note", "review unavailable" if tracker.review is None
                                  else f"review: {len(tracker.review)} findings")
                blocking = [f for f in tracker.review or [] if f["category"] in ("critical", "bug_risk")]
                if blocking:
                    return ("review found " + "; ".join(f"[{f['category']}] {f['file']}:{f['line']} - {f['description']}"
                                                        for f in blocking[:3])
                            + "; fix it in this step and run the suite again")
        return True

    def _verify_rails(self, tracker, family):
        baseline = int(os.environ.get("AGENT_BASELINE_RUNS", "627")) + (1 if family == "add" else 0)
        # The whole suite green after the last write is the verdict; a green named-file run after
        # it only adds a check. Episode 957f8d7a ran three files after its green suite, was refused
        # for "8 runs", and spent its budget on a re-run that hung.
        summaries = [s for s in tracker.test_summaries if s.get("suite", "rails") == "rails"]
        last = summaries[-1] if summaries else None
        green = last is not None and not (last["failures"] or last["errors"])
        for i in range(len(summaries) - 1, -1, -1):
            if summaries[i]["runs"] >= baseline:
                if summaries[i]["writes_at"] == tracker.writes and \
                        not any(s["failures"] or s["errors"] for s in summaries[i:]):
                    last, green = summaries[i], True
                break
        if last is None or last["writes_at"] != tracker.writes:
            return "run the test suite after the last write"
        if not green:
            return f"the last test run is red: {last['failures']} failures, {last['errors']} errors"
        if last["runs"] < baseline:
            # run_tests takes paths now, and a named-file run lands here: saying so beats
            # leaving the model to guess why a green suite was refused.
            return (f"the last test run has {last['runs']} runs, fewer than {baseline}"
                    + (": an add needs a new test" if family == "add"
                       else "; call run_tests without paths, verify needs the whole suite"))
        if not tracker.rubocop_ok:
            return "run rubocop on the touched files first"
        if not tracker.selfcheck_ok:
            return "run self_check first"
        return True

    def _verify_frontend(self, tracker, family):
        # The same shape as the Ruby gates: vitest green after the last write, with at least the
        # baseline's tests (one more for an add), then tsc on the written files and eslint.
        baseline = int(os.environ.get("AGENT_FRONTEND_BASELINE_RUNS", "0")) + (1 if family == "add" else 0)
        summaries = [s for s in tracker.test_summaries if s.get("suite") == "vitest"]
        last = summaries[-1] if summaries else None
        if last is None or last["writes_at"] != tracker.writes:
            return "run run_vitest after the last write"
        if last["failures"] or last["errors"]:
            return f"the last vitest run is red: {last['failures']} failures, {last['errors']} errors"
        if last["runs"] < baseline:
            return (f"the last vitest run has {last['runs']} tests, fewer than {baseline}"
                    + (": an add needs a new test" if family == "add" else "; call run_vitest without paths"))
        if not tracker.tsc_ok:
            return "run run_tsc on the files you wrote first; no type error may sit in them"
        if not tracker.eslint_ok:
            return "run run_eslint on the files you wrote first"
        return True

    def _read_lesson_files(self, recalled, history, tracker) -> list[str]:
        paths = []
        for r in recalled:
            for path in LESSON_PATH.findall(r["content"]):
                target = files.resolve(path)
                if path not in paths and target is not None and target.is_file():
                    paths.append(path)
        if not paths:
            return []
        calls = [{"id": f"lesson_{i}", "type": "function",
                  "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}
                 for i, path in enumerate(paths)]
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call, path in zip(calls, paths, strict=True):
            result = registry.dispatch("read_file", {"path": path}, "locate", llm=self.llm)
            self._track("read_file", {"path": path}, result, tracker)
            history.append({"role": "tool", "tool_call_id": call["id"], "name": "read_file", "content": result.render()})
            self.on_event("tool", f"read_file {path} ok={result.ok} (named by a lesson)")
        return paths

    def _track(self, name, args, result, tracker):
        tracker.note_call(name, args, result.ok)
        if name == "read_file" and result.ok:
            tracker.note_read(args.get("path", ""))
        elif name in ("write_file", "edit_file", "delete_file", "remove_method") and result.size:
            tracker.note_write(args.get("path", ""))
            self._refresh_graph(args.get("path", ""))
        elif name in ("graph_query", "graph_impact") and result.ok:
            # graph_query shows file=path:line for the node; confirm can cite it like any shown path.
            tracker.seen_paths.update(PATH_LINE.findall(result.content))
            if name == "graph_impact":
                tracker.impact = [] if result.content.startswith("0 dependents") else [result.content]
        elif name in ("run_tests", "run_vitest"):
            tracker.seen_paths.update(PATH_LINE.findall(result.content))
            lines = result.content.splitlines()
            hits = [i for i, l in enumerate(lines) if l in ("Failure:", "Error:") or l.startswith(("FAIL ", " FAIL "))]
            if hits:
                tracker.last_failure = " ".join(lines[hits[0]:hits[0] + 3])[:300]
            match = TEST_SUMMARY.search(result.content)
            if match:
                runs, failures, errors = (int(group) for group in match.groups())
                tracker.note_tests({"runs": runs, "failures": failures, "errors": errors,
                                    "suite": "rails" if name == "run_tests" else "vitest"})
        elif name == "run_rubocop":
            tracker.rubocop_ok = result.ok
        elif name == "self_check":
            tracker.selfcheck_ok = result.ok
        elif name == "run_tsc":
            # Judged against what the run wrote, not against the paths the model chose to name.
            written = [layout.frontend_relative(p) for p in tracker.written if layout.in_frontend(p)]
            tracker.tsc_ok = result.ok and not any(line.startswith(p + "(")
                                                   for p in written for line in result.content.splitlines())
        elif name == "run_eslint":
            tracker.eslint_ok = result.ok
        elif name == "git_status" and result.ok:
            tracker.status_seen = True
            tracker.status_paths.update(SHORT_PATH.findall(result.content))
            tracker.seen_paths.update(tracker.status_paths)
        elif name == "git_diff" and result.ok:
            tracker.diffed.add(args.get("path", ""))
        elif name == "git_commit" and result.size:
            tracker.commits += 1
            # The hash on the first line and the files of the stat are what the evidence can cite.
            tracker.seen_paths.update(result.content.split(None, 1)[:1] + STAT_PATH.findall(result.content))
            self._refresh_commits()

    def _refresh_graph(self, path: str):
        # delete_file, graph_impact and research read the graph during the run: after a write it must
        # describe the tree this run made, not the one the last rebuild saw (var/graph.json sat at
        # Sep 17 while clifford moved on to Sep 30). refresh re-dumps the one file and reloads: 0.33 s.
        if not GRAPHED.match(path):
            return
        try:
            build.refresh(os.environ["ERP_ROOT"], [path])
            self.on_event("note", f"graph refreshed: {path}")
        except Exception as exc:  # the graph is a helper; the tree is the work. A failed dump must not end the run.
            self.on_event("note", f"graph refresh failed for {path}: {exc}")

    def _refresh_commits(self):
        # The researcher's `commit` kind is git log as of the last reindex; the commit this run just
        # made is the one the next question is about. replace re-embeds the whole log (6 commits today).
        try:
            count = index.replace("commit", corpus.commits(os.environ["ERP_ROOT"]))
            self.on_event("note", f"commit index refreshed: {count}")
        except Exception as exc:  # the index is a helper; the commit is already in git.
            self.on_event("note", f"commit index refresh failed: {exc}")

    def _episode(self, instruction, family, steps, stop_reason, tracker, started, history, error="", recalled=()):
        context = trace.get_current_span().get_span_context()
        episode = {
            "trace_id": format_trace_id(context.trace_id),
            "instruction": instruction,
            "family": family,
            "steps": [asdict(step) for step in steps],
            "result": "success" if steps and all(s.status == "done" for s in steps) else "stopped",
            "stop_reason": stop_reason,
            "rounds": tracker.rounds,
            "duration": round(time.monotonic() - started, 1),
            "error": error,
            "replans": tracker.replans,
            "unchecked": unchecked_writes(tracker),
            "review": tracker.review,
            "hypothesis": hypothesis.line(tracker),
            # Which lessons guided the run: without it, whether recall helps is not in the record (101 episodes, 0 said).
            "recalled": [r["source"] for r in recalled],
            "trace": history,
        }
        # The postmortem is the run's last LLM call; deferred, it overlaps the eval's suite run
        # (evals/run.py) instead of adding its 5.5 s to it. An interrupted run skips it anyway.
        if self.defer_postmortem and stop_reason != "interrupted":
            self.pending = threading.Thread(target=contextvars.copy_context().run,
                                            args=(self._close_episode, episode, instruction, context))
            self.pending.start()
        else:
            self._close_episode(episode, instruction, context)
        return episode

    def wait(self):
        """Block until the deferred postmortem of the last run has recorded its episode."""
        if self.pending is not None:
            self.pending.join()
            self.pending = None

    def _close_episode(self, episode, instruction, context):
        stop_reason = episode["stop_reason"]
        from agentic_os_harness.reflect import postmortem  # imports LLMError from this module
        # An interrupted run has no terminal left to wait on it: the postmortem is one more LLM call of up to 300 s.
        episode["lessons"] = "" if stop_reason == "interrupted" else postmortem.lessons(self.light, episode)
        # Counted after the postmortem, which is the run's last call: before it, the episode of trace
        # 98fa6cf0 was 2,972 tokens short of its own spans.
        light = self.light if self.light is not self.llm else None
        episode["tokens_in"] = self.llm.tokens_in + (light.tokens_in if light else 0)
        episode["tokens_out"] = self.llm.tokens_out + (light.tokens_out if light else 0)
        known = [c for c in (getattr(b, "cost_usd", None) for b in (self.llm, light) if b) if c is not None]
        episode["cost_usd"] = sum(known) if known else None
        episodic.record(episode)
        semantic.remember(episode["lessons"], f"trace:{episode['trace_id']}", instruction)
        if episode["lessons"]:
            try:
                telemetry.client().spans.add_span_annotation(
                    annotation_name="lessons", annotator_kind="LLM",
                    span_id=format_span_id(context.span_id), explanation=episode["lessons"])
            except Exception:  # the annotation decorates the trace; the jsonl line is the record
                pass
        self.on_event("note", f"episode recorded, trace {episode['trace_id']}")
