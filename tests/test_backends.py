"""The model backends: the claude CLI session, the OpenAI-compatible API, the router over both."""
import json
import os
import tempfile
from pathlib import Path

from helpers import (fake_root, _Candidate)
from agentic_os_harness.tools import registry
from agentic_os_harness.engine.loop import Engine, TEXT_CALL
from agentic_os_harness.memory import working


def test_cli_prompt_round_trips_tool_calls():
    from agentic_os_harness.engine.loop import cli_prompt
    call = '<function=finish_step{"evidence": "a.rb:1"}></function>'
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "fix it"},
                {"role": "assistant", "content": "done " + call, "tool_calls": [{}]},
                {"role": "tool", "tool_call_id": "text_0", "content": "SUMMARY runs=1 failures=0 errors=0"}]
    system, prompt = cli_prompt(messages, registry.tools_for_step("fix"))
    assert "SYS" in system and "edit_file" in system and "<function=" in system
    assert "SUMMARY runs=1" in prompt and "fix it" in prompt
    assert TEXT_CALL.findall(prompt) == [("finish_step", '{"evidence": "a.rb:1"}')]
    assert "<function=" not in cli_prompt(messages[:2], None)[0]


def test_claude_cli_drops_a_fabricated_tool_result():
    from agentic_os_harness.engine.loop import cut_fabricated
    text = ('Checking.\n\n<function=graph_impact{"name": "A#x"}></function>\n\ntool result:\n3 dependents of A#x\n\n'
            'So it has callers.\n<function=graph_impact{"name": "B#y"}></function>')
    assert cut_fabricated(text) == 'Checking.\n\n<function=graph_impact{"name": "A#x"}></function>\n\n'
    assert cut_fabricated("plain <function=finish_step{\"evidence\": \"x\"}></function>") == \
        "plain <function=finish_step{\"evidence\": \"x\"}></function>"


def test_claude_cli_keeps_one_conversation_per_run():
    import os
    from agentic_os_harness.engine.loop import ClaudeCLI
    tmp = Path(tempfile.mkdtemp())
    log = tmp / "log"
    fake = tmp / "claude"
    fake.write_text('#!/bin/sh\necho "$@" >> "$FAKE_LOG"\nwhile IFS= read -r line; do\n  printf \'%s\\n\' "$line" >> "$FAKE_LOG.in"\n'
                    '  printf \'{"type":"result","result":"<function=finish_step{\\\\"evidence\\\\": \\\\"x\\\\"}></function>",'
                    '"usage":{"input_tokens":1,"output_tokens":1}}\\n\'\ndone\n')
    fake.chmod(0o755)
    old_path = os.environ["PATH"]
    os.environ["PATH"] = f"{tmp}:{old_path}"
    os.environ["FAKE_LOG"] = str(log)
    tools = [{"type": "function", "function": {"name": "x", "description": "d", "parameters": {}}}]
    try:
        cli = ClaudeCLI()
        first = [{"role": "system", "content": "S"}, {"role": "system", "content": "G"}, {"role": "system", "content": "plan A"},
                 {"role": "user", "content": "do the task"}]
        message, _ = cli.chat(first, tools)
        assert "finish_step" in message["content"]
        second = [{"role": "system", "content": "S"}, {"role": "system", "content": "G"}, {"role": "system", "content": "plan B"},
                  {"role": "user", "content": "do the task"}, {"role": "assistant", "content": message["content"]},
                  {"role": "tool", "content": "wrote 1 byte"}]
        cli.chat(second, tools)
        cli.close()
    finally:
        os.environ["PATH"] = old_path
        del os.environ["FAKE_LOG"]
    assert log.read_text().count("--input-format stream-json") == 1, "one process per run"
    turns = (tmp / "log.in").read_text().splitlines()
    assert len(turns) == 2 and "plan B" in turns[1] and "wrote 1 byte" in turns[1] and "do the task" not in turns[1]


def test_light_model_backend_for_classify_and_postmortem():
    from agentic_os_harness.engine.loop import ClaudeCLI
    assert ClaudeCLI("sonnet").model == "sonnet"
    old = os.environ.get("AGENT_BACKEND")
    os.environ["AGENT_BACKEND"] = "claude-cli"
    os.environ["AGENT_MODEL_LIGHT"] = "haiku"
    try:
        eng = Engine()
        assert eng.light is not eng.llm and eng.light.model == "haiku"
        del os.environ["AGENT_MODEL_LIGHT"]
        eng = Engine()
        assert eng.light is eng.llm, "without AGENT_MODEL_LIGHT everything stays on the one backend"
    finally:
        os.environ.pop("AGENT_MODEL_LIGHT", None)
        if old is None:
            del os.environ["AGENT_BACKEND"]
        else:
            os.environ["AGENT_BACKEND"] = old


def test_router_answers_from_the_first_candidate_that_succeeds():
    from agentic_os_harness.engine.loop import Router
    first, second = _Candidate("claude-cli", "opus", error="claude could not run"), _Candidate("api", "m2")
    router = Router([first, second])
    assert router.model == "opus", "the policy's primary names the router"
    message, _ = router.chat([{"role": "user", "content": "x"}], None)
    assert message["content"] == "from api:m2"
    assert [(a["provider"], a["model"], a["error"]) for a in router.attempts] == [("claude-cli", "opus", "claude could not run")]
    assert "seconds" in router.attempts[0]
    router.chat([{"role": "user", "content": "y"}], None)
    assert first.calls == 1, "a failed candidate is not asked again in this run"
    assert (router.tokens_in, router.tokens_out) == (20, 2), "the episode counts every candidate's tokens"
    router.close()
    assert first.closed and second.closed


def test_router_sums_cost_over_the_candidates_that_know_it():
    from agentic_os_harness.engine.loop import Router
    priced, unpriced = _Candidate("claude-cli", "opus"), _Candidate("api", "m2")
    assert Router([unpriced]).cost_usd is None, "an API backend reports no price; 0.0 would claim the run was free"
    priced.cost_usd = 0.5
    assert Router([priced, unpriced]).cost_usd == 0.5


def test_router_raises_naming_every_attempt_when_all_fail():
    from agentic_os_harness.engine.loop import LLMError, Router
    router = Router([_Candidate("claude-cli", "opus", error="timed out"), _Candidate("api", "m2", error="502")])
    try:
        router.chat([{"role": "user", "content": "x"}], None)
        raise AssertionError("every candidate failed; the router must raise")
    except LLMError as exc:
        text = str(exc)
    for part in ("claude-cli:opus", "timed out", "api:m2", "502"):
        assert part in text, f"{part!r} missing from {text!r}"
    assert len(router.attempts) == 2


def test_backend_reads_fallbacks_from_env():
    from agentic_os_harness.engine.loop import backend
    saved = {k: os.environ.get(k) for k in ("AGENT_BACKEND", "AGENT_FALLBACKS", "AGENT_API_BASE", "AGENT_API_KEY", "AGENT_MODEL")}
    os.environ.update(AGENT_BACKEND="claude-cli", AGENT_FALLBACKS="api:m2", AGENT_API_BASE="http://localhost:1",
                      AGENT_API_KEY="k", AGENT_MODEL="opus")
    try:
        router = backend()
        assert [(c.provider, c.model) for c in router.candidates] == [("claude-cli", "opus"), ("api", "m2")]
        assert backend("haiku").model == "haiku", "a model override applies to the primary only"
        del os.environ["AGENT_FALLBACKS"]
        assert [c.provider for c in backend().candidates] == ["claude-cli"], "no fallbacks: one candidate, as before"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_call_rule_lets_independent_calls_travel_together():
    from agentic_os_harness.engine.loop import CALL_RULE, TEXT_CALL, cut_fabricated
    assert "several" in CALL_RULE, "the rule still tells the model to stop after one block"
    reply = ('<function=read_file{"path": "a.rb"}></function>\n'
             '<function=search_repo{"pattern": "x"}></function>')
    assert len(TEXT_CALL.findall(cut_fabricated(reply))) == 2


def test_tool_result_names_the_call_it_answers():
    from agentic_os_harness.engine.loop import RESULT_LABEL, result_line
    named = result_line({"role": "tool", "name": "read_file", "content": "body"})
    assert named.startswith(RESULT_LABEL), "the prefix is what cut_fabricated splits on"
    assert "read_file" in named
    assert result_line({"role": "tool", "content": "body"}) == f"{RESULT_LABEL}\nbody"


def test_tool_schemas_are_sent_once_per_step():
    from agentic_os_harness.engine.loop import ClaudeCLI
    cli = ClaudeCLI()
    sent = []
    cli.proc = type("P", (), {"stdin": type("S", (), {
        "write": lambda s, d: sent.append(json.loads(d)["message"]["content"]),
        "flush": lambda s: None})(), "poll": lambda s: None})()
    cli.events = type("Q", (), {"get": lambda s, timeout=None: json.dumps(
        {"type": "result", "result": "ok", "usage": {}}) + "\n"})()
    base = [{"role": "system", "content": "S"}, {"role": "system", "content": "guidance"}, {"role": "system", "content": "plan"}]
    locate, fix = registry.tools_for_step("locate"), registry.tools_for_step("fix")
    cli._turn(base + [{"role": "user", "content": "one"}], locate)
    cli._turn(base + [{"role": "user", "content": "one"}, {"role": "tool", "name": "read_file", "content": "r"}], locate)
    cli._turn(base + [{"role": "user", "content": "one"}, {"role": "tool", "name": "read_file", "content": "r"}], fix)
    assert "Tools in this step" in sent[0]
    assert "Tools in this step" not in sent[1], "the live session already holds them"
    assert "Tools in this step" in sent[2], "a new step changes them"


def test_span_input_is_what_the_backend_sent():
    from agentic_os_harness.engine import loop
    seen = {}

    class Span:
        def set_input(self, v): seen["in"] = v
        def set_attribute(self, k, v): seen[k] = v
        def set_attributes(self, a): seen.update(a)
        def set_output(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    cli = loop.ClaudeCLI()
    cli.last_sent = "WHAT WENT OVER THE WIRE"

    def call(messages, tools):
        return {"role": "assistant", "content": "c"}, {"input_tokens": 7, "cache_creation_input_tokens": 300,
                                                       "cache_read_input_tokens": 9000, "output_tokens": 40,
                                                       "cost_usd": 0.02, "model": "claude-opus-4-1"}
    call.__self__ = cli
    real = loop.telemetry.tracer
    loop.telemetry.tracer = lambda: type("T", (), {"start_as_current_span": lambda s, *a, **k: Span()})()
    try:
        loop.traced_chat("m", call, [{"role": "user", "content": "X"}], None)
    finally:
        loop.telemetry.tracer = real
    assert seen["in"] == "WHAT WENT OVER THE WIRE"
    # The three buckets are priced differently, so the prompt total alone cannot be costed.
    assert seen["llm.token_count.prompt"] == 9307
    assert seen["llm.token_count.prompt_details.cache_read"] == 9000
    assert seen["llm.token_count.prompt_details.cache_write"] == 300
    # Phoenix priced 8.7M tokens at $0.00: the alias "opus" matched no price. The billed figure and the canonical id travel.
    assert (seen["llm.cost.total"], seen["llm.model_name"]) == (0.02, "claude-opus-4-1")
    # Effort is the lever runs are compared on (9efb861f vs 51a1bad2); only the experiment carried it, never the span.
    assert seen["llm.invocation_parameters"] == '{"effort": "high"}'


def test_cli_answer_keeps_the_cost_the_result_event_carries():
    from agentic_os_harness.engine.loop import ClaudeCLI
    cli = ClaudeCLI("haiku")
    _, usage = cli._answer({"result": "ok", "total_cost_usd": 0.0003246,
                            "usage": {"input_tokens": 2, "output_tokens": 4, "cache_read_input_tokens": 10,
                                      "cache_creation_input_tokens": 3},
                            "modelUsage": {"claude-haiku-5-5": {"costUSD": 0.0003246}}})
    assert (cli.cost_usd, usage["cost_usd"], usage["model"]) == (0.0003246, 0.0003246, "claude-haiku-5-5")
    # Trace 619dbe42 printed "tokens 1072880": 895,978 of those were cache reads at a tenth of the price.
    assert (cli.tokens_in, cli.tokens_cached) == (15, 10)


def test_cli_session_cost_is_the_turn_delta_of_the_running_total():
    # A stream-json result's total_cost_usd is the session's running total (turn 2 of a 2-turn haiku
    # check: 0.00086895 then 0.00102916); summing it priced trace 197e8e62 at $0.269 for $0.160.
    from agentic_os_harness.engine.loop import ClaudeCLI
    cli = ClaudeCLI("opus")
    cli._answer({"result": "a", "total_cost_usd": 0.03, "usage": {}}, running=True)
    _, usage = cli._answer({"result": "b", "total_cost_usd": 0.08, "usage": {}}, running=True)
    assert (round(cli.cost_usd, 6), round(usage["cost_usd"], 6)) == (0.08, 0.05)
    cli._start = lambda system: setattr(cli, "session_cost", 0.0)  # what a new process does
    cli._start("")
    cli._answer({"result": "c", "total_cost_usd": 0.01, "usage": {}}, running=True)
    assert round(cli.cost_usd, 6) == 0.09


def test_warm_starts_the_cli_session_once_and_the_api_backend_ignores_it():
    # chat 1 of traces 197e8e62 and 6486630e took ~1 s more than a later chat of the same shape: the
    # process boot. warm pays it while classify waits for its own process; a second warm is a no-op.
    from agentic_os_harness.engine.loop import ClaudeCLI, Router
    cli = ClaudeCLI("opus")
    started = []
    cli._start = lambda system: (started.append(system), setattr(cli, "proc", object()))
    router = Router([cli])
    router.warm("sys")
    router.warm("sys")
    assert len(started) == 1 and started[0].startswith("sys\n\n"), started

    class Api:
        provider = "api"

        def chat(self, messages, tools):
            return {}, {}
    Router([Api()]).warm("sys")  # no AttributeError: the API backend has no session to warm


def test_a_missing_backend_binary_is_an_llm_error():
    # FileNotFoundError is not LLMError, so Engine._run let it past and the run left no episode
    # at all - the one thing that except clause exists to prevent.
    from agentic_os_harness.engine.loop import ClaudeCLI, LLMError
    cli = ClaudeCLI("sonnet")
    cli._base_cmd = lambda: ["definitely-not-a-real-binary-xyz"]
    for call in (lambda: cli._one_shot([{"role": "system", "content": "x"}]),
                 lambda: cli._start("x")):
        try:
            call()
        except LLMError:
            continue
        except OSError as exc:
            raise AssertionError(f"raised {type(exc).__name__}, which Engine._run does not catch") from exc
        raise AssertionError("no error at all")


def test_the_plan_block_is_sent_once_until_it_changes():
    from agentic_os_harness.engine.loop import ClaudeCLI
    cli = ClaudeCLI()
    sent = []
    cli.proc = type("P", (), {"stdin": type("S", (), {
        "write": lambda s, d: sent.append(json.loads(d)["message"]["content"]),
        "flush": lambda s: None})(), "poll": lambda s: None})()
    cli.events = type("Q", (), {"get": lambda s, timeout=None: json.dumps(
        {"type": "result", "result": "ok", "usage": {}}) + "\n"})()
    locate = registry.tools_for_step("locate")
    one = [{"role": "user", "content": "one"}]
    two = one + [{"role": "tool", "name": "read_file", "content": "r"}]

    def turn(plan, round_no, history):
        cli._turn([{"role": "system", "content": "S"}, {"role": "system", "content": "guidance"},
                   {"role": "system", "content": plan}, {"role": "system", "content": f"Round {round_no} of 32."}] + history,
                  locate)

    turn("plan A", 1, one)
    turn("plan A", 2, two)
    turn("plan B", 3, two)
    assert "plan A" in sent[0] and "Round 1" in sent[0]
    # Re-sent every round it was 13.6k of the 49k cache-write tokens of trace 98fa6cf0.
    assert "plan A" not in sent[1], "the live session already holds it"
    assert "Round 2" in sent[1]
    assert "plan B" in sent[2] and "Round 3" in sent[2]
    assert "guidance" in sent[0] and "guidance" not in sent[1] and "guidance" not in sent[2], "sent once, apart from the status"


def test_tool_messages_carry_their_subject_to_the_cli_and_not_to_the_api():
    from agentic_os_harness.engine.loop import result_line, subject_of, LLM
    assert subject_of({"path": "api/app/x.rb", "start_line": 3}) == "api/app/x.rb"
    assert subject_of({"question": "why", "kinds": ["comment"]}) == "why"
    assert subject_of({}) == ""
    line = result_line({"role": "tool", "name": "read_file", "subject": "api/app/x.rb", "content": "1\tclass X"})
    assert line.startswith("tool result: read_file api/app/x.rb\n1\tclass X")
    assert result_line({"role": "tool", "content": "c"}) == "tool result:\nc"
    saved = {k: os.environ.get(k) for k in ("AGENT_API_BASE", "AGENT_API_KEY", "AGENT_MODEL")}
    os.environ.update(AGENT_API_BASE="http://localhost:1", AGENT_API_KEY="k", AGENT_MODEL="m")
    try:
        llm = LLM()
        sent = {}

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {}}
        llm.client.post = lambda url, json: sent.update(json) or Response()
        llm._chat([{"role": "tool", "tool_call_id": "t", "name": "read_file", "subject": "api/app/x.rb", "content": "c"}], None)
        assert sent["messages"] == [{"role": "tool", "tool_call_id": "t", "content": "c"}], "ours, not the provider's"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_the_cli_session_is_rebased_on_a_compacted_transcript_when_it_grows():
    # backends.py sends only the delta, so working.compact never reached the live session: 117k tokens a call at
    # the end of b7162acf's build, 2.89M cache-read tokens in all.
    import io
    import queue
    from agentic_os_harness.engine import backends

    class Proc:
        def __init__(self):
            self.stdin = io.StringIO()

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass
    cli = backends.ClaudeCLI("sonnet")
    cli.proc, cli.events = Proc(), queue.Queue()
    cli.sent, cli.sent_chars, cli.guidance_sent, cli.plan_sent, cli.tools_sent = 3, 10, "g", "p", "t"
    history = [{"role": "user", "content": "the instruction"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
                   "name": "read_file", "arguments": '{"path": "api/a.rb"}'}}]},
               {"role": "tool", "tool_call_id": "1", "name": "read_file", "subject": "api/a.rb",
                "content": "\n".join(f"{i:5d}\tline {i}" for i in range(1, 200))},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "type": "function", "function": {
                   "name": "edit_file", "arguments": '{"path": "api/a.rb", "old": "x", "new": "y"}'}}]},
               {"role": "tool", "tool_call_id": "2", "name": "edit_file", "subject": "api/a.rb", "content": "edited"}]
    assert cli.rebase(history, "verify") is None and cli.proc is not None, "a session under the threshold stays"
    cli.sent_chars = 300_000
    before, after = cli.rebase(history, "verify")
    assert before == 300_000 and 0 < after < 1_000, (before, after)
    assert cli.proc is None and cli.sent == 0 and cli.sent_chars == 0 and cli.replay is True
    assert cli.guidance_sent is None and cli.plan_sent is None and cli.tools_sent is None
    cli.proc, cli.events = Proc(), queue.Queue()
    cli.events.put(json.dumps({"type": "result", "result": "ok", "usage": {}, "total_cost_usd": 0.0}))
    messages = [{"role": "system", "content": "s"}, {"role": "system", "content": "g"}, {"role": "system", "content": "p"},
                {"role": "system", "content": "Round 9 of 40."}] + working.compact(history, len(history))
    cli._turn(messages, registry.tools_for_step("verify"))
    assert "[compacted] read_file api/a.rb lines 1-199" in cli.last_sent and "line 150" not in cli.last_sent
    assert "assistant (earlier turn): read_file api/a.rb" in cli.last_sent and "edit_file api/a.rb" in cli.last_sent
    assert cli.replay is False and cli.sent == len(history) and cli.sent_chars == len(cli.last_sent)
    assert cli.rebase(history, "verify") is None, "just rebased: nothing to do"
    router = backends.Router([cli])
    cli.sent_chars = 300_000
    assert router.rebase(history, "verify") is not None


def test_a_turn_with_no_event_ends_as_a_stall_long_before_the_turn_timeout():
    # Experiment 31: four turns (d02, d05 twice, d15) sent their message, got `rate_limit_event` at +1 s and nothing
    # more, and each waited the whole 300 s. With partial messages a healthy turn is never silent that long.
    import queue
    import time
    from agentic_os_harness.engine import backends
    cli = backends.ClaudeCLI("sonnet")
    started = []
    real = backends.subprocess.Popen
    backends.subprocess.Popen = lambda cmd, **kw: started.append(cmd) or type("P", (), {"stdout": [], "stderr": []})()
    try:
        cli._start("S")
    finally:
        backends.subprocess.Popen = real
    assert "--include-partial-messages" in started[0], "without them a long reply is silent while it is written"
    killed = []
    cli.proc = type("P", (), {"stdin": type("S", (), {"write": lambda s, d: None, "flush": lambda s: None})(),
                              "poll": lambda s: None, "kill": lambda s: killed.append(True)})()
    cli.events = queue.Queue()
    cli.events.put(json.dumps({"type": "rate_limit_event"}) + "\n")
    cli.TURN_TIMEOUT, cli.STALL_TIMEOUT = 3, 0.2
    began = time.monotonic()
    try:
        cli._turn([{"role": "system", "content": "S"}, {"role": "system", "content": "guidance"},
                   {"role": "system", "content": "plan"}, {"role": "user", "content": "one"}],
                  registry.tools_for_step("locate"))
        raise AssertionError("a silent turn must not return")
    except backends.LLMError as exc:
        assert "stalled" in str(exc) and "rate_limit_event" in str(exc), exc
    assert killed and time.monotonic() - began < 2


def test_a_runaway_turn_is_interrupted_and_returns_what_it_wrote():
    # d05 of experiment 32: the first turn of locate streamed text for the whole 300 s (last event: a `</invoke>` delta)
    # while the other 179 chats took 26.5 s at most and wrote 12,460 characters at most. The stall guard never fired.
    import queue
    from agentic_os_harness.engine import backends

    def delta(text):
        return json.dumps({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                                              "delta": {"type": "text_delta", "text": text}}}) + "\n"

    def turn(chunks, **limits):
        cli = backends.ClaudeCLI("sonnet")
        sent = []
        cli.proc = type("P", (), {"stdin": type("S", (), {"write": lambda s, d: sent.append(d), "flush": lambda s: None})(),
                                  "poll": lambda s: None, "kill": lambda s: None})()
        cli.events = queue.Queue()
        for chunk in chunks:
            cli.events.put(delta(chunk))
        cli.events.put(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True,
                                   "total_cost_usd": 0.01, "usage": {"output_tokens": 0}}) + "\n")
        for key, value in limits.items():
            setattr(cli, key, value)
        message, usage = cli._turn([{"role": "system", "content": "S"}, {"role": "system", "content": "guidance"},
                                    {"role": "system", "content": "plan"}, {"role": "user", "content": "one"}],
                                   registry.tools_for_step("locate"))
        return message["content"], [json.loads(d) for d in sent if "control_request" in d], usage

    content, interrupts, usage = turn(['<function=list_files{"path":"api"}></function>\n', "tool result: api/ ",
                                       "invented"] + ["more"] * 50)
    assert content == '<function=list_files{"path":"api"}></function>\n', content
    assert [i["request"]["subtype"] for i in interrupts] == ["interrupt"], "one interrupt, once the invented result began"
    assert usage["cost_usd"] == 0.01, "the interrupted turn is billed like any other"
    content, interrupts, _ = turn(["y" * 10] * 20, RUNAWAY_CHARS=50)
    assert content == "y" * 200 and len(interrupts) == 1, "past the cap the turn ends with what it wrote"


def test_claude_bin_resolves_the_binary_off_path():
    from agentic_os_harness.engine import backends
    home = Path(tempfile.mkdtemp())
    (home / ".local/bin").mkdir(parents=True)
    (home / ".local/bin/claude").write_text("#!/bin/sh\n")
    (home / ".local/bin/claude").chmod(0o755)
    real_home, real_path = os.environ.get("HOME"), os.environ.get("PATH")
    os.environ["HOME"], os.environ["PATH"] = str(home), "/usr/bin"
    os.environ.pop("CLAUDE_BIN", None)
    backends.claude_bin.cache_clear()
    try:
        assert backends.claude_bin() == str(home / ".local/bin/claude")
        assert backends.ClaudeCLI("sonnet")._base_cmd()[0] == str(home / ".local/bin/claude")
        backends.claude_bin.cache_clear()
        os.environ["CLAUDE_BIN"] = "/opt/elsewhere/claude"
        assert backends.claude_bin() == "/opt/elsewhere/claude", "the env var wins, checked or not"
    finally:
        os.environ["HOME"], os.environ["PATH"] = real_home, real_path
        os.environ.pop("CLAUDE_BIN", None)
        backends.claude_bin.cache_clear()


def test_preflight_names_what_is_missing_before_a_token_is_spent():
    from agentic_os_harness import cli
    from agentic_os_harness.engine import backends
    root = fake_root()
    (root / "api").mkdir()
    (root / "frontend").mkdir()
    real = (os.environ.get("PHOENIX_COLLECTOR_ENDPOINT"), os.environ.get("CLAUDE_BIN"), cli.probe)
    os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "http://127.0.0.1:9"  # discard port: nothing listens
    os.environ["CLAUDE_BIN"] = str(root / "no-claude")
    backends.claude_bin.cache_clear()
    probed = []
    cli.probe = lambda cmd, problems: probed.append(cmd) or problems.append(f"{cmd[0]} exited 2: connection refused") or ""
    try:
        problems, warnings = cli.preflight()
    finally:
        cli.probe = real[2]
        for key, value in (("PHOENIX_COLLECTOR_ENDPOINT", real[0]), ("CLAUDE_BIN", real[1])):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        backends.claude_bin.cache_clear()
    heads = ["claude not runnable: ", "phoenix unreachable at http://127.0.0.1:9 (", "postgres: ", f"{root}/api/.env missing"]
    assert len(problems) == 4 and all(p.startswith(h) for p, h in zip(problems, heads, strict=True)), problems
    assert probed and probed[0][0].endswith("psql") and "select 1" in " ".join(probed[0])
    assert warnings == [f"frontend/node_modules/.bin has no tsc and no vitest: a run that writes under frontend/ pauses at "
                        f"the gates (npm ci in {root}/frontend)"], warnings
