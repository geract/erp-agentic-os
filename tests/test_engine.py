from agentic_os_harness.engine.loop import Engine


class _Backend:
    tokens_in = tokens_out = 0

    def chat(self, messages, tools):
        return {"role": "assistant", "content": ""}, {}


def test_an_engine_takes_the_backends_it_is_given(monkeypatch):
    # With neither variable, backend() cannot build one (LLM reads AGENT_API_BASE): the engine must not ask for it.
    for name in ("AGENT_API_BASE", "AGENT_BACKEND", "AGENT_MODEL_LIGHT"):
        monkeypatch.delenv(name, raising=False)
    main, light = _Backend(), _Backend()
    engine = Engine(llm=main, light=light)
    assert engine.llm is main and engine.light is light
    assert Engine(llm=main).light is main  # no light model named: the main one answers for it, as without injection
