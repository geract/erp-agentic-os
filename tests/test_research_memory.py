"""The researcher and its index, the corpus, the review, the postmortem and the three memories."""
import json
import os
import tempfile
from pathlib import Path

from helpers import (erp_prompt_source, fake_root, _Patched)
from agentic_os_harness.tools import files, registry
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine
from agentic_os_harness.memory import working


def test_compact_returns_a_view_and_keeps_history():
    history = [{"role": "tool", "name": "run_tests", "content": "SUMMARY line\n" + "x" * 2000}]
    # Rounds, not messages: an assistant message opens a round, and the last KEEP_ROUNDS stay whole.
    history += [{"role": "assistant", "content": "s"}] * (working.KEEP_ROUNDS + 1)
    view = working.compact(history)
    assert view[0]["content"].startswith("[compacted] run_tests: SUMMARY line")
    assert history[0]["content"].startswith("SUMMARY line\nxxx")
    history = [{"role": "assistant", "content": "s"}] * 3
    history.append({"role": "tool", "content": "DIAGNOSE out\n" + "y" * 2000})
    history.append({"role": "user", "content": "next step"})
    assert working.compact(history)[3]["content"].startswith("DIAGNOSE out"), "recent window is kept"
    view = working.compact(history, boundary=4)
    assert view[3]["content"].startswith("[compacted] tool: DIAGNOSE out"), "a finished step compacts even when recent"
    assert history[3]["content"].startswith("DIAGNOSE out")


def test_postmortem_sees_the_end_of_a_long_evidence():
    from agentic_os_harness import prompts
    from agentic_os_harness.reflect import postmortem
    seen = {}

    class Recorder:
        def chat(self, messages, tools):
            seen["user"] = messages[-1]["content"]
            return {"role": "assistant", "content": "ok"}, {}

    # What a step declares it could not prove sits at its end: on trace 2ccb6c97 the verify step
    # said so after 2655 characters and the postmortem reported the run as having no blockers.
    evidence = "\n".join(["the three gates pass."] + [f"detail {i}" for i in range(60)]
                         + ["not covered by any automated test"])
    episode = {"instruction": "i", "result": "success", "stop_reason": "completed", "rounds": 1,
               "steps": [{"name": "verify", "status": "done", "evidence": evidence}]}
    real = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        postmortem.lessons(Recorder(), episode)
    finally:
        prompts.get = real
    assert "the three gates pass" in seen["user"], "the opening claim"
    assert "not covered by any automated test" in seen["user"], "the caveat it closes with"
    assert len(seen["user"]) < len(evidence), "still bounded: the evidence is model-authored"


def test_postmortem_names_the_tools_each_step_had():
    # The lesson of trace 6486630e asked the next run to run a test that locate has no tool for, and
    # recall fed it back: a gap the step could not close is not a failure, and the prompt judges by this line.
    from agentic_os_harness import prompts
    from agentic_os_harness.reflect import postmortem
    seen = {}

    class Recorder:
        def chat(self, messages, tools):
            seen["user"] = messages[-1]["content"]
            return {"role": "assistant", "content": "ok"}, {}

    episode = {"instruction": "i", "result": "success", "stop_reason": "completed", "rounds": 1,
               "steps": [{"name": "locate", "status": "done", "evidence": "e"}]}
    real = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        postmortem.lessons(Recorder(), episode)
    finally:
        prompts.get = real
    lines = seen["user"].splitlines()
    line = lines[lines.index("- locate: done - e") + 1]
    assert line.startswith("  tools: ") and "search_repo" in line and "run_tests" not in line, line


def test_postmortem_survives_llm_error_and_lands_in_episode():
    from agentic_os_harness import prompts
    from agentic_os_harness.reflect import postmortem
    from agentic_os_harness.engine.loop import LLMError
    from agentic_os_harness.memory import episodic

    class Broken:
        def chat(self, messages, tools):
            raise LLMError("down")

    class Fine:
        def chat(self, messages, tools):
            return {"role": "assistant", "content": "worked: x\nfailed: y\nlearned: z"}, {}

    episode = {"instruction": "i", "family": "bug", "result": "success", "stop_reason": "completed",
               "steps": [{"name": "fix", "status": "done", "evidence": "e"}], "rounds": 1,
               "tokens_in": 1, "tokens_out": 1, "duration": 1.0, "error": "", "trace": []}
    real_prompts = prompts.get
    prompts.get = lambda name, **variables: "p"
    try:
        assert postmortem.lessons(Broken(), episode) == ""
        episode["lessons"] = postmortem.lessons(Fine(), episode)
    finally:
        prompts.get = real_prompts
    assert episode["lessons"].startswith("worked: x")
    real_episodes = episodic.EPISODES
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        episodic.record(episode)
        assert "learned: z" in (episodic.EPISODES / "episodes.jsonl").read_text()
    finally:
        episodic.EPISODES = real_episodes


def test_corpus_comments_keep_the_code_line_they_explain():
    from agentic_os_harness.research import corpus
    root = Path(tempfile.mkdtemp())
    (root / "api/app").mkdir(parents=True)
    (root / "api/app/a.rb").write_text("# frozen_string_literal: true\n\nclass A\n  # Why it exists:\n  # two lines\n  def x\n  end\nend\n")
    found = corpus.comments(str(root))
    assert found == [{"source": "api/app/a.rb:4", "content": "Why it exists: two lines\ndef x"}], found
    (root / "frontend/src").mkdir(parents=True)
    (root / "frontend/src/a.ts").write_text("// eslint-disable-next-line x\nimport x from 'y'\n\n/**\n * Why it exists:\n"
                                           " * two lines\n */\nexport const a = 1\n// trailing\n")
    found = corpus.ts_comments(str(root))
    assert found == [{"source": "frontend/src/a.ts:4", "content": "Why it exists: two lines\nexport const a = 1"},
                     {"source": "frontend/src/a.ts:9", "content": "trailing"}], found


def test_corpus_comments_read_only_the_dirs_asked_for():
    from agentic_os_harness.research import corpus
    root = Path(tempfile.mkdtemp())
    for d in ("app", "lib"):
        (root / d).mkdir()
        (root / d / "a.rb").write_text("# why\ndef x\n")
    assert [c["source"] for c in corpus.comments(str(root), ("lib",))] == ["lib/a.rb:1"]


def test_corpus_markdown_chunks_keep_the_heading_and_window_long_sections():
    from agentic_os_harness.research import corpus
    root = Path(tempfile.mkdtemp()) / "guides"
    root.mkdir()
    long = " ".join(f"w{i}" for i in range(corpus.WORDS + 50))
    (root / "routing.md").write_text("# Routing\n\n```ruby\n# a code comment is not a heading\n```\n\n## Resources\n" + long + "\n")
    found = corpus.markdown_chunks(root / "routing.md")
    assert found[0]["source"] == "guides/routing.md:1" and found[0]["content"].endswith("not a heading\n```"), found[0]
    assert [c["source"] for c in found[1:]] == ["guides/routing.md:7", "guides/routing.md:7"], found
    assert found[1]["content"].startswith("## Resources w0 ") and len(found[1]["content"].split()) == corpus.WORDS
    assert found[2]["content"].split()[0] == f"w{corpus.WORDS - corpus.OVERLAP - 2}", found[2]["content"][:40]


def test_corpus_rails_source_prefixes_each_gem_dir():
    import subprocess
    from agentic_os_harness.research import corpus
    gems = Path(tempfile.mkdtemp())
    names = ("activerecord-8.1.3.1", "turbo-rails-2.0.0", "rails-8.1.3.1")
    for name in names:
        (gems / name / "lib").mkdir(parents=True)
        (gems / name / "lib/a.rb").write_text("# why\ndef x\n")
    real = subprocess.run
    subprocess.run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="\n".join(str(gems / n) for n in names) + "\n", stderr="")
    try:
        found = corpus.rails_source("/repo")
    finally:
        subprocess.run = real
    assert found == [{"source": "activerecord-8.1.3.1/lib/a.rb:1", "content": "why\ndef x"}], found


def test_index_embeds_in_small_batches():
    from agentic_os_harness.research import index

    class Fake:
        def embed(self, texts, **kw):
            seen.update(kw)
            return iter([[0.0] * 384 for _ in texts])

    seen: dict = {}
    # Put back, not released: a model an earlier test loaded would be loaded a second time by the next one that embeds,
    # and two onnxruntime sessions in one process abort at exit ("recursive_mutex lock failed", index.model).
    real, index._model = index._model, Fake()
    try:
        index.embed(["a", "b"])
    finally:
        index._model = real
    assert seen.get("batch_size") == index.BATCH == 8, seen


def test_index_round_trip_on_the_vector_db():
    from agentic_os_harness.research import index
    assert index.replace("check", [{"source": "t:1", "content": "the quota resets at two in the morning Mexico City time"},
                                   {"source": "t:2", "content": "campaign budgets are edited through the executor"}]) == 2
    try:
        hits = index.search("when does the token quota reset?", 1, kinds=["check"])
        assert hits[0]["source"] == "t:1", hits
    finally:
        with index.connect() as conn:
            conn.execute("delete from chunks where kind = 'check'")


def test_researcher_admits_not_found_instead_of_synthesising():
    from agentic_os_harness import prompts
    from agentic_os_harness.research import agent
    plan_prompt = prompts.get("research-plan")

    class Critic:
        def chat(self, messages, tools):
            system = messages[0]["content"]
            if system == plan_prompt:
                return {"role": "assistant", "content": '{"queries": ["q1", "q2"]}'}, {}
            return {"role": "assistant", "content": '{"sufficient": false, "useful": [], "reformulate": ["q3"]}'}, {}

    calls = []
    real_search, real_web = agent.index.search, agent.web.search
    agent.index.search = lambda q, k, kinds=None: calls.append(q) or [{"id": q, "source": "s", "kind": "comment", "content": "unrelated"}]
    agent.web.search = lambda q, limit=5: [{"id": "web:x", "source": "x", "kind": "web", "page": None, "content": "unrelated"}]
    try:
        result = agent.research("how are TikTok ads billed?", Critic())
    finally:
        agent.index.search, agent.web.search = real_search, real_web
    assert result.ok and result.content.startswith("Not found") and "q3" in result.content
    # Three corpus passes, no synthesis: the question itself, then the planner's queries, then the reformulation.
    assert calls == ["how are TikTok ads billed?", "q1", "q2", "q3"], calls


def test_semantic_memory_recalls_a_lesson_and_survives_a_dead_db():
    import os
    from agentic_os_harness.memory import semantic
    from agentic_os_harness.research import index
    task = "add a scope to the Account model that lists the archived accounts"
    assert semantic.remember("Convention learned: scopes are declared above associations", "episode:check", task) == 1
    try:
        assert any(r["source"] == "episode:check"
                   for r in semantic.recall("add a scope on the Account model listing archived accounts"))
        assert semantic.remember("Convention learned: scopes go above the associations in a model",
                                 "episode:check", task) == 0, "the same task run again replaces its lesson"
        with index.connect() as conn:
            kept = [r[0] for r in conn.execute("select content from chunks where source = 'episode:check'").fetchall()]
        assert kept == ["Convention learned: scopes go above the associations in a model"], kept
        assert semantic.remember("Charge the token quota before writing the reply, not after", "episode:check",
                                 "charge the quota before the reply is written") == 1
    finally:
        with index.connect() as conn:
            conn.execute("delete from chunks where source = 'episode:check'")
    os.environ["AGENT_VECTOR_DB"] = "dbname=does_not_exist_xyz"
    try:
        assert semantic.remember("x", "y", "z") == 0 and semantic.recall("x") == []
    finally:
        del os.environ["AGENT_VECTOR_DB"]


def test_tools_off():
    os.environ["AGENT_TOOLS_OFF"] = "research"
    try:
        assert "research" not in {t["function"]["name"] for t in registry.tools_for_step("fix")}
    finally:
        del os.environ["AGENT_TOOLS_OFF"]
    assert "research" in {t["function"]["name"] for t in registry.tools_for_step("fix")}


def test_run_tests_takes_paths_and_verify_still_wants_them_all():
    spec = registry.SPECS["run_tests"]
    assert "paths" in spec["parameters"]["properties"], "reproduce pays 26 s without this"
    assert spec["parameters"].get("required") in (None, []), "the whole suite stays the default"
    # research is back in diagnose (2026-11-04): a root cause can rest on a convention the repository does
    # not state; search_corpus is the one-hop version for a comment or commit locate already saw.
    for step in ("locate", "diagnose"):
        offered = {t["function"]["name"] for t in registry.tools_for_step(step)}
        assert {"research", "search_corpus"} <= offered, (step, offered)
    assert "search_corpus" in {t["function"]["name"] for t in registry.tools_for_step("fix")}


def test_recall_drops_a_lesson_below_the_same_topic_mark():
    from agentic_os_harness.memory import semantic
    real = semantic.index.search
    semantic.index.search = lambda q, k, **kw: [{"content": "a", "source": "s", "score": 0.90},
                                                {"content": "b", "source": "s", "score": 0.76},
                                                {"content": "c", "source": "s", "score": 0.717}]
    try:
        assert [r["score"] for r in semantic.recall("q")] == [0.90, 0.76]
    finally:
        semantic.index.search = real


def test_research_stops_at_its_own_budget():
    from agentic_os_harness.research import agent as researcher
    real_index, real_web, real_prompt = researcher.index.search, researcher.web.search, researcher.prompts.get
    researcher.index.search = lambda q, k, **kw: [{"id": "c", "source": "s", "kind": "comment",
                                                   "page": None, "content": "x"}]
    researcher.web.search = lambda q, limit=5: []
    researcher.prompts.get = lambda name: name
    calls = []

    class Never:
        def chat(self, m, tools=None):
            calls.append(1)
            return {"role": "assistant", "content": '{"sufficient": false, "reformulate": ["b"]}'}, {}
    try:
        result = researcher.research("q", llm=Never())
    finally:
        researcher.index.search, researcher.web.search, researcher.prompts.get = real_index, real_web, real_prompt
    assert len(calls) <= researcher.MAX_CALLS, f"{len(calls)} passes in one round"
    assert result.ok


def test_graph_overview_runs_on_the_light_backend_and_research_on_the_main_one():
    # Span 22:13:52 of trace 619dbe42: graph_overview was one fresh opus process with all 93 community
    # reports, 39,232 tokens and $0.350 of a $1.94 run, for an eight-sentence answer.
    eng = Engine.__new__(Engine)
    eng.llm, eng.light = object(), object()
    assert eng._backend_for("graph_overview") is eng.light
    assert eng._backend_for("research") is eng.llm, "the researcher and its critic keep the main model"


def test_the_run_backend_reaches_the_tools_that_run_their_own_passes():
    seen = {}
    real = registry.SPECS["research"]["fn"]
    registry.SPECS["research"]["fn"] = lambda question, llm=None: (
        seen.__setitem__("llm", llm) or registry.ToolResult(True, "x"))
    sentinel = object()
    try:
        registry.dispatch("research", {"question": "q"}, "locate", llm=sentinel)
    finally:
        registry.SPECS["research"]["fn"] = real
    assert seen.get("llm") is sentinel, "research still opens a cold backend of its own"
    assert registry.dispatch("search_repo", {"pattern": "zzz"}, "locate", llm=sentinel) is not None, \
        "a tool without the flag takes no llm and still runs"


def test_episode_tokens_include_the_postmortem_call():
    from agentic_os_harness import prompts
    from agentic_os_harness.memory import episodic, semantic

    class Fake:
        def __init__(self):
            self.tokens_in = self.tokens_out = 0
            self.cost_usd = 0.5

        def chat(self, messages, tools):
            # The postmortem is the run's last call: trace 98fa6cf0's episode was 2,972 tokens short of its spans.
            self.tokens_in += 2972
            self.tokens_out += 277
            return {"role": "assistant", "content": "learned: x"}, {}

    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    real = (prompts.get, semantic.remember, episodic.EPISODES)
    prompts.get = lambda name, **variables: "p"
    semantic.remember = lambda lessons, source, instruction=None: 0
    episodic.EPISODES = Path(tempfile.mkdtemp())
    try:
        episode = eng._episode("i", "bug", [], "completed", BudgetTracker(), 0.0, [])
    finally:
        prompts.get, semantic.remember, episodic.EPISODES = real
    assert (episode["tokens_in"], episode["tokens_out"]) == (2972, 277), (episode["tokens_in"], episode["tokens_out"])
    assert episode["cost_usd"] == 0.5
    assert episode["tokens_cached"] == 0, "a backend without cache buckets counts as uncached"


def test_retriever_documents_carry_id_content_score_and_source():
    # span-retriever: research and recall were the one hop of a run Phoenix could not see.
    from agentic_os_harness.research import index
    rows = [{"id": 7, "source": "app/x.rb:3", "kind": "comment", "page": None, "content": "why", "score": 0.91}]
    attrs = index.document_attributes(rows)
    assert attrs["retrieval.documents.0.document.id"] == "7"
    assert attrs["retrieval.documents.0.document.content"] == "why"
    assert attrs["retrieval.documents.0.document.score"] == 0.91
    assert json.loads(attrs["retrieval.documents.0.document.metadata"]) == {"source": "app/x.rb:3", "kind": "comment", "page": None}


def test_research_ranks_passages_by_best_score_and_hands_the_writer_the_graph():
    from agentic_os_harness.graph import local
    from agentic_os_harness.research import agent
    hits = {"q1": [{"id": 3, "source": "app/c.rb:1", "kind": "comment", "page": None, "content": "c\nfoo", "score": 0.70},
                   {"id": 1, "source": "app/a.rb:3", "kind": "comment", "page": None, "content": "why\ndef x", "score": 0.61},
                   {"id": 2, "source": "AGENTS.md:9", "kind": "project_doc", "page": None, "content": "rule", "score": 0.80},
                   {"id": 4, "source": "app/a.rb:7", "kind": "comment", "page": None, "content": "also\nreturn", "score": 0.65}],
            "q2": [{"id": 1, "source": "app/a.rb:3", "kind": "comment", "page": None, "content": "why\ndef x", "score": 0.90}]}
    seen = []

    class Judge:
        def chat(self, messages, tools=None):
            system, user = messages[0]["content"], messages[1]["content"]
            seen.append((system, user))
            # The question itself ("why x?") finds nothing: the first critic sends the researcher to its planned queries.
            first = sum(1 for s, _ in seen if s == "research-critic") == 1
            answers = {"research-plan": '{"queries": ["q1", "q2"]}',
                       "research-critic": '{"sufficient": false}' if first else '{"sufficient": true, "useful": [1, 2, 3, 4]}',
                       "research-write": "draft [1] [2] [3]",
                       "research-check": '{"grounded": true, "issues": []}'}
            return {"role": "assistant", "content": answers[system]}, {}
    real = agent.prompts.get, agent.index.search, agent.web.search, local.context_at
    agent.prompts.get = lambda name: name
    agent.index.search = lambda q, k, kinds=None: hits.get(q, [])
    agent.web.search = lambda q, limit=5: []
    local.context_at = lambda source, code: ("A#x kind=method file=app/a.rb:5\n  <- B#z (calls)"
                                            if source in ("app/a.rb:3", "app/a.rb:7") else None)
    try:
        result = agent.research("why x?", Judge())
    finally:
        agent.prompts.get, agent.index.search, agent.web.search, local.context_at = real
    critic = [u for s, u in seen if s == "research-critic"][-1]
    assert critic.index("app/a.rb:3") < critic.index("AGENTS.md:9") < critic.index("app/c.rb:1"), \
        f"the critic reads passages by their best score over every query: {critic}"
    assert "(graph" not in critic, "the graph is traversed from the passages the critic kept, not before"
    writer = next(u for s, u in seen if s == "research-write")
    assert "(graph app/a.rb:3) A#x" in writer and "<- B#z (calls)" in writer, writer
    assert writer.count("(graph ") == 1, f"two comments of one method share one graph passage: {writer}"
    assert "graph app/a.rb:3" in result.content.split("Sources:")[1], result.content


def test_seeded_research_prompts_promise_the_keys_the_researcher_reads():
    import re
    from agentic_os_harness.research.agent import parse
    src = erp_prompt_source()

    def example(name):
        return parse(re.search(name + r' = """(.*?)"""', src, re.S).group(1).splitlines()[-1])
    assert {"sufficient", "useful", "reformulate"} <= example("RESEARCH_CRITIC").keys(), \
        "a reseed from this file would leave the critic unreadable to research/agent.py"
    assert {"grounded", "issues"} <= example("RESEARCH_CHECK").keys()


def test_review_findings_parse_and_filter():
    from agentic_os_harness import prompts
    from agentic_os_harness.engine.loop import LLMError
    from agentic_os_harness.reflect import review

    class Fake:
        def __init__(self, reply):
            self.reply, self.calls = reply, []

        def chat(self, messages, tools):
            self.calls.append(messages)
            if isinstance(self.reply, Exception):
                raise self.reply
            return {"role": "assistant", "content": self.reply}, {}
    real = prompts.get
    prompts.get = lambda name, **variables: f"<{name}>"
    try:
        llm = Fake('{"findings": [{"category": "bug_risk", "file": "app/a.rb", "line": 3, "description": "nil"},'
                   ' {"category": "style", "file": "app/a.rb", "line": 4, "description": "spaces"}]}')
        assert review.findings(llm, "bug", "diff text") == [
            {"category": "bug_risk", "file": "app/a.rb", "line": 3, "inherited": False, "description": "nil"}], \
            "only the four jerareview categories survive"
        sent = llm.calls[0]
        assert sent[0]["content"] == "<review>" and "family: bug" in sent[1]["content"] and "diff text" in sent[1]["content"]
        assert review.findings(Fake('{"findings": []}'), "bug", "d") == []
        assert review.findings(Fake("no json here"), "bug", "d") is None
        assert review.findings(Fake(LLMError("down")), "bug", "d") is None
    finally:
        prompts.get = real


def test_search_corpus_is_one_retriever_hop():
    from agentic_os_harness.research import agent
    bad = agent.search_corpus("x", kinds=["nope"])
    assert not bad.ok and "kinds: comment" in bad.error
    found = agent.search_corpus("organization scope current tenant", kinds=["comment"], k=3)
    assert found.ok and (found.content == "Nothing indexed matches." or found.content.startswith("[1] (comment api/"))


def test_a_replanned_fix_reads_the_round_that_turned_verify_red():
    # "compacted; the detail is not visible to me now": behind the step boundary, verify's output was
    # compacted before the session received it.
    red = "0 failures, 47 errors\n" + "x" * 2000
    history = [{"role": "assistant", "content": "", "tool_calls": [{}]},
               {"role": "tool", "name": "read_file", "subject": "api/a.rb", "content": "    1\t" + "y" * 2000},
               {"role": "assistant", "content": "", "tool_calls": [{}]},
               {"role": "tool", "name": "run_tests", "content": red}]
    eng = Engine.__new__(Engine)
    finished = working.compact(history, eng._boundary(history, [], replanned=False))
    assert finished[3]["content"].startswith("[compacted]"), "a step that finished still compacts its last round"
    view = working.compact(history, eng._boundary(history, [], replanned=True))
    assert view[3]["content"] == red
    assert view[1]["content"].startswith("[compacted]"), "the rounds before it still compact"


def test_search_repo_with_a_path_shows_the_text_around_each_match():
    root = fake_root()
    (root / "frontend/build/assets").mkdir(parents=True)
    (root / "frontend/src").mkdir(parents=True)
    host = 'VITE_API_BASE_URL:"https://erp-api-production-daa4.up.railway.app"'
    (root / "frontend/build/assets/index.js").write_text("a" * 100_000 + host + "b" * 100_000 + "\nsecond line\n")
    (root / "frontend/build/node_modules").mkdir()
    (root / "frontend/build/node_modules/dep.js").write_text("erp-api-production\n")
    plain = files.search_repo("erp-api-production")
    assert plain.ok and plain.content.startswith("No files match in ") and "frontend/src" in plain.content \
        and "path" in plain.content, plain.content
    for path in ("frontend/build", "frontend/build/assets/index.js"):
        found = files.search_repo("erp-api-production", path=path)
        lines = found.content.splitlines()
        assert found.ok and len(lines) == 1, (path, lines)
        assert lines[0].startswith("frontend/build/assets/index.js:1: ") and host in lines[0] and len(lines[0]) < 500, lines[0]
    assert not files.search_repo("x", path="../outside").ok
    assert not files.search_repo("x", path="frontend/nope").ok
    assert not files.search_repo("(", path="frontend/build").ok, "a pattern that is not a regex is an error, not a crash"
    assert files.search_repo("zzz", path="frontend/build").content.startswith("No lines match in frontend/build")


def test_a_search_with_a_path_is_citable_and_owes_nothing():
    from agentic_os_harness.tools.format import ToolResult
    eng = Engine.__new__(Engine)
    tracker = BudgetTracker()
    hit = ToolResult(True, 'frontend/src/configs/app.config.ts:13: apiPrefix\nfrontend/build/assets/index.js:10: lT="https://x"')
    eng._track("search_repo", {"pattern": "apiPrefix", "path": "frontend"}, hit, tracker)
    assert tracker.surfaced == set(), "the model named the path: what it lists is not owed"
    assert {"frontend/build/assets/index.js", "frontend/src/configs/app.config.ts"} <= tracker.seen_paths, tracker.seen_paths


def test_research_searches_the_question_before_planning(monkeypatch):
    # Trace a48bd5f3: the corpus held the answer (named.rb:57) at the first search, and `research` still paid the
    # planning pass: four LLM passes (plan, critic, write, check) of ~6.7k tokens each in a 74k run capped at 74k.
    from agentic_os_harness.research import agent
    monkeypatch.setattr(agent.prompts, "get", lambda name, **kw: name)
    monkeypatch.setattr(agent.index, "search", lambda q, k, kinds=None: [
        {"id": "p1", "kind": "rails_source", "source": "named.rb:57", "score": 0.9, "content": "nil or false: all"}])
    monkeypatch.setattr(agent, "with_graph", lambda useful: useful)
    fixed = {"research-write": "all is returned [1]", "research-check": '{"grounded": true}',
             "research-plan": '{"queries": ["scope nil"]}'}
    calls = []

    def answered_first(system, user):
        calls.append(system)
        return fixed.get(system) or '{"sufficient": true, "useful": [1]}'

    out = agent._research("what does a scope return when its body is nil", answered_first)
    assert calls == ["research-critic", "research-write", "research-check"] and "all is returned [1]" in out.content
    verdicts = iter(['{"sufficient": false}', '{"sufficient": true, "useful": [1]}'])
    calls.clear()

    def answered_second(system, user):
        calls.append(system)
        return fixed.get(system) or next(verdicts)

    agent._research("q", answered_second)
    assert calls[:3] == ["research-critic", "research-plan", "research-critic"], \
        "the planner's queries run when the question alone did not answer"


def test_no_postmortem_for_the_commit_family():
    # b7162acf's commit run: 9.6 s and $0.021 for "Nothing failed".
    from agentic_os_harness.reflect import postmortem

    class Fake:
        tokens_in = tokens_cached = tokens_out = 0
        cost_usd = 0.0
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = Fake()
    eng.on_event = lambda kind, text: None
    with _Patched():
        def boom(llm, episode):
            raise AssertionError("postmortem called")
        postmortem.lessons = boom
        from opentelemetry import trace
        episode = {"stop_reason": "completed", "family": "commit", "trace_id": "a" * 32, "instruction": "commits"}
        eng._close_episode(episode, "commits", trace.get_current_span().get_span_context())
    assert episode["lessons"] == ""


def test_the_corpus_is_reindexed_when_its_counts_differ_from_the_tree():
    from agentic_os_harness.research import corpus, index
    eng = Engine.__new__(Engine)
    notes, calls = [], []
    eng.on_event = lambda kind, text: notes.append(text)
    real = (index.counts, index.replace, corpus.comments, corpus.ts_comments, corpus.commits)
    try:
        index.counts = lambda: {"comment": 5, "commit": 2}
        index.replace = lambda kind, chunks: calls.append((kind, len(chunks))) or len(chunks)
        corpus.comments = lambda root: [{"source": "a.rb:1", "content": "a"}] * 3
        corpus.ts_comments = lambda root: [{"source": "b.ts:1", "content": "b"}] * 2
        corpus.commits = lambda root: [{"source": "commit:1", "content": "c"}] * 2
        assert eng._refresh_stale_corpus() == "corpus current" and calls == []
        corpus.commits = lambda root: [{"source": "commit:1", "content": "c"}] * 3
        corpus.ts_comments = lambda root: [{"source": "b.ts:1", "content": "b"}] * 4
        assert eng._refresh_stale_corpus() == "corpus reindexed: comment 7, commit 3"
        assert calls == [("comment", 7), ("commit", 3)]

        def broken():
            raise RuntimeError("db")
        index.counts = broken
        assert eng._refresh_stale_corpus() == "corpus not refreshed: db"
    finally:
        index.counts, index.replace, corpus.comments, corpus.ts_comments, corpus.commits = real


def test_no_lessons_are_written_for_a_success():
    from agentic_os_harness.memory import episodic, semantic
    from agentic_os_harness.reflect import postmortem
    calls = []
    real = (postmortem.lessons, episodic.record, semantic.remember)
    postmortem.lessons = lambda llm, episode: calls.append(episode["result"]) or "lesson"
    episodic.record, semantic.remember = (lambda episode: None), (lambda *a, **k: None)
    try:
        eng = Engine.__new__(Engine)
        eng.llm = eng.light = type("L", (), {"tokens_in": 0, "tokens_cached": 0, "tokens_out": 0, "cost_usd": 0.0})()
        eng.on_event = lambda kind, text: None
        for result, stop in (("success", "completed"), ("stopped", "gates failed: x"), ("paused", "paused (x)")):
            episode = {"stop_reason": stop, "result": result, "family": "add", "trace_id": "ab" * 16}
            eng._close_episode(episode, "i", type("C", (), {"span_id": 1})())
        assert calls == ["stopped", "paused"], calls
    finally:
        postmortem.lessons, episodic.record, semantic.remember = real


def test_memory_off_neither_recalls_nor_stores():
    from agentic_os_harness.memory import semantic
    from agentic_os_harness.research import index
    calls = []
    real = index.search, index.embed, index.connect
    index.search = lambda *a, **k: calls.append("search") or [{"id": 1, "score": 0.95, "content": "c", "source": "s"}]
    index.embed = lambda *a, **k: calls.append("embed") or [[0.0]]
    index.connect = lambda *a, **k: calls.append("connect")
    os.environ["AGENT_MEMORY"] = "off"
    try:
        assert semantic.recall("fix the price") == []
        assert semantic.remember("a lesson", "trace:y", "fix the price") == 0
        assert calls == [], "148 of 159 eval episodes recalled a lesson an earlier run of the same task wrote"
    finally:
        index.search, index.embed, index.connect = real
        os.environ.pop("AGENT_MEMORY")
