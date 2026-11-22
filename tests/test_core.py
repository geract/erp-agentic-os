"""The tools the model calls and what formats their results. Until 2026-11-22 every check of the harness
lived in this file; `python tests/test_core.py` still runs them all (the block at the end)."""
import json
import os
import sys
import tempfile
from pathlib import Path

from helpers import (erp_prompt_source, fake_root, ENV_ONLY)
from agentic_os_harness.tools.format import EMPTY_OUTPUT_MESSAGE, ensure_visible, run_command, truncate
from agentic_os_harness.tools import files, registry, ruby
from agentic_os_harness.engine.loop import Engine, TEXT_CALL


def test_truncate_keeps_head_and_tail():
    text = "\n".join(str(i) for i in range(300))
    out = truncate(text)
    lines = out.splitlines()
    assert lines[0] == "0" and lines[-1] == "299" and any("omitted" in l for l in lines)


def test_run_command_keeps_stdout_tail_over_stderr_noise():
    cmd = ["sh", "-c", "seq 80; echo '627 runs, 1 assertions, 4 failures, 0 errors'; seq 200 >&2"]
    assert "627 runs" in run_command(cmd, cwd=".", timeout=10).content


def test_empty_output_message():
    assert ensure_visible("   ") == EMPTY_OUTPUT_MESSAGE


def test_read_file_window_is_300_lines_and_names_every_remaining_window():
    # Trace 619dbe42: a 750-line component took five successive 100-line rounds, each re-reading the
    # whole 120k context; the trailer names every window left so the next reply can ask for them all.
    root = fake_root()
    (root / "a.txt").write_text("\n".join(f"l{i}" for i in range(1, 1001)))
    result = files.read_file("a.txt")
    numbered = [line for line in result.content.splitlines() if "\t" in line]
    assert len(numbered) == 300 and numbered[0].split("\t")[0].strip() == "1"
    assert "continues: 700 more lines" in result.content and "start_line=301, 601, 901" in result.content
    tail = files.read_file("a.txt", start_line=901)
    assert len([line for line in tail.content.splitlines() if "\t" in line]) == 100 and "continues" not in tail.content


def test_read_file_returns_a_file_that_fits_two_windows_whole():
    root = fake_root()
    (root / "b.txt").write_text("\n".join(f"l{i}" for i in range(1, 601)))
    result = files.read_file("b.txt")
    assert len([line for line in result.content.splitlines() if "\t" in line]) == 600
    assert "continues" not in result.content
    (root / "c.txt").write_text("\n".join(f"l{i}" for i in range(1, 602)))
    longer = files.read_file("c.txt")
    assert len([line for line in longer.content.splitlines() if "\t" in line]) == 300
    assert "start_line=301, 601" in longer.content


def test_write_file_rejects_ruby_that_does_not_parse():
    root = fake_root()
    result = files.write_file("x.rb", "def broken(")
    assert not result.ok and "does not parse" in result.error
    assert not (root / "x.rb").exists()


def test_write_file_flags_a_concern_included_with_a_namespace():
    # AGENTS.md: app/services/concerns are top-level constants, included as ::Name (extract/selfcheck.rb).
    root = fake_root()
    result = files.write_file("y.rb", "class Y\n  include Services::Concerns::PaginatedIndex\nend\n")
    assert not result.ok and (root / "y.rb").exists()
    assert "concern_prefix" in result.content and "include ::PaginatedIndex" in result.content
    assert files.write_file("z.rb", "class Z\n  include ::PaginatedIndex\n  include Pagy::Backend\nend\n").ok


def test_write_file_flags_an_index_service_missing_its_overrides():
    root = fake_root()
    (root / "app/services/things").mkdir(parents=True)
    partial = "module Things\n  class IndexService\n    def build_scope\n      @scope\n    end\n  end\nend\n"
    result = files.write_file("app/services/things/index_service.rb", partial)
    assert not result.ok and "index_service_overrides" in result.content
    assert "apply_filters, cache_key_prefix, serializer_class" in result.content


def test_write_file_accepts_clean_ruby():
    fake_root()
    result = files.write_file("ok.rb", "class Ok\n  def value\n    1\n  end\nend\n")
    assert result.ok


def test_paths_outside_root_are_rejected():
    fake_root()
    assert not files.read_file("../../etc/passwd").ok
    assert not files.read_file("/etc/passwd").ok


def test_registry_filters_tools_by_step():
    reproduce = {t["function"]["name"] for t in registry.tools_for_step("reproduce")}
    assert reproduce == {"run_tests", "run_vitest", "finish_step"}
    gates = {t["function"]["name"] for t in registry.tools_for_step("gates")}
    assert {"run_tsc", "run_eslint", "run_vitest", "run_rubocop", "self_check", "run_tests"} <= gates
    fix = {t["function"]["name"] for t in registry.tools_for_step("fix")}
    assert "write_file" in fix and "run_tests" in fix, "fix runs the test file it wrote; the whole suite is the gates step's"
    assert {t["function"]["name"] for t in registry.tools_for_step("verify")} == {"finish_step"}, "no such step"
    assert {t["function"]["name"] for t in registry.tools_for_step("review")} == {"git_status", "git_diff", "read_file", "finish_step"}
    assert {t["function"]["name"] for t in registry.tools_for_step("commit")} == {"git_commit", "finish_step"}
    assert {t["function"]["name"] for t in registry.tools_for_step("publish")} == {"gh_pr_create", "read_file", "finish_step"}


def test_dispatch_refuses_tools_outside_the_step():
    root = fake_root()
    result = registry.dispatch("write_file", {"path": "z.rb", "content": "class Z\nend\n"}, "verify")
    assert not result.ok and not (root / "z.rb").exists()


def test_text_function_calls_are_parsed():
    for text in ['<function=finish_step{"evidence": "a.rb:1"}</function>',
                 '<function=finish_step{"evidence": "a.rb:1"}></function>',
                 '<function=finish_step>{"evidence": "a.rb:1"}</function>']:
        assert TEXT_CALL.findall(text) == [("finish_step", '{"evidence": "a.rb:1"}')]


def test_edit_file_replaces_exactly_one_match():
    root = fake_root()
    (root / "e.rb").write_text("class E\n  def value\n    1\n  end\nend\n")
    assert not files.edit_file("e.rb", "missing", "x").ok
    assert not files.edit_file("e.rb", "end", "end").ok
    assert (root / "e.rb").read_text().count("    1\n") == 1
    assert files.edit_file("e.rb", "    1\n", "    2\n").ok
    assert "    2\n" in (root / "e.rb").read_text()


def test_write_file_refuses_existing_files():
    root = fake_root()
    (root / "w.rb").write_text("class W\nend\n")
    assert not files.write_file("w.rb", "class W2\nend\n").ok
    assert (root / "w.rb").read_text() == "class W\nend\n"


def test_not_a_file_names_files_with_the_same_basename():
    root = fake_root()
    (root / "api/app/services").mkdir(parents=True)
    (root / "api/app/services/stock_manager_service.rb").write_text("class X\nend\n")
    for result in (files.read_file("api/app/models/stock_manager_service.rb"),
                   files.edit_file("api/app/models/stock_manager_service.rb", "a", "b")):
        assert not result.ok and "api/app/services/stock_manager_service.rb" in result.error, result.error


def test_light_backend_is_sonnet_at_low_effort():
    keys = ("AGENT_BACKEND", "AGENT_MODEL_LIGHT", "AGENT_EFFORT")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(AGENT_BACKEND="claude-cli", AGENT_MODEL_LIGHT="sonnet", AGENT_EFFORT="high")
    try:
        engine = Engine()
        assert engine.llm.candidates[0].effort == "high"
        assert engine.light.candidates[0].model == "sonnet" and engine.light.candidates[0].effort == "low"
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_run_tests_refuses_paths_outside_the_repository():
    # `rails test` loads what it is given, so an outside path would run its Ruby.
    refused = ruby.run_tests(paths=["/etc/passwd", "../../elsewhere_test.rb", "frontend/src/x.test.ts"])
    assert refused.ok is False
    assert "not under api/" in refused.error
    assert "/etc/passwd" in refused.error and "frontend/src/x.test.ts" in refused.error


def test_cli_result_line_splits_new_from_cached_tokens_and_prints_the_cost():
    from agentic_os_harness.cli import result_line
    episode = {"result": "success", "stop_reason": "completed", "rounds": 12, "duration": 145.2,
               "tokens_in": 1072880, "tokens_cached": 895978, "tokens_out": 18434, "cost_usd": 1.9376718}
    assert result_line(episode) == ("result: success (completed) after 12 rounds, 145.2s, "
                                    "tokens 176902 new + 895978 cached, out 18434, $1.94")
    unpriced = {**episode, "cost_usd": None, "tokens_cached": 0}
    assert result_line(unpriced).endswith("tokens 1072880 new + 0 cached, out 18434, $?")


def test_the_question_prompt_and_finish_step_agree_on_notes():
    # The reader gets the explanation and the gate gets the dismissed files. A reseed that sent them
    # back into the evidence, or a schema without the field the prompt names, undoes trace 2ab51d7e's fix.
    import re
    src = erp_prompt_source()
    question = " ".join(re.search(r'"question": """(.*?)"""', src, re.S).group(1).split())
    parameters = registry.FINISH_STEP["function"]["parameters"]
    assert "notes" in parameters["properties"] and parameters["required"] == ["evidence"]
    assert "notes" in question and "language of the question" in question and "no headings" not in question
    # "says nothing about what you did not read" was read as "claims nothing": run e21bf786 closed its
    # answer with a "## Lo que no se leyó" section.
    assert "no section, sentence or caveat about what you did not read, run or check" in question


def test_self_check_accepts_repo_relative_paths():
    # Every other tool takes paths relative to the target repo, so that is what the model sends;
    # selfcheck ran them against this repo's cwd and reported the ENOENT as a rule violation.
    # Set outright, not through load_env: fake_root() leaves a temp dir there and load_env setdefaults.
    env_file = Path(__file__).resolve().parents[1] / ".env"
    os.environ["ERP_ROOT"] = next(line.split("=", 1)[1].strip() for line in env_file.read_text().splitlines()
                                       if line.startswith("ERP_ROOT="))
    result = ruby.self_check(["api/app/services/permission_resolver.rb"])
    assert result.ok, result.content


def test_search_repo_accepts_alternation():
    # Round 9 of trace 878d3cd9 searched "session_conversation_id|clifford_scope" and got "No files
    # match.": grep -e reads the pipe as a literal character.
    root = fake_root()
    (root / "api/app").mkdir(parents=True)
    (root / "frontend/src").mkdir(parents=True)
    (root / "api/app" / "a.rb").write_text("uno\n")
    (root / "api/app" / "b.rb").write_text("dos\n")
    (root / "frontend/src" / "c.ts").write_text("dos\n")
    listed = files.search_repo("uno|dos").content.splitlines()
    assert sorted(listed) == ["api/app/a.rb", "api/app/b.rb", "frontend/src/c.ts"], listed


def test_dispatch_span_carries_the_tool_schema():
    # span-tool: the description and schema the model was offered, next to the arguments it sent.
    seen = {}

    class Span:
        def set_input(self, v): seen["in"] = v
        def set_attribute(self, k, v): seen[k] = v
        def set_attributes(self, a): seen.update(a)
        def set_output(self, v): seen["out"] = v
        def set_status(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    root = fake_root()
    (root / "a.txt").write_text("hi\n")
    real = registry.telemetry.tracer
    registry.telemetry.tracer = lambda: type("T", (), {"start_as_current_span": lambda s, *a, **k: Span()})()
    try:
        assert registry.dispatch("read_file", {"path": "a.txt"}, "locate").ok
    finally:
        registry.telemetry.tracer = real
    assert seen["tool.name"] == "read_file" and seen["in"] == {"path": "a.txt"}
    assert seen["tool.description"].startswith("Read a repository file")
    assert json.loads(seen["tool.parameters"])["required"] == ["path"]


def test_vitest_summary_is_read_like_minitests():
    from agentic_os_harness.tools import node
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / "frontend/src").mkdir(parents=True)
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/vitest").write_text("")
    outputs = iter([" Test Files  1 passed (1)\n      Tests  7 passed (7)\n",
                    " Test Files  1 failed | 1 passed (2)\n      Tests  2 failed | 5 passed (7)\n",
                    " Test Files  6 failed | 1 passed (7)\n      Tests  7 passed | 6 skipped (13)\n",
                    "nothing here\n"])
    real = node.run_command
    try:
        node.run_command = lambda cmd, cwd, timeout: ToolResult(True, next(outputs))
        green = node.run_vitest()
        assert green.ok and "SUMMARY runs=7 failures=0 errors=0" in green.content
        red = node.run_vitest(["frontend/src/a.test.ts"])
        assert not red.ok and "SUMMARY runs=7 failures=2 errors=0" in red.content and red.error == "the suite is red"
        broken = node.run_vitest()
        assert not broken.ok and "SUMMARY runs=7 failures=0 errors=6" in broken.content, "a file that does not load is an error"
        assert "could not find the vitest summary" in node.run_vitest().error
    finally:
        node.run_command = real
    outside = node.run_vitest(["api/test/x_test.rb"])
    assert not outside.ok and "not under frontend/" in outside.error


def test_write_file_rejects_typescript_that_does_not_parse():
    # Against the erp's own typescript: the gate reads frontend/node_modules.
    env_file = Path(__file__).resolve().parents[1] / ".env"
    os.environ["ERP_ROOT"] = next(line.split("=", 1)[1].strip() for line in env_file.read_text().splitlines()
                                  if line.startswith("ERP_ROOT="))
    scratch = Path(os.environ["ERP_ROOT"]) / "frontend/src/__harness_probe__.tsx"
    try:
        rejected = files.write_file("frontend/src/__harness_probe__.tsx", "export const a = (\n")
        assert not rejected.ok and "TypeScript does not parse" in rejected.error and "1:" in rejected.content, rejected
        assert not scratch.exists()
        assert files.write_file("frontend/src/__harness_probe__.tsx", "export const a = () => <div />\n").ok
    finally:
        scratch.unlink(missing_ok=True)


def test_ruby_bin_prefers_the_ruby_the_api_pins():
    # Trace 9ecb9e07: the launching shell's ruby was 4.0.1, api/.ruby-version said 4.0.9, and only that one held the gems.
    from agentic_os_harness.tools import format as fmt
    root = fake_root()
    (root / "api").mkdir()
    (root / "api/.ruby-version").write_text("9.9.9\n")
    rbenv = Path(tempfile.mkdtemp())
    pinned = rbenv / "versions/9.9.9/bin/ruby"
    pinned.parent.mkdir(parents=True)
    pinned.write_text("#!/bin/sh\nexit 0\n")
    pinned.chmod(0o755)
    old = os.environ.get("RBENV_ROOT")
    os.environ["RBENV_ROOT"] = str(rbenv)
    fmt.ruby_bin.cache_clear()
    try:
        assert fmt.ruby_bin() == str(pinned)
        (root / "api/.ruby-version").unlink()
        fmt.ruby_bin.cache_clear()
        assert fmt.ruby_bin() != str(pinned), "no pin: the PATH lookup as before"
    finally:
        os.environ.pop("RBENV_ROOT")
        if old is not None:
            os.environ["RBENV_ROOT"] = old
        fmt.ruby_bin.cache_clear()


def test_ruby_children_find_the_pinned_ruby_first_on_path():
    # Trace 839b72d9: Rails ran `system("bin/rails db:test:prepare")`, bin/rails is `#!/usr/bin/env ruby`, the
    # launching shell's 4.0.1 came first, bootsnap died, and every suite said "Migrations are pending".
    from agentic_os_harness.tools import format as fmt
    from agentic_os_harness.tools import ruby
    root = fake_root()
    (root / "api").mkdir()
    (root / "api/.ruby-version").write_text("9.9.9\n")
    rbenv = Path(tempfile.mkdtemp())
    pinned = rbenv / "versions/9.9.9/bin/ruby"
    pinned.parent.mkdir(parents=True)
    pinned.write_text("#!/bin/sh\nexit 0\n")
    pinned.chmod(0o755)
    saved = {key: os.environ.get(key) for key in ("RBENV_ROOT", "RBENV_VERSION")}
    os.environ["RBENV_ROOT"], os.environ["RBENV_VERSION"] = str(rbenv), "4.0.1"
    fmt.ruby_bin.cache_clear()
    seen = []
    real = ruby.run_command
    try:
        found = fmt.run_command(["/bin/sh", "-c", "command -v ruby; echo ${RBENV_VERSION:-unset}"], str(root), 10,
                                env=fmt.ruby_env())
        assert found.content.split() == [str(pinned), "unset"], found.content
        ruby.run_command = lambda cmd, cwd, timeout, env=None: seen.append(env) or fmt.ToolResult(True, "")
        ruby.run_rubocop()
        ruby.run_tests()
        assert len(seen) == 2 and all(env and env["PATH"].startswith(str(pinned.parent)) for env in seen), seen
    finally:
        ruby.run_command = real
        for key, value in saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
        fmt.ruby_bin.cache_clear()


def test_frontend_tools_find_node_and_refuse_an_absent_vitest():
    from agentic_os_harness.tools import node
    from agentic_os_harness.tools.format import ToolResult, node_bin
    root = fake_root()
    (root / "frontend/src").mkdir(parents=True)
    seen = []
    real = node.run_command
    node.run_command = lambda cmd, cwd, timeout: seen.append(cmd) or ToolResult(True, " Tests  1 passed (1)\n")
    try:
        absent = node.run_vitest()
        assert not absent.ok and "vitest is not installed" in absent.error, absent
        assert not seen, "npx would fetch an unpinned vitest and run it"
        (root / "frontend/node_modules/.bin").mkdir(parents=True)
        (root / "frontend/node_modules/.bin/vitest").write_text("")
        (root / "frontend/node_modules/.bin/eslint").write_text("")
        assert node.run_vitest().ok
        node.run_eslint(["frontend/src/a.ts"])
    finally:
        node.run_command = real
    path = f"PATH={os.path.dirname(node_bin())}{os.pathsep}"
    assert len(seen) == 2 and all(any(part.startswith(path) for part in cmd) for cmd in seen), seen


def test_tsc_that_could_not_run_is_not_a_clean_project():
    # With npx off PATH tsc printed nothing and exited 127: no error line read as "0 type errors" and tsc_ok went True.
    from agentic_os_harness.tools import node
    root = fake_root()
    (root / "frontend/node_modules/.bin").mkdir(parents=True)
    (root / "frontend/node_modules/.bin/tsc").write_text("")  # installed: what fails here is npx, off PATH
    outputs = iter([(127, "", "env: npx: No such file or directory\n"),
                    (2, "src/a.ts(1,1): error TS2322: x\n", ""),
                    (0, "", "")])
    real = node.subprocess.run
    node.subprocess.run = lambda *args, **kwargs: type("P", (), dict(zip(("returncode", "stdout", "stderr"),
                                                                         next(outputs), strict=True)))()
    try:
        broken = node.run_tsc()
        assert not broken.ok and broken.error == "tsc could not run" and "npx" in broken.content, broken
        assert node.run_tsc().error == "type errors in the given files"
        assert node.run_tsc().ok
    finally:
        node.subprocess.run = real


# Trace fcbf202c: a diagnosis that needed no edit took 146 s and $5.43. One read_file of a minified bundle
# was 834,780 characters ($5.12 with the rounds that re-read it), fix spent 31.9 s refusing a finish with
# nothing to write, and locate wrote its finish twice for 43 files a broad search had listed.
def test_read_file_bounds_a_window_in_characters_and_cuts_a_minified_line():
    from agentic_os_harness.tools.format import LINE_MAX, WINDOW_CHARS
    root = fake_root()
    (root / "bundle.js").write_text("\n".join("x" * 300_000 for _ in range(3)))
    bundle = files.read_file("bundle.js")
    assert bundle.ok and len(bundle.content) <= WINDOW_CHARS, len(bundle.content)
    first = bundle.content.splitlines()[0]
    assert f"{300_000 - LINE_MAX} more characters" in first and "search_repo" in first and "path" in first, first[-200:]
    # Lines under the cut still close the window on characters, and every window left is still named.
    (root / "wide.txt").write_text("\n".join(f"{i}:" + "y" * 900 for i in range(1, 101)))
    head = files.read_file("wide.txt")
    assert len(head.content) <= WINDOW_CHARS + 200, len(head.content)
    import re
    named = re.search(r"start_line=([\d, ]+)", head.content).group(1)
    starts = [1] + [int(n) for n in named.replace(" ", "").strip(",").split(",")]
    assert len(starts) > 2, "90,000 characters do not fit one window"
    seen = []
    for start in starts:
        window = files.read_file("wide.txt", start_line=start)
        seen += [int(line.split("\t")[1].split(":")[0]) for line in window.content.splitlines() if "\t" in line]
    assert seen == list(range(1, 101)), "the named windows cover the file once, in order"


def test_search_repo_takes_in_as_the_path():
    # Experiment 46, question_price_views: the model sent `in` as an argument, as the prompt spells the scope,
    # and the call came back "bad arguments for search_repo".
    root = fake_root()
    (root / "api/app").mkdir(parents=True)
    (root / "api/app/a.rb").write_text("uno\n")
    result = registry._call("search_repo", {"pattern": "uno", "in": "api/app"}, "locate")
    assert result.ok and "api/app/a.rb:1: uno" in result.content, result.error or result.content


def test_the_question_seeds_the_graph_and_file_of_what_it_names():
    import networkx as nx
    from agentic_os_harness.engine.loop import seed_targets
    g = nx.DiGraph()
    g.add_node("TenantScoped", kind="module", file="api/app/models/concerns/tenant_scoped.rb", line=6)
    g.add_node("Current", kind="class", file="api/app/models/current.rb", line=5)
    g.add_node("Product.recent", kind="method", file="api/app/models/product.rb", line=30)
    g.add_node("Question", kind="class", file="api/app/models/question.rb", line=1)
    q = ("Question: how does TenantScoped restrict a model's queries to the current organization, and what happens "
         "when Current.organization is nil?")
    assert seed_targets(q, g) == [("TenantScoped", "api/app/models/concerns/tenant_scoped.rb"),
                                  ("Current", "api/app/models/current.rb")]
    assert seed_targets("Question: ¿qué devuelve el scope Product.recent y por qué columna ordena?", g) \
        == [("Product.recent", "api/app/models/product.rb")]
    assert seed_targets("Question: how does the frontend avoid showing stale data?", g) == []
    assert seed_targets("Question: " + " ".join(f"N{i}" for i in range(9)), g) == []


def test_text_calls_run_a_tagged_call_without_arguments():
    # Four of experiment 49's 38 episodes lost a round to `<function=run_vitest></function>`: dropped as "no
    # parameters", the model read "the result didn't come back", called again and drew the nudge.
    from agentic_os_harness.engine.loop import text_calls
    assert text_calls("I'll run it again.\n\n<function=run_vitest></function>") == [("run_vitest", "{}")]
    assert text_calls("<function=run_tests></function>\n<function=self_check></function>") == [("run_tests", "{}"),
                                                                                              ("self_check", "{}")]
    assert text_calls("<function=read_file></function>") == [], "a tool with required arguments stays a broken call"


def test_text_calls_read_the_attribute_form():
    # Trace 27223ec6 round 3: fifteen calls written as <function=name key="value"> and none executed.
    from agentic_os_harness.engine.loop import text_calls
    text = ('<function=read_file path="api/app/controllers/api/v1/service_orders/lines_controller.rb" start_line="170">'
            '</function>\n<function=search_repo pattern="variant\\.(price|cost_price)" path="api/app/serializers"></function>')
    assert [(name, json.loads(args)) for name, args in text_calls(text)] == [
        ("read_file", {"path": "api/app/controllers/api/v1/service_orders/lines_controller.rb", "start_line": 170}),
        ("search_repo", {"pattern": "variant\\.(price|cost_price)", "path": "api/app/serializers"})]


def test_dispatch_times_every_tool():
    # The log said `graph_overview … 0.0s` for a 17 s call: only run_command filled ToolResult.duration.
    import time
    from agentic_os_harness.tools.format import ToolResult

    def sleepy():
        time.sleep(0.05)
        return ToolResult(True, "z")
    registry.SPECS["sleepy"] = {"fn": sleepy, "description": "", "parameters": {"type": "object", "properties": {}},
                                "steps": {"locate"}}
    try:
        assert registry.dispatch("sleepy", {}, "locate").duration >= 0.05
    finally:
        del registry.SPECS["sleepy"]


def test_run_vitest_takes_paths_in_fix_like_run_tests():
    # Runs b7162acf and 80f36044 wrote a frontend test in fix and could not run it there ("unknown tool run_vitest in
    # step fix"); its red surfaced in verify and cost a replan each.
    assert "fix" in registry.SPECS["run_vitest"]["steps"]
    whole = registry._call("run_vitest", {}, "fix")
    assert not whole.ok and whole.error.startswith("in fix run_vitest takes the paths"), whole.error
    # Run dcc41ecc: the replan said "run run_eslint on the files you wrote first" and fix answered "unknown tool".
    for name in ("run_tsc", "run_eslint"):
        assert name in {t["function"]["name"] for t in registry.tools_for_step("fix")}, name
        whole = registry._call(name, {}, "fix")
        assert not whole.ok and whole.error.startswith(f"in fix {name} takes the paths"), whole.error


def test_read_file_end_line_returns_the_range_and_names_the_whole_file():
    # 715 Ruby reads cited in question runs: the cited defs were 29% of the lines read whole (measured 2026-11-08).
    root = fake_root()
    (root / "a.txt").write_text("\n".join(f"l{i}" for i in range(1, 1001)))
    result = files.read_file("a.txt", start_line=10, end_line=20)
    numbered = [line for line in result.content.splitlines() if "\t" in line]
    assert [n.split("\t")[0].strip() for n in numbered][::10] == ["10", "20"] and len(numbered) == 11
    assert "(lines 10-20 of 1000; the whole file: read_file without end_line)" in result.content
    assert "continues" not in result.content
    assert not files.read_file("a.txt", start_line=20, end_line=10).ok
    spec = registry.SPECS["read_file"]["parameters"]["properties"]
    assert spec["end_line"]["type"] == "integer"


def test_the_ts_extractor_carries_the_end_line_too():
    from agentic_os_harness.tools import node
    frontend = os.path.join("/Users/gerardocastro/projects/erp", "frontend")
    if not os.path.isdir(os.path.join(frontend, "node_modules", "typescript")):
        return
    dumped = node.dump_ts(frontend, "src/store/localeStore.ts")
    symbols = [r for r in dumped if r["kind"] == "ts_symbol"]
    assert symbols and all(r["end_line"] >= r["line"] for r in symbols), symbols


def test_text_calls_read_a_json_body_inside_invoke():
    # d06 of experiment 32: every call came as <invoke name="x">{json}</invoke>; with no <parameter> tags list_files ran
    # four times with no path ("api/ frontend/ .git"), search_repo was dropped, and the run stopped with no evidence.
    from agentic_os_harness.engine.loop import text_calls
    text = (' <invoke name="list_files">{"path": "frontend/src/utils"}</invoke> <invoke name="search_repo">'
            '{"pattern": "clabe|CLABE"}</invoke>\n<invoke name="read_file">{"path": "a.ts", "start_line": 3}</invoke>')
    assert [(name, json.loads(args)) for name, args in text_calls(text)] == [
        ("list_files", {"path": "frontend/src/utils"}), ("search_repo", {"pattern": "clabe|CLABE"}),
        ("read_file", {"path": "a.ts", "start_line": 3})]


def test_run_runner_runs_ruby_in_the_test_environment_rolled_back_and_only_before_the_build():
    # Run 4dd8ee02 planned on "lo más probable es que unit_cost salga como un objeto Money": nothing could run the line.
    from agentic_os_harness.tools.format import ToolResult
    fake_root()
    seen = {}
    real = ruby.run_command, ruby.ruby_bin, ruby.ruby_env

    def ran(cmd, cwd, timeout, env=None):
        seen.update(cmd=cmd, timeout=timeout, env=env)
        return ToolResult(True, '{"cents" => 1, "currency_iso" => "MXN"}')
    ruby.run_command, ruby.ruby_bin, ruby.ruby_env = ran, lambda: "ruby", lambda: {"PATH": "/bin"}
    try:
        result = registry.dispatch("run_runner", {"code": "puts Money.new(1).as_json"}, "diagnose")
        in_fix = registry.dispatch("run_runner", {"code": "puts 1"}, "fix")
        empty = registry.dispatch("run_runner", {"code": "  "}, "diagnose")
    finally:
        ruby.run_command, ruby.ruby_bin, ruby.ruby_env = real
    assert result.ok and "currency_iso" in result.content
    assert seen["cmd"][:5] == ["ruby", "bin/rails", "runner", "-e", "test"] and "ActiveRecord::Rollback" in seen["cmd"][5]
    assert seen["env"] == {"PATH": "/bin", "AGENT_RUNNER_CODE": "puts Money.new(1).as_json"} and seen["timeout"] == 60
    assert in_fix.error == "unknown tool run_runner in step fix" and empty.error == "name the Ruby to run"
    offered = {step: [t["function"]["name"] for t in registry.tools_for_step(step)] for step in ("diagnose", "locate", "fix")}
    assert "run_runner" in offered["diagnose"] and "run_runner" in offered["locate"] and "run_runner" not in offered["fix"]


if __name__ == "__main__":
    import importlib
    # The checks that lived in this file until it was split by area (2026-11-22) are still run from here.
    found = dict(globals())
    for module in ("test_backends", "test_cli", "test_engine_resume", "test_engine_runs", "test_evals", "test_gates",
                   "test_graph", "test_planner", "test_research_memory", "test_tracking"):
        found.update(vars(importlib.import_module(module)))
    checks = [fn for name, fn in sorted(found.items()) if name.startswith("test_")]
    passed = 0
    failures = []
    for fn in checks:
        if os.environ.get("CI") and fn.__name__ in ENV_ONLY:
            print(f"{fn.__name__} skipped (needs the local environment)")
            continue
        if fn.__code__.co_argcount:
            print(f"{fn.__name__} skipped (needs a pytest fixture: uv run pytest tests)")
            continue
        # One raise used to abort the run, so a single broken check hid the verdict of every later one.
        try:
            fn()
        except Exception as exc:
            # Formatted once: an assert with no message made str(exc) empty, and splitlines()[0]
            # then raised IndexError here, aborting the very loop this except exists to keep going.
            detail = f"{type(exc).__name__}: {exc}"
            failures.append((fn.__name__, detail))
            print(f"{fn.__name__} FAILED: {detail.splitlines()[0][:160]}")
            continue
        passed += 1
        print(f"{fn.__name__} ok")
    print(f"{passed} checks passed, {len(failures)} failed")
    if failures:
        for name, detail in failures:
            print(f"  {name}: {detail.splitlines()[0][:200]}")
        sys.exit(1)
