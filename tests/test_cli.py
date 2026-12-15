"""The command line and the printed answer: arguments, preflight, the approval, the rendered report."""
import json
import os
import sys
import tempfile
from pathlib import Path

from helpers import (fake_root, shaped, PLAN_3D14E304, _Patched)
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.budget import BudgetTracker
from agentic_os_harness.engine.loop import Engine


def test_signals_raise_keyboard_interrupt():
    import signal
    import time
    from agentic_os_harness import cli
    original = {signum: signal.getsignal(signum) for signum in (signal.SIGHUP, signal.SIGTERM)}
    cli.interrupt_on_signals()
    try:
        for signum in (signal.SIGHUP, signal.SIGTERM):
            try:
                os.kill(os.getpid(), signum)
                time.sleep(0.2)
                raise AssertionError(f"{signum!r} did not raise")
            except KeyboardInterrupt:
                pass
    finally:
        for signum, handler in original.items():
            signal.signal(signum, handler)


def test_cli_closing_lines_pair_the_trace_with_the_result():
    # The trace note printed above the answer and the result below it: run e21bf786 had 36 lines between
    # them, and the report that joined them again was retyped by whoever read the log.
    from agentic_os_harness.cli import closing_lines
    episode = {"trace_id": "763c5a014be995f5969ba75027af42fe", "result": "success", "stop_reason": "completed",
               "rounds": 7, "duration": 79.7, "tokens_in": 688504, "tokens_cached": 562309, "tokens_out": 10857,
               "cost_usd": 1.31}
    assert closing_lines(episode) == (
        "[note] episode recorded, trace 763c5a014be995f5969ba75027af42fe\n"
        "result: success (completed) after 7 rounds, 79.7s, tokens 126195 new + 562309 cached, out 10857, $1.31")


def test_cli_render_answer_prints_the_models_markdown_with_linked_cites():
    # Trace 2ab51d7e: split into claims and tabled per file, an explanation came out as a file index
    # (93 claims in 17 broken tables). The answer is the model's Markdown: the harness links its cites
    # and keeps its line breaks (printed with bare newlines, run 45f7691c was one paragraph).
    from agentic_os_harness import cli
    x = "api/app/models/x.rb"
    episode = {"steps": [{"name": "locate", "notes": "api/app/models/z.rb: only lists columns", "evidence":
                          "A receipt reaches a product through its lines (api/app/models/x.rb:8-10).\n"
                          "\n"
                          "## What saving does\n"
                          "1. It creates the line `api/app/models/x.rb:40`, then :44 raises.\n"
                          "2. Already a link: [x.rb:50](api/app/models/x.rb#L50).\n"
                          "```ruby\n"
                          "receipt.lines.create!  # api/app/models/x.rb:40\n"
                          "```"}]}
    # The notes are the gate's, not the reader's; the harness's own count sits above the text and the
    # Files/Rollback/Verify/Unchecked lines below it (jerabot's shape; trace 0d3684f7 had neither).
    assert cli.render_answer(episode).splitlines() == [
        "Evidence: 0 files read · 0 written · graph calls 0 · gates: none run",
        "",
        f"A receipt reaches a product through its lines ([x.rb:8-10]({x}#L8-L10)).  ",
        "",
        "## What saving does  ",
        f"1. It creates the line [x.rb:40]({x}#L40), then [x.rb:44]({x}#L44) raises.  ",
        f"2. Already a link: [x.rb:50]({x}#L50).  ",
        "```ruby",
        "receipt.lines.create!  # api/app/models/x.rb:40",
        "```",
        "",
        "📁 **Files:** none",
        "",
        "↩️ **Rollback:** nothing written",
        "",
        "✅ **Verify:** no gate ran",
        "",
        "⚠️ **Unchecked:** none",
    ]
    # Only the last finished step is the answer: printed one under the other as "## reproduce … ## verify",
    # trace 0d3684f7 opened with 47 unrelated suite errors and said the fix twice.
    two = {"steps": [{"name": "reproduce", "status": "done", "evidence": "SUMMARY runs=3"},
                     {"name": "fix", "status": "done", "evidence": "wrote it"},
                     {"name": "verify", "status": "done", "evidence": "**Goal:** x\n1. api/app/models/x.rb:4 - y - tsc ok"}],
           "result": "success", "written": ["api/app/models/x.rb"], "files_read": ["api/app/models/x.rb", "api/app/models/z.rb"],
           "graph_calls": 4, "gates": {"run_tests": "SUMMARY runs=627 failures=0 errors=0", "run_rubocop": "ok"}}
    root = fake_root()
    (root / "api/.git").mkdir(parents=True)  # the Rollback line names the repository the written file sits in
    lines = cli.render_answer(two).splitlines()
    assert lines[0] == ("Evidence: 2 files read · 1 written · graph calls 4 · gates: "
                        "run_tests SUMMARY runs=627 failures=0 errors=0; run_rubocop ok")
    assert "## verify" not in lines and "wrote it" not in lines and "SUMMARY runs=3" not in lines
    # The plan / report shape reads as sections: run 6f26f9ac printed Goal, Prior art, five steps and Discarded
    # as one block of "**Goal:** …  " lines. Each label is a heading with air around it; the steps are spaced.
    # A plan or report opens with a five-line summary read alone before the detail (an ADHD reader: SKILL.md
    # "How the plan is drawn"), and each section heading carries its fixed icon.
    assert lines[2:10] == ["```", "Goal:      x", "Files:     1 written · 1 read", "Steps:     1",
                           f"Rollback:  git -C {root.resolve()}/api checkout -- app/models/x.rb",
                           "Verify:    run_tests: SUMMARY runs=627 failures=0 errors=0; run_rubocop: ok", "```", ""], lines[2:10]
    assert lines[10:17] == ["## 🎯 Goal", "", "x  ", "", "## 🪜 Steps", "", "1. [x.rb:4](api/app/models/x.rb#L4) - y - tsc ok  "]
    assert lines[-7] == "📁 **Files:** written: api/app/models/x.rb · read: api/app/models/z.rb"
    assert lines[-5] == f"↩️ **Rollback:** `git -C {root.resolve()}/api checkout -- app/models/x.rb`", lines[-5]
    only = {**two, "files_read": ["api/app/models/x.rb"], "created": ["api/app/models/x.rb"]}
    assert "📁 **Files:** written: api/app/models/x.rb" in cli.render_answer(only), "run e7adf0ab printed '…x.tsnone'"
    assert "↩️ **Rollback:** `rm api/app/models/x.rb`" in cli.render_answer(only), "a created file is deleted, not checked out"
    assert "Rollback:  rm api/app/models/x.rb" in cli.render_answer(only), "the summary says the same undo"
    assert lines[-3] == "✅ **Verify:** run_tests: SUMMARY runs=627 failures=0 errors=0; run_rubocop: ok"
    assert lines[-1] == "⚠️ **Unchecked:** none" and lines[-2] == lines[-4] == lines[-6] == lines[-8] == ""
    planned = {**two, "result": "planned", "stop_reason": "awaiting approval", "trace_id": "0d3684f705973428", "written": [],
               "gates": {}, "steps": two["steps"][:1] + [{"name": "diagnose", "status": "done", "evidence": "**Goal:** p"},
                                                          {"name": "fix", "status": "pending", "evidence": ""}]}
    lines = cli.render_answer(planned).splitlines()
    assert lines[3:7] == ["Goal:      p", "Files:     0 written · 2 read", "Steps:     0", "Rollback:  nothing written yet"]
    assert lines[10:13] == ["## 🎯 Goal", "", "p  "] and "↩️ **Rollback:** nothing written yet" in lines
    assert lines[-1] == "⚠️ **Unchecked:** nothing built yet: approve with --resume 0d3684f7", lines[-1]
    # Both spellings of Discarded the models wrote (4dff51e8 inline after the label, 6f26f9ac as bullets below it);
    # a plan's "Prior art" and the Discarded bullets keep their text, and a paragraph between steps stays one.
    shaped = {**planned, "steps": planned["steps"][:1] + [{"name": "diagnose", "status": "done", "evidence":
              "**Goal:** g\n**Prior art:** none\n1. a\n2. b\nno suite ran.\n**Discarded:**\n- c\nDiscarded: d; e"}]}
    assert cli.render_answer(shaped).splitlines()[5] == "Steps:     2"
    assert cli.render_answer(shaped).splitlines()[10:-8] == [
        "## 🎯 Goal", "", "g  ", "", "## 🔁 Prior art", "", "none  ", "", "## 🪜 Steps", "", "1. a  ", "", "2. b  ",
        "no suite ran.  ", "", "## ✂️ Discarded", "", "- c  ", "", "## ✂️ Discarded", "", "d; e  "]


def test_cli_render_answer_resolves_short_cites_against_the_files_the_run_read():
    # Trace 03895bd5: the model shortened its cites (":17", "ProductList.tsx:157"). A link needs the
    # file the run read; a name the run never saw, or a ":NN" with no file on its line, gets none.
    from agentic_os_harness import cli
    read = ("frontend/src/views/products/ProductList.tsx", "api/app/models/package_item.rb",
            "frontend/src/views/products/ProductForm/components/PackageItemsCard.tsx")
    episode = {"steps": [{"name": "locate", "evidence":
                          "The price lives on the variant (api/app/models/product_variant.rb:8-10, :17).\n"
                          "- The list shows the first variant's price (ProductList.tsx:157-160).\n"
                          "- The form adds IEPS (PackageItemsCard.tsx:83) and Unknown.tsx:9 does not.\n"
                          "- Totals (PackageItemsCard.tsx:202, 514-520) cover PackageItemsCard.tsx:83, 2 rows.\n"
                          "Later line: :12 names no file."}],
               "trace": [{"role": "assistant", "tool_calls": [
                   {"function": {"name": "read_file", "arguments": json.dumps({"path": path})}} for path in read]}]}
    variant = "api/app/models/product_variant.rb"
    card = "frontend/src/views/products/ProductForm/components/PackageItemsCard.tsx"
    assert cli.render_answer(episode).splitlines()[2:-8] == [
        f"The price lives on the variant ([product_variant.rb:8-10]({variant}#L8-L10), "
        f"[product_variant.rb:17]({variant}#L17)).  ",
        "- The list shows the first variant's price "
        "([ProductList.tsx:157-160](frontend/src/views/products/ProductList.tsx#L157-L160)).  ",
        f"- The form adds IEPS ([PackageItemsCard.tsx:83]({card}#L83)) and Unknown.tsx:9 does not.  ",
        # Trace f10e206a: "(receive_goods.rb:156-162, 323-349)" left its second span unlinked, seven times.
        f"- Totals ([PackageItemsCard.tsx:202]({card}#L202), [PackageItemsCard.tsx:514-520]({card}#L514-L520)) "
        f"cover [PackageItemsCard.tsx:83]({card}#L83), 2 rows.  ",
        "Later line: :12 names no file.  ",
    ]
    assert cli.render_answer(episode).splitlines()[0] == "Evidence: 3 files read · 0 written · graph calls 0 · gates: none run"


def test_cli_resume_of_a_completed_episode_without_a_new_instruction_says_so():
    from agentic_os_harness import cli
    from agentic_os_harness.memory import episodic
    import pytest
    done = {"trace_id": "cd25c683448606ae38368230de07dbd8", "instruction": "Question: where is the price?",
            "family": "question", "steps": [{"name": "locate", "goal": "g", "status": "done", "evidence": "e"}]}
    # main() loads the harness's .env into the process: put back, or this machine's settings reach every later test.
    real = (sys.argv, episodic.load, dict(os.environ))
    sys.argv, episodic.load = ["agentic-os-harness", "--resume", "cd25c683"], lambda trace: done
    try:
        with pytest.raises(SystemExit) as stop:
            cli.main()
    finally:
        sys.argv, episodic.load, kept = real
        os.environ.clear()
        os.environ.update(kept)
    assert "already completed" in str(stop.value) and "cd25c683" in str(stop.value), stop.value


def test_the_cli_prints_the_answer_before_the_postmortem():
    from agentic_os_harness import cli
    from agentic_os_harness.engine import loop
    import pytest
    order = []

    class FakeEngine:
        def __init__(self, on_event=None, defer_postmortem=False):
            assert defer_postmortem, "the answer must not wait for the lesson"

        def run(self, instruction, resume=None, approve=True, approval=None, on_planned=None):
            return {"trace_id": "abc", "result": "success", "stop_reason": "completed", "rounds": 1, "duration": 1.0,
                    "steps": [{"name": "locate", "evidence": "THE ANSWER"}], "trace": []}

        def wait(self):
            order.append("wait")

    real = (sys.argv, loop.Engine, cli.print_answer, cli.closing_lines, cli.printer, cli.preflight)
    kept = dict(os.environ)  # main() loads the harness's .env: put back with the rest
    os.environ["AGENT_ENGINE"] = "steps"  # the step engine's deferred postmortem is what this test orders
    sys.argv, loop.Engine = ["agentic-os-harness", "why"], FakeEngine
    cli.print_answer = lambda episode: order.append("answer")
    cli.closing_lines = lambda episode: order.append("closing") or ""
    cli.printer = lambda kind, text: order.append(text.split(",")[0])
    cli.preflight = lambda: ([], ["no tsc"])
    try:
        with pytest.raises(SystemExit) as stop:
            cli.main()
        cli.preflight = lambda: (["phoenix unreachable"], [])
        with pytest.raises(SystemExit) as refused:
            cli.main()
    finally:
        sys.argv, loop.Engine, cli.print_answer, cli.closing_lines, cli.printer, cli.preflight = real
        os.environ.clear()
        os.environ.update(kept)
    assert order == ["preflight: no tsc", "preflight ok (1 warning)", "answer ready", "answer", "wait", "closing"] \
        and stop.value.code == 0, order
    assert refused.value.code == "preflight failed, nothing run:\n  phoenix unreachable", "no engine, no token"


def test_the_report_prints_understood_the_items_the_budget_and_the_pending_ones():
    from dataclasses import asdict
    from agentic_os_harness import cli
    items = [asdict(i) for i in planner.items(PLAN_3D14E304)]
    understood = {"verb": "agregar", "must_not": ["no demasiadas pruebas"], "scope": ["controllers"], "all": True, "assumes": []}
    planned = {"steps": [{"name": "locate", "status": "done", "evidence": shaped("api/app/x.rb:1")}], "result": "planned",
               "stop_reason": "awaiting approval", "trace_id": "3d14e304abcd", "items": items, "understood": understood,
               "written": [], "files_read": ["api/app/x.rb"]}
    text = cli.render_answer(planned)
    assert ("**Understood:** verb: agregar; must not: no demasiadas pruebas; scope: controllers (all of it); assumes: nothing"
            in text), text
    assert "**Items:** done 0/5" in text and "**Budget:** 5 items → up to 32 more rounds, ~16 min at the measured pace" in text, text
    assert "**Pending:**" not in text, "nothing is pending before the build"
    items[0]["status"], items[1]["status"], items[1]["reason"] = "done", "deferred", "needs fixtures"
    paused = {**planned, "result": "paused", "stop_reason": "paused (round budget spent (32); done 1/5 · pending: 3, 6, 11)",
              "steps": planned["steps"] + [{"name": "fix", "status": "pending", "evidence": ""}]}
    text = cli.render_answer(paused)
    assert "**Items:** done 1/5 · deferred: 2 (needs fixtures)" in text, text
    assert "**Pending:** 3, 6, 11 — continue with `--resume 3d14e304`" in text and "**Budget:**" not in text
    assert ("⚠️ **Unchecked:** paused (round budget spent (32); done 1/5 · pending: 3, 6, 11): continue with --resume 3d14e304"
            in text), text


def test_a_finished_build_offers_commits_or_a_pull_request():
    from agentic_os_harness import cli
    fake_root()
    built = {"result": "success", "family": "add", "written": ["api/app/models/a.rb"], "created": ["api/app/models/a.rb"],
             "files_read": [], "steps": [], "trace_id": "ab" * 16}
    assert cli.footer_lines(built)[-1] == ("**Next:** commits on the current branch → `--resume abababab commits` · "
                                           "pull request → `--resume abababab pr`")
    for other in ({**built, "result": "planned"}, {**built, "family": "question"}, {**built, "family": "commit"},
                  {**built, "written": []}):
        assert not cli.footer_lines(other)[-1].startswith("**Next:**"), other


# ── Run b7162acf (2026-11-08): what its report, gates and context got wrong ──────────────────────────────────────


def test_rollback_reverts_the_commits_the_run_made():
    # The commit run's report printed `git checkout -- … && rm <tests>` for a clean tree: nothing to check out,
    # and the rm deleted two committed test files while the commits stayed.
    from agentic_os_harness import cli
    from agentic_os_harness.tools.format import ToolResult
    root = fake_root()
    (root / ".git").mkdir()
    (root / "api").mkdir()
    eng = Engine.__new__(Engine)
    eng.on_event = lambda kind, text: None
    eng._refresh_commits = lambda: None
    tracker = BudgetTracker()
    eng._track("git_commit", {"message": "m", "paths": ["api/a.rb"]},
               ToolResult(True, "4ce98a8 Add route\n api/a.rb | 1 +", size=1), tracker)
    eng._track("git_commit", {"message": "n", "paths": ["api/b.rb"]},
               ToolResult(True, "edf98d6 Add service\n api/b.rb | 1 +", size=1), tracker)
    assert tracker.commit_shas == ["4ce98a8", "edf98d6"]
    episode = {"written": ["api/a.rb", "api/b.rb"], "created": ["api/b.rb"], "commits": ["4ce98a8", "edf98d6"],
               "result": "success"}
    repo = root.resolve()  # macOS: /var/folders is /private/var/folders once resolved
    assert cli.rollback_text(episode) == f"git -C {repo} revert --no-edit edf98d6 4ce98a8", cli.rollback_text(episode)
    episode["commits"] = []
    assert cli.rollback_text(episode) == f"git -C {repo} checkout -- api/a.rb && rm api/b.rb"

    class Fake:
        tokens_in = tokens_cached = tokens_out = 0
        cost_usd = 0.0
    eng.llm = eng.light = Fake()
    eng.defer_postmortem = False
    with _Patched():
        recorded = eng._episode("commits", "commit", [], "completed", tracker, 0, [], prior={"commits": ["aaa1111"]})
    assert recorded["commits"] == ["aaa1111", "4ce98a8", "edf98d6"], "the resumed run's commits travel with this run's"


def test_wait_for_approval_reads_the_users_word_from_the_approvals_file():
    from agentic_os_harness import cli
    real = cli.APPROVALS
    cli.APPROVALS = Path(tempfile.mkdtemp()) / "approvals"
    os.environ["AGENT_APPROVAL_WAIT"] = "0"
    try:
        assert cli.wait_for_approval("abcdef0123456789") is None, "no file within the wait: the run ends as planned"
        assert cli.APPROVALS.is_dir(), "the wait creates the directory the user writes into"
        for word, expected in (("ok", "ok"), ("Implementa\n", "ok"), ("dale", "ok"), ("", "ok"), ("no", None),
                               ("faltan los tests de la API", "faltan los tests de la API")):
            (cli.APPROVALS / "abcdef01").write_text(word)
            os.environ["AGENT_APPROVAL_WAIT"] = "5"
            assert cli.wait_for_approval("abcdef0123456789") == expected, word
            assert not (cli.APPROVALS / "abcdef01").exists(), "the word is consumed"
    finally:
        cli.APPROVALS = real
        os.environ.pop("AGENT_APPROVAL_WAIT", None)


def test_the_engine_leaves_the_episode_recorded_note_to_the_cli():
    # The log carried "[note] episode recorded" three times: before "answer ready" at the plan and twice at the end;
    # cli.closing_lines is the one line the log reader waits for.
    from agentic_os_harness.memory import episodic, semantic
    from agentic_os_harness.reflect import postmortem
    eng = Engine.__new__(Engine)
    eng.llm = eng.light = type("B", (), {"tokens_in": 0, "tokens_out": 0})()
    events = []
    eng.on_event = lambda kind, text: events.append(text)
    real = postmortem.lessons, episodic.record, semantic.remember
    postmortem.lessons, episodic.record, semantic.remember = (lambda llm, e: ""), (lambda e: None), (lambda *a: 0)
    try:
        eng._close_episode({"stop_reason": "completed", "result": "success", "family": "bug", "trace_id": "ab" * 16}, "i",
                           type("C", (), {"span_id": 1})())
    finally:
        postmortem.lessons, episodic.record, semantic.remember = real
    assert events == [], events


def test_the_result_line_names_a_pause_once():
    from agentic_os_harness import cli
    episode = {"result": "paused", "stop_reason": "paused (gates: gates unavailable: run_eslint: env exited 2; done 3/3)",
               "rounds": 19, "duration": 144.3, "tokens_in": 10, "tokens_cached": 4, "tokens_out": 2, "cost_usd": 0.47}
    assert cli.result_line(episode).startswith(
        "result: paused (gates: gates unavailable: run_eslint: env exited 2; done 3/3) after 19 rounds"), cli.result_line(episode)
    done = {**episode, "result": "success", "stop_reason": "completed"}
    assert cli.result_line(done).startswith("result: success (completed) after 19 rounds")
