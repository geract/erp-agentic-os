"""What the harness reads for the model before it asks: the nodes and files a question or its lessons name, the files
an approved plan cites, the red test and the file it exercises, the files a coverage refusal left owed. Each lands in
the transcript as a round the model asked for, so the gates count it as read."""
import json
import re

from agentic_os_harness import layout
from agentic_os_harness.engine import planner
from agentic_os_harness.engine.calls import subject_of
from agentic_os_harness.graph import local as graph_local
from agentic_os_harness.tools import files, registry


# The line a lesson cites travels with the path: `jsonApi.ts:676-681` seeds the window that holds 676, not 1-100.
LESSON_PATH = re.compile(rf"\b({layout.path_pattern()}\.\w+)(?::(\d+))?")
# What a question names that the graph may hold: a constant (TenantScoped, Accounting::PostInvoice), optionally with
# its method (Product.recent, Product#recent), and repository paths. Resolved against the graph before round 1.
NAMED = re.compile(rf"\b[A-Z]\w+(?:::[A-Z]\w+)*(?:[#.]\w+[?!]?)?|\b{layout.path_pattern()}\.\w+")
SEEDS = 4  # nodes seeded at most: more is a map, not a question


def seed_targets(instruction: str, graph) -> list[tuple[str, str]]:
    """The graph nodes the instruction names, each with its file: read before round 1 so the first reply can be the
    answer (question_tenant_scoping spent rounds 1-3 reading tenant_scoped.rb and its callers). Product.recent is
    looked up as written and as Owner#method; a word that is no node (Question, Current.organization) is skipped."""
    found: list[tuple[str, str]] = []
    # "Question: …" and "Family: question" are the harness's labels, not names the question asks about.
    for word in NAMED.findall(re.sub(r"^\s*\w+:\s*", "", instruction)):
        # Current.organization is no node; Current is: the owner stands when the member does not resolve.
        for candidate in dict.fromkeys((word, word.replace(".", "#", 1), re.split(r"[#.]", word)[0])):
            data = graph.nodes.get(candidate)
            if data and data.get("file") and candidate not in [n for n, _ in found]:
                found.append((candidate, data["file"]))
                break
        if len(found) == SEEDS:
            break
    return found


FAILING_TESTS = 2  # red test files seeded at most: the first two name the bug, the rest its ripples
PLAN_SEEDS = 12  # files of the approved plan read before the build's first reply; a plan past that reads as it goes


def subject_of_test(test: str, graph) -> str | None:
    """The file a red test exercises, as its toolchain reads it off the test: the module a TypeScript test imports from
    its own tree, the class a Ruby test's name carries. Trace 04f033ff reached useAuthority.ts in round 12; the test
    named it on line 2."""
    target = files.resolve(test)
    subject = layout.hook(test, "subject_of_test")
    if subject is None or target is None or not target.is_file():
        return None
    return subject(test, target.read_text(errors="replace"), graph)


class Seeding:
    # Mixed into Engine: a seed is dispatched and tracked like any call (self._track) and told through self.on_event.
    def _fresh_build(self, history, tracker, plan) -> list[str]:
        """The plan is the build's context: a new session with the instruction, the approved plan and the lines it cites.
        Run e6ff15da's build sent 580,000 cached tokens over five rounds, nearly all of them what the plan had read to
        decide. REBASE_STEPS replayed that transcript compacted and cost more than it saved (run 80f36044); this drops it."""
        tracker.plan_trace = list(history)
        del history[1:]
        tracker.outlined.clear()  # the session that saw those outlines is gone
        tracker.shown_whole.clear()  # and the files it was shown
        self.llm.restart()
        self.on_event("note", "build in a session of its own")
        return self._seed(history, tracker, [("read_file", args) for args in planner.cited_windows(plan)[:PLAN_SEEDS]],
                          "cited by the approved plan")

    def _read_owed(self, history, tracker) -> list[str]:
        """The files a coverage refusal named, read into the transcript as a round the model asked for."""
        # Not owed a listing, the plan is owed the shape of what the graph says depends on it, not its text.
        seeds = [("read_file", {**args, "outline": True} if not tracker.owes_listings and not args.get("end_line")
                  and files.long_enough_for_outline(args["path"]) else args) for args in tracker.owed_reads]
        tracker.owed_reads = []
        return self._seed(history, tracker, seeds, "listed and left unread")

    def _seed_question(self, instruction, recalled, history, tracker) -> list[str]:
        """Before round 1: graph_query and read_file of every node the question names, then the files its lessons
        name. The same transcript shape as a round the model asked for, so the gates count them as read."""
        seeds: list[tuple[str, dict]] = []
        try:
            targets = seed_targets(instruction, graph_local.graph())
        except OSError:  # no graph on this machine: the lessons alone seed, as before
            targets = []
        for named, path in targets:
            seeds.append(("graph_query", {"name": named}))
            if path not in [a.get("path") for _, a in seeds] and files.resolve(path) is not None:
                seeds.append(("read_file", {"path": path}))
        reads: dict[str, dict] = {}
        for r in recalled:
            for path, line in LESSON_PATH.findall(r["content"]):
                target = files.resolve(path)
                # Locales are never owed (SURFACED skips them, _track drops them): trace 619dbe42 seeded
                # en.json and es.json lines 1-100 and carried them for fourteen turns.
                if path in reads or layout.skipped(path) or target is None or not target.is_file() \
                        or path in [a.get("path") for _, a in seeds]:
                    continue
                reads[path] = {"path": path, "start_line": int(line)} if line else {"path": path}
        seeds += [("read_file", args) for args in reads.values()]
        return self._seed(history, tracker, seeds, "named by the question or a lesson")

    def _seed_plan(self, history, tracker, plan) -> list[str]:
        """Before fix's first reply on --resume: read_file of every existing file the pending items write or follow."""
        paths: list[str] = []
        for item in planner.pending_items(plan):
            for path in item.targets + item.follows:
                target = files.resolve(path)
                if path not in paths and target is not None and target.is_file():
                    paths.append(path)
        return self._seed(history, tracker, [("read_file", {"path": path}) for path in paths[:PLAN_SEEDS]],
                          "named by the approved plan")

    def _seed_bug(self, history, tracker) -> list[str]:
        """After reproduce, in bug: read_file of each red test (two at most) and of the file it exercises, before
        diagnose's first reply. Trace 04f033ff (23 rounds, 1.6M tokens) read 30 files before useAuthority.ts; the
        repetition whose lesson named it took 10 rounds."""
        try:
            graph = graph_local.graph()
        except OSError:
            graph = None
        seeds: list[tuple[str, dict]] = []
        for test in tracker.failing_tests[:FAILING_TESTS]:
            for path in (test, subject_of_test(test, graph)):
                if path and path not in [a["path"] for _, a in seeds] and files.resolve(path) is not None:
                    seeds.append(("read_file", {"path": path}))
        return self._seed(history, tracker, seeds, "named by the failing test")

    def _seed(self, history, tracker, seeds: list[tuple[str, dict]], why: str) -> list[str]:
        """Run the seeds and append them to the transcript as a round the model asked for: the gates count them as read."""
        if not seeds:
            return []
        calls = [{"id": f"seed_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                 for i, (name, args) in enumerate(seeds)]
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call, (name, args) in zip(calls, seeds, strict=True):
            result = registry.dispatch(name, args, "locate", llm=self.llm)
            self._track(name, args, result, tracker)
            history.append({"role": "tool", "tool_call_id": call["id"], "name": name, "subject": subject_of(args),
                            "content": result.render()})
            self.on_event("tool", f"{name} {subject_of(args)} ok={result.ok} ({why})")
        return [f"{name} {subject_of(args)}" for name, args in seeds]
