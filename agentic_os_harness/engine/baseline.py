"""What the tree carried before this run wrote: a typecheck's errors project-wide, a linter's offences per file.

The gates judge a written file by what is new in it, not by zero (frontend/CLAUDE.md: tsc already fails;
api/app/models/product.rb carries two Style offences). One place for every check that reports findings: run dcc41ecc
had tsc and rubocop judged this way and eslint by its exit code, so a `no-unused-vars` that predated it
(ServiceOrderLinesManager.tsx:262 at HEAD) sent the build back to fix, where the model deleted a line the plan never
named. Which checks there are, and how each one's output reads, is the adapters' (layout.checks)."""
import re
import threading

from agentic_os_harness import layout
from agentic_os_harness.engine import proof
from agentic_os_harness.tools import files

# An offence is the same one wherever the edit moved it: keyed by (rule, message), its position kept for the verdict.
Offences = dict[str, dict[tuple[str, str], str]]
DIGITS = re.compile(r"\d+")
FINDING_ROLES = ("lint", "typecheck")


def placeless(offence: tuple[str, str]) -> tuple[str, str]:
    """An offence without the numbers of its message. rubocop writes the line into some ("end at 52, 0 is not aligned
    with module at 4, 2."): d09 of experiment 31 deleted 28 lines above two such `end`s its controllers already had, the
    gate read them as six new offences and the replan re-indented lines the task never named."""
    rule, why = offence
    return rule, DIGITS.sub("#", why)


class Baselines:
    def __init__(self):
        self.whole: dict[str, set[tuple[str, str]]] = {}  # per whole-project check (tsc): what the tree carried
        self.threads: dict[str, threading.Thread] = {}
        self.before: dict[str, dict[str, set[tuple[str, str]]]] = {}  # per linter: what each file carried
        self.new: dict[str, list[str]] = {}  # per gate tool: the lines of what is new in the written files
        self.old: dict[str, str | None] = {}  # each file as it was before the run wrote it (BudgetTracker.pre_write)

    def start_whole(self):
        # A whole-project typecheck (tsc: 11-19 s in trace 0d3684f7) overlaps the diagnosis; the gate joins it when it
        # first judges.
        for check in layout.checks(role="typecheck"):
            if check.measure is None or (check.installed is not None and not check.installed()):
                continue

            def measure(check=check):
                try:
                    self.whole[check.name] = set(check.measure())
                except Exception:  # no node, no frontend: the gate then judges as before, against zero
                    self.whole[check.name] = set()
            self.threads[check.name] = threading.Thread(target=measure, daemon=True)
            self.threads[check.name].start()

    def whole_before(self, name: str) -> set[tuple[str, str]]:
        """The pre-run errors of a whole-project check, waiting for the thread that measures them when it still runs."""
        thread = self.threads.pop(name, None)
        if thread is not None:
            thread.join(timeout=300)
        return self.whole.get(name) or set()

    def measure(self, path: str, note=lambda text: None):
        """Before the first write to an existing file: the offences it carries for each linter that reads it (rubocop
        for the ERP's Ruby, ~1.0 s a file; eslint for its TypeScript), once per file."""
        component = layout.component_of(path)
        for check in layout.checks(component.name, "lint") if component else []:
            store = self.before.setdefault(check.name, {})
            if path in store or check.parse is None or not path.endswith(check.suffixes):
                continue
            target = files.resolve(path)
            if target is None or not target.is_file():
                return  # a file this run creates carries nothing yet
            try:
                result = check.run([path])
            except Exception:  # no ruby with prism, no node: the gate then judges as before, against zero
                continue
            store[path] = set(check.parse(result.content).get(path, {}))
            if store[path]:
                note(f"{check.label} baseline: {len(store[path])} offences already in {path}")

    def _before(self, name: str, path: str) -> set[tuple[str, str]]:
        """What the file carried before the run, asked only of a file the gate found something in. Measured before every
        first write it blocked the build, 20 s of run fcde00df's fix, for files that came back clean. The gates have ended
        when this runs (they are tracked after they all finish), so nothing else reads the file while it is put back."""
        check = layout.check(name)
        store = self.before.setdefault(name, {})
        target = files.resolve(path)
        if path in store or self.old.get(path) is None or target is None or not target.is_file():
            return store.get(path, set())
        kept = target.read_bytes()
        try:
            target.write_text(self.old[path])
            store[path] = set(check.parse(check.run([path]).content).get(path, {}))
        except Exception:  # no ruby with prism, no node: the gate then judges as before, against zero
            store[path] = set()
        finally:
            target.write_bytes(kept)
        return store[path]

    def red_before(self, suite: str, tests: list[str], written: set[str]):
        """The named tests run on the tree as it was before the run wrote: every written file put back (one the run
        created, removed), then restored whatever happens, as _before does for one file. What is red here was red
        without the run. The gates have ended when this runs, so nothing else reads the tree meanwhile."""
        kept: dict = {}
        try:
            for path in sorted(written):
                target = files.resolve(path)
                if target is None:
                    continue
                # As proof puts a file back (Engine._prove): what the run saw before its first write, else HEAD's.
                old = self.old[path] if path in self.old else proof.text_at(path)
                kept[target] = target.read_bytes() if target.is_file() else None
                if old is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_text(old)
            return layout.suite(suite).run(tests)
        finally:
            for target, data in kept.items():
                if data is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(data)

    def judge(self, name: str, result, written: set[str]) -> bool:
        """Whether the gate accepts the tool's result for the files the run wrote: red on pre-existing offences only,
        or on files the run did not write, is green here. What is new is kept in `new[name]` for the verdict."""
        check = layout.check(name)
        if check.parse is None:
            self.new[name] = []
            return result.ok  # a check that only exits red or green: nothing says which finding is whose
        if check.measure is not None:
            # Judged against what the run wrote, not against the paths the model chose to name.
            component = layout.component(check.component)
            mine_in = {component.inside(p) for p in written if component.holds(p)}
            mine = {(p, m) for p, m in check.parse(result.content.splitlines()) if p in mine_in}
            fresh = (mine - self.whole_before(name)) if mine else set()
            self.new[name] = sorted(f"{p}: {m}" for p, m in fresh)
            return (result.ok or bool(mine)) and not fresh
        found = check.parse(result.content)
        self.new[name] = sorted(f"{p}:{pos} {why} ({rule})" for p in written
                                for (rule, why), pos in found.get(p, {}).items()
                                if placeless((rule, why)) not in map(placeless, self._before(name, p)))
        return result.ok or (bool(found) and not self.new[name])

    def accepted(self, name: str, result, tracker) -> bool:
        """The tool said red and the gate said green: the offences predate the run or sit in other files."""
        check = layout.check(name)
        return check is not None and check.role in FINDING_ROLES and tracker.ok.get(name, False) and not result.ok
