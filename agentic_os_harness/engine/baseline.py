"""What the tree carried before this run wrote: tsc errors project-wide, rubocop and eslint offences per file.

The gates judge a written file by what is new in it, not by zero (frontend/CLAUDE.md: tsc already fails;
api/app/models/product.rb carries two Style offences). One place for the three: run dcc41ecc had tsc and rubocop
judged this way and eslint by its exit code, so a `no-unused-vars` that predated it (ServiceOrderLinesManager.tsx:262
at HEAD) sent the build back to fix, where the model deleted a line the plan never named."""
import os
import re
import threading

from agentic_os_harness import layout
from agentic_os_harness.engine import proof
from agentic_os_harness.tools import files, node, ruby
from agentic_os_harness.tools.format import ToolResult

TSC_LINE = re.compile(r"^(\S+?)\(\d+,\d+\): (error TS.*)$")           # src/x.ts(9,2): error TS2322: y
RUBOCOP_LINE = re.compile(r"^(\S+?):(\d+:\d+): \w: (?:\[Correctable\] )?(\S+): (.*)$")  # app/x.rb:51:21: C: [Correctable] Cop: y
# eslint's stylish output: the file's absolute path on its own line, then `  262:15  error  'x' is never used  rule`.
# Warnings are not the gate's: eslint exits 0 on them.
ESLINT_LINE = re.compile(r"^\s+(\d+:\d+)\s+error\s+(.*?)\s{2,}(\S+)$")
GATE_OK = {"run_rubocop": "rubocop_ok", "run_tsc": "tsc_ok", "run_eslint": "eslint_ok"}
# An offence is the same one wherever the edit moved it: keyed by (rule, message), its position kept for the verdict.
Offences = dict[str, dict[tuple[str, str], str]]
DIGITS = re.compile(r"\d+")


def placeless(offence: tuple[str, str]) -> tuple[str, str]:
    """An offence without the numbers of its message. rubocop writes the line into some ("end at 52, 0 is not aligned
    with module at 4, 2."): d09 of experiment 31 deleted 28 lines above two such `end`s its controllers already had, the
    gate read them as six new offences and the replan re-indented lines the task never named."""
    rule, why = offence
    return rule, DIGITS.sub("#", why)


def tsc_errors(lines) -> set[tuple[str, str]]:
    return {(m.group(1), m.group(2)) for m in map(TSC_LINE.match, lines) if m}


def rubocop_offences(content: str) -> Offences:
    """Offences per file, the path as the model names it (api/app/x.rb): rubocop prints it relative to api/."""
    found: Offences = {}
    for m in filter(None, map(RUBOCOP_LINE.match, content.splitlines())):
        found.setdefault(f"{layout.API_DIR}/{m.group(1)}", {})[(m.group(3), m.group(4))] = m.group(2)
    return found


def eslint_errors(content: str) -> Offences:
    """Errors per file as (rule, message), the path as the model names it: eslint prints it absolute."""
    found: Offences = {}
    current = ""
    # As set and as resolved: macOS prints /var/… for a /private/var/… tree, and eslint prints what it was given.
    roots = {r.rstrip("/") for r in (os.environ.get("ERP_ROOT", ""), str(files.root()) if "ERP_ROOT" in os.environ else "") if r}
    for line in content.splitlines():
        if line and not line[0].isspace() and "/" in line:
            current = line.strip()
            for root in roots:
                if current.startswith(root + "/"):
                    current = current[len(root) + 1:]
                    break
            continue
        m = ESLINT_LINE.match(line)
        if m and current:
            found.setdefault(current, {})[(m.group(3), m.group(2))] = m.group(1)
    return found


class Baselines:
    def __init__(self):
        self.tsc: set[tuple[str, str]] | None = None
        self.tsc_thread: threading.Thread | None = None
        self.rubocop: dict[str, set[tuple[str, str]]] = {}
        self.eslint: dict[str, set[tuple[str, str]]] = {}
        self.new: dict[str, list[str]] = {}  # per gate tool: the lines of what is new in the written files
        self.old: dict[str, str | None] = {}  # each file as it was before the run wrote it (BudgetTracker.pre_write)

    def start_tsc(self):
        # The whole-project tsc (11-19 s in trace 0d3684f7) overlaps the diagnosis; the gate joins it when it first judges.
        if not node.tsc_installed():
            return

        def measure():
            try:
                found = node.tsc_errors()
            except Exception:  # no node, no frontend: the gate then judges as before, against zero
                found = ToolResult(False)
            self.tsc = set() if isinstance(found, ToolResult) else tsc_errors(found)
        self.tsc_thread = threading.Thread(target=measure, daemon=True)
        self.tsc_thread.start()

    def tsc_before(self) -> set[tuple[str, str]]:
        """The pre-run tsc errors, waiting for the thread that measures them when it is still running."""
        if self.tsc_thread is not None:
            self.tsc_thread.join(timeout=300)
            self.tsc_thread = None
        return self.tsc or set()

    def measure(self, path: str, note=lambda text: None):
        """Before the first write to an existing file: the offences it carries (rubocop for api/ Ruby, ~1.0 s a file;
        eslint for frontend/ TypeScript), once per file."""
        if path in self.rubocop or path in self.eslint:
            return
        if path.endswith(".rb") and layout.in_api(path):
            label, tool, parse, store = "rubocop", ruby.run_rubocop, rubocop_offences, self.rubocop
        elif path.endswith((".ts", ".tsx")) and layout.in_frontend(path):
            label, tool, parse, store = "eslint", node.run_eslint, eslint_errors, self.eslint
        else:
            return
        target = files.resolve(path)
        if target is None or not target.is_file():
            return  # a file this run creates carries nothing yet
        try:
            result = tool([path])
        except Exception:  # no ruby with prism, no node: the gate then judges as before, against zero
            return
        store[path] = set(parse(result.content).get(path, {}))
        if store[path]:
            note(f"{label} baseline: {len(store[path])} offences already in {path}")

    def _before(self, name: str, path: str) -> set[tuple[str, str]]:
        """What the file carried before the run, asked only of a file the gate found something in. Measured before every
        first write it blocked the build, 20 s of run fcde00df's fix, for files that came back clean. The gates have ended
        when this runs (they are tracked after they all finish), so nothing else reads the file while it is put back."""
        rubocop = name == "run_rubocop"
        store, tool, parse, label = ((self.rubocop, ruby.run_rubocop, rubocop_offences, "rubocop") if rubocop
                                     else (self.eslint, node.run_eslint, eslint_errors, "eslint"))
        target = files.resolve(path)
        if path in store or self.old.get(path) is None or target is None or not target.is_file():
            return store.get(path, set())
        kept = target.read_bytes()
        try:
            target.write_text(self.old[path])
            store[path] = set(parse(tool([path]).content).get(path, {}))
        except Exception:  # no ruby with prism, no node: the gate then judges as before, against zero
            store[path] = set()
        finally:
            target.write_bytes(kept)
        return store[path]

    def red_before(self, suite: str, tests: list[str], written: set[str]) -> ToolResult:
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
            return (node.run_vitest if suite == "vitest" else ruby.run_tests)(tests)
        finally:
            for target, data in kept.items():
                if data is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(data)

    def judge(self, name: str, result, written: set[str]) -> bool:
        """Whether the gate accepts the tool's result for the files the run wrote: red on pre-existing offences only,
        or on files the run did not write, is green here. What is new is kept in `new[name]` for the verdict."""
        if name == "run_tsc":
            # Judged against what the run wrote, not against the paths the model chose to name.
            mine_in = {layout.frontend_relative(p) for p in written if layout.in_frontend(p)}
            mine = {(p, m) for p, m in tsc_errors(result.content.splitlines()) if p in mine_in}
            fresh = (mine - self.tsc_before()) if mine else set()
            self.new[name] = sorted(f"{p}: {m}" for p, m in fresh)
            return (result.ok or bool(mine)) and not fresh
        parse = rubocop_offences if name == "run_rubocop" else eslint_errors
        found = parse(result.content)
        self.new[name] = sorted(f"{p}:{pos} {why} ({rule})" for p in written
                                for (rule, why), pos in found.get(p, {}).items()
                                if placeless((rule, why)) not in map(placeless, self._before(name, p)))
        return result.ok or (bool(found) and not self.new[name])

    def accepted(self, name: str, result, tracker) -> bool:
        """The tool said red and the gate said green: the offences predate the run or sit in other files."""
        return name in GATE_OK and getattr(tracker, GATE_OK[name], False) and not result.ok
