"""The Node toolchain of a component (vitest, tsc and eslint, run from its directory on paths the model names from the
root) and what the engine asks of TypeScript code: does it parse, what does a test exercise, what does a change lean on."""
import json
import os
import re
import subprocess
import time
from pathlib import Path

from agentic_os_harness import layout
from agentic_os_harness.tools import files
from agentic_os_harness.tools.format import ToolResult, node_bin, run_command

# vitest's closing lines: " Tests  2 failed | 5 passed (7)", " Tests  7 passed (7)"; a file that does not
# even load prints " Test Files  1 failed (1)" and " Tests  no tests".
TESTS = re.compile(r"^\s*Tests\s+(?:(\d+) failed)?(?: \| )?(?:(\d+) passed)?.*\((\d+)\)", re.M)
FILES_FAILED = re.compile(r"^\s*Test Files\s+(\d+) failed", re.M)
TSC_ERROR = re.compile(r"^(\S+?)\(\d+,\d+\): error TS", re.M)
TSC_LINE = re.compile(r"^(\S+?)\(\d+,\d+\): (error TS.*)$")           # src/x.ts(9,2): error TS2322: y
# eslint's stylish output: the file's absolute path on its own line, then `  262:15  error  'x' is never used  rule`.
# Warnings are not the gate's: eslint exits 0 on them.
ESLINT_LINE = re.compile(r"^\s+(\d+:\d+)\s+error\s+(.*?)\s{2,}(\S+)$")
ESLINT_TOTAL = re.compile(r"^✖ .*$", re.M)  # eslint's closing line: `✖ 2 problems (1 error, 1 warning)`
# The test files a red suite names: ` ❯ src/x.test.ts (7 tests | 1 failed)`. Trace 04f033ff read the output, wrote
# "the vitest output was compacted" and opened 30 files before the one it named.
FAILED = re.compile(r"^\s*❯ (\S+\.tsx?) \([^)]*failed\)", re.M)
RELATIVE_IMPORT = re.compile(r"""from\s+['"](\.{1,2}/[\w./-]+)['"]""")
ALIAS_IMPORT = re.compile(r"""from\s+['"]@/([\w./-]+)['"]""")  # tsconfig.json: "@/*" -> "./src/*"
TS = (".ts", ".tsx")
TS_PARSE = layout.HARNESS / "extract" / "ts_parse.cjs"
TS_EMIT = layout.HARNESS / "extract" / "ts_emit.cjs"
PATHS = {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}}}


FILE_KIND = "ts_file"  # a module is a graph node of its own: imports are file-to-file, and its symbols hang off it


COMMENT = "//"  # how its code comments: the corpus reads the why off those blocks


def app() -> layout.Component:
    return layout.served("node")


def app_root() -> Path:
    return files.root() / app().path


# Named, because the reproduce gate reads it: a suite that does not exist is not a runner that crashed.
NO_VITEST = f"vitest is not installed in {app().path}/; the frontend has no suite to run"


def _env() -> list[str]:
    # A shell without nvm's PATH has no npx, and npx itself runs `env node` (trace 9ecb9e07: exit 127):
    # the directory of the node the graph already runs on goes first.
    # CI and NO_COLOR: vitest and eslint then print plain text the regexes can read.
    return ["env", f"PATH={os.path.dirname(node_bin())}{os.pathsep}{os.environ.get('PATH', '')}",
            "CI=1", "NO_COLOR=1", "FORCE_COLOR=0"]


def _installed(tool: str) -> bool:
    return (app_root() / "node_modules" / ".bin" / tool).exists()


def _missing(tool: str) -> ToolResult:
    # npx fetches the latest release of what the project has not installed and runs that: run 4dd8ee02 (no node_modules)
    # got ESLint 10.15.0 for a project on ^9.17.0 ("env exited 2") and, for tsc, a red banner whose blank first line became
    # the report's Verify line. Said by name, the gates read it as a tool that never ran (gates.UNAVAILABLE).
    return ToolResult(False, error=f"{tool} is not installed in {app().path}/ (npm ci)")


def vitest_installed() -> bool:
    return _installed("vitest")


def tsc_installed() -> bool:
    return _installed("tsc")


def _inside(paths: list[str] | None) -> tuple[list[str], list[str]]:
    outside = [p for p in paths or [] if not app().holds(p) or files.resolve(p) is None]
    return [app().inside(p) for p in paths or []], outside


def run_vitest(paths: list[str] | None = None) -> ToolResult:
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {app().path}/ in the repository: {', '.join(outside)}")
    if not vitest_installed():
        # npx would fetch the latest vitest and run it against a project pinned to another (frontend/package.json);
        # its red would say nothing about the code.
        return ToolResult(False, error=NO_VITEST)
    result = run_command([*_env(), "npx", "vitest", "run", *inside], cwd=str(app_root()), timeout=300)
    if result.timed_out:
        return result
    tests, files_failed = TESTS.search(result.content), FILES_FAILED.search(result.content)
    if tests:
        failed, passed, total = (int(g) if g else 0 for g in tests.groups())
        # The total in parentheses counts skipped tests; a file that failed to load, with no failed test
        # of its own, is an error like a Minitest one.
        total = failed + passed if failed or passed else total
        errors = int(files_failed.group(1)) if files_failed and not failed else 0
    elif files_failed:
        failed, total, errors = 0, 0, int(files_failed.group(1))
    else:
        result.ok = False
        result.error = result.error or "could not find the vitest summary line"
        return result
    result.content += f"\nSUMMARY runs={total} failures={failed} errors={errors}"
    result.ok = failed == 0 and errors == 0
    if not result.ok:
        result.error = "the suite is red"
    return result


def tsc_errors() -> list[str] | ToolResult:
    """Every `path(line,col): error TS…` line of a whole-project tsc, or the ToolResult that says why tsc did not run.
    The gates' baseline reads the whole list: run_tsc shows at most 60 and the project carries 236 (2026-11-06)."""
    if not tsc_installed():
        return _missing("tsc")
    started = time.monotonic()
    try:
        proc = subprocess.run([*_env(), "npx", "tsc", "--noEmit", "-p", "tsconfig.json"], cwd=str(app_root()),
                              capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return ToolResult(False, error="tsc timed out after 300s", duration=time.monotonic() - started, timed_out=True)
    errors = [line for line in proc.stdout.splitlines() if TSC_ERROR.match(line)]
    if proc.returncode != 0 and not errors:
        # A failed exit with no error line is tsc not running: npx off PATH exits 127 in silence, which read
        # as "0 type errors in the project" and passed the gate (trace 9ecb9e07's shell).
        return ToolResult(False, (proc.stderr or proc.stdout).strip()[:500], error="tsc could not run",
                          duration=time.monotonic() - started, size=len(proc.stdout))
    return errors


def run_tsc(paths: list[str] | None = None) -> ToolResult:
    """Type-check the whole frontend; ok when none of the errors sit in the given files. The project
    already fails tsc (frontend/CLAUDE.md), so an empty output is not the bar: no new errors is."""
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {app().path}/ in the repository: {', '.join(outside)}")
    started = time.monotonic()
    errors = tsc_errors()
    if isinstance(errors, ToolResult):
        return errors
    named = [line for line in errors if any(line.startswith(p + "(") for p in inside)]
    body = (f"{len(errors)} type errors in the project, {len(named)} in the given files" if inside
            else f"{len(errors)} type errors in the project") + "\n" + "\n".join(named if inside else errors[:60])
    ok = not named if inside else not errors
    return ToolResult(ok, body.strip(), error="" if ok else "type errors in the given files",
                      duration=time.monotonic() - started, size=sum(len(line) for line in errors))


def run_eslint(paths: list[str] | None = None) -> ToolResult:
    inside, outside = _inside(paths)
    if outside:
        return ToolResult(False, error=f"not under {app().path}/ in the repository: {', '.join(outside)}")
    if not inside:
        return ToolResult(False, error="name the files to lint")
    if not _installed("eslint"):
        return _missing("eslint")
    return run_command([*_env(), "npx", "eslint", *inside], cwd=str(app_root()), timeout=300)


def dump_ts(root: str, target: str) -> list[dict]:
    """Records of the TypeScript extractor over target, relative to the component's directory (frontend/)."""
    proc = subprocess.run([node_bin(), str(layout.HARNESS / "extract" / "ts_dump.mjs"), root, target, f"{app().path}/"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ts_dump.mjs failed: {proc.stderr.strip()[:300]}")
    return [json.loads(line) for line in proc.stdout.splitlines() if line]


def extract(component: layout.Component, root: str, target: str) -> list[dict]:
    """The code graph's records of a file or a directory of the project: modules, symbols, imports, calls."""
    return dump_ts(str(Path(root) / component.path), target)


def extractable(component: layout.Component, root: str) -> bool:
    # The component needs its own typescript (node_modules) to be read; without it the graph is the other components'.
    return (Path(root) / component.path / "node_modules" / "typescript").is_dir()


def tsc_parse(lines) -> set[tuple[str, str]]:
    """The type errors of a tsc output as (path, message), the path as tsc prints it: from the component's directory."""
    return {(m.group(1), m.group(2)) for m in map(TSC_LINE.match, lines) if m}


def tsc_before() -> set[tuple[str, str]]:
    """Every type error the project carries now: what a run is not asked to fix."""
    found = tsc_errors()
    return set() if isinstance(found, ToolResult) else tsc_parse(found)


def eslint_errors(content: str) -> dict:
    """Errors per file as (rule, message), the path as the model names it: eslint prints it absolute."""
    found: dict = {}
    current = ""
    # As set and as resolved: macOS prints /var/… for a /private/var/… tree, and eslint prints what it was given.
    raw = os.environ.get("AGENT_ROOT") or os.environ.get("ERP_ROOT", "")
    roots = {r.rstrip("/") for r in (raw, str(files.root()) if raw else "") if r}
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


def _tsc_line(result) -> str | None:
    # "71 type errors in the project, 3 in the given files" says more than "type errors in the given files". Only a
    # count: run 4dd8ee02's line was the blank red bar npx prints above "This is not the tsc command you are looking for".
    first = next((line.strip() for line in result.content.splitlines() if line.strip()), "")
    return first if first and (result.ok or first[0].isdigit()) else None


def _eslint_line(result) -> str | None:
    total = ESLINT_TOTAL.search(result.content)
    # A green eslint prints the files it read (run 5ec09e0e's Verify line showed a path), not a verdict.
    return total.group(0).strip() if total else "ok" if result.ok else None


def checks(component: layout.Component) -> list:
    return [
        layout.Check("run_vitest", "test", component.name, lambda paths=None: run_vitest(paths), label="vitest",
                     failed=FAILED, installed=lambda: vitest_installed(), baseline=("AGENT_FRONTEND_BASELINE_RUNS", "0"),
                     says={"absent": NO_VITEST,
                           "skipped": f"vitest is not installed in {component.path}/: verify runs tsc and eslint only"}),
        layout.Check("run_tsc", "typecheck", component.name, lambda paths=None: run_tsc(paths), label="tsc",
                     unit="type error", suffixes=TS, parse=tsc_parse, line=_tsc_line, installed=lambda: tsc_installed(),
                     measure=lambda: tsc_before()),
        layout.Check("run_eslint", "lint", component.name, lambda paths=None: run_eslint(paths), label="eslint",
                     unit="error", suffixes=TS, parse=eslint_errors, line=_eslint_line),
    ]


def specs(component: layout.Component) -> dict:
    """The tools this toolchain adds to the registry, worded for any TypeScript project: a profile's [tools.<name>]
    table says what only its project knows (the errors it already carries)."""
    where = f"{component.path}/"
    return {
        "run_vitest": {
            "fn": run_vitest,
            "description": f"Run the vitest suite of {where} and report the summary. Without paths the whole suite runs; "
                           "with paths only those files run. In fix, paths are required: the test file of the plan item "
                           "you just wrote; the gates step runs the whole suite.",
            "parameters": PATHS,
            # In fix too, with paths, as run_tests: runs b7162acf and 80f36044 wrote a frontend test in fix, could not run
            # it there, and met its red in verify (one replan each).
            "steps": {"reproduce", "fix", "gates"},
        },
        "run_tsc": {
            "fn": run_tsc,
            "description": f"Type-check {where} with tsc --noEmit and report the errors in the given files. The bar is no "
                           "new error in them: one the project carried before the run is not yours, and the result says "
                           "when every error shown predates the run. In fix, paths are required: the files you wrote; the "
                           "gates step runs it over every file the run wrote.",
            "parameters": PATHS,
            # In fix too, with paths: run dcc41ecc's replan asked fix to re-check tsc and eslint and fix had neither tool.
            "steps": {"fix", "gates"},
        },
        "run_eslint": {
            "fn": run_eslint,
            "description": f"Run eslint on the given files of {where}. The bar is no new error in the files you wrote: an "
                           "error they carried before the run is not yours to fix, and the result says when the gate "
                           "accepts them. In fix, paths are required: the files you wrote.",
            "parameters": PATHS,
            "steps": {"fix", "gates"},
        },
    }


def parses(path: str, content: str) -> ToolResult | None:
    """Why this TypeScript must not be written, or None. Without the project's own typescript (node_modules) there is
    nothing to parse with: the write goes through unchecked."""
    typescript = app_root() / "node_modules" / "typescript"
    if not typescript.is_dir():
        return None
    check = subprocess.run([node_bin(), str(TS_PARSE), str(typescript), path], input=content, capture_output=True, text=True)
    if check.returncode != 0:
        return ToolResult(False, error="edit rejected: the TypeScript does not parse",
                          content=(check.stdout or check.stderr).strip())
    return None


def _emitted(path: str, text: str) -> str:
    """What TypeScript leaves of the file once its types are erased; the text itself when the compiler is not there."""
    typescript = app_root() / "node_modules" / "typescript"
    if not typescript.is_dir():
        return text
    done = subprocess.run([node_bin(), str(TS_EMIT), str(typescript), path], input=text, capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else text


def executable(path: str, before: str, after: str) -> bool:
    """Whether the change can make a test fail: one that only the compiler reads (a type, a comment) cannot."""
    return _emitted(path, before) != _emitted(path, after)


def subject_of_test(test: str, text: str, graph) -> str | None:
    """The file a red test exercises: the module it imports from its own tree. Trace 04f033ff reached useAuthority.ts
    in round 12; the test named it on line 2."""
    for rel in RELATIVE_IMPORT.findall(text):
        base = os.path.normpath(os.path.join(os.path.dirname(test), rel))
        for candidate in (f"{base}.ts", f"{base}.tsx", f"{base}/index.ts", f"{base}/index.tsx"):
            found = files.resolve(candidate)
            if found is not None and found.is_file():
                return candidate
    return None


def neighbours(path: str, text: str, read: list[str], found: list[str]):
    """Among the files the run read, those a written module imports (relative or @/ paths). Run b7162acf's review saw
    InventoryPage.tsx and not the InventorySidebar.tsx it renders, whose onSelect allows no way back."""
    base = os.path.dirname(path)
    targets = [os.path.normpath(os.path.join(base, rel)) for rel in RELATIVE_IMPORT.findall(text)]
    targets += [app().under(f"src/{alias}") for alias in ALIAS_IMPORT.findall(text)]
    for target in targets:
        for candidate in (target, f"{target}.ts", f"{target}.tsx", f"{target}/index.ts", f"{target}/index.tsx"):
            if candidate in read and candidate not in found:
                found.append(candidate)


def owed_imports(path: str, imports: str) -> list[str]:
    """The modules a file imports from the directory the profile names (`owed_imports`: the ERP's store), which a read
    of the file then owes. A view hands what it shows to a store (PosTerminal.tsx:128 `unitPrice: v.price` into
    posStore.ts:13); the graph has no edge for it (graph_impact PosTerminal: 5 lines, no store), so experiments 46 and
    47 read the view and never the store the question needed."""
    name = app().options.get("owed_imports")
    if not name:
        return []
    found = re.findall(rf"""from ['"]@/{re.escape(name)}/([\w/-]+)['"]""", imports)
    return [candidate for candidate in (app().under(f"src/{name}/{module}.ts") for module in found)
            if (files.root() / candidate).is_file()]


def rendered_by_a_test(view: str) -> bool:
    """Whether some test under src/ renders the view: it imports the view, or it imports a view that imports
    it (run 5ec09e0e's InventoryPage.test.tsx exercised the sidebar's "Todos los almacenes" button through the page,
    and the gate asked for a sidebar test all the same)."""
    name = view.rsplit("/", 1)[-1].removesuffix(".tsx")
    marker = f"/{app().options.get('views')}/"
    src = app_root() / "src"
    if not src.is_dir():
        return False
    tests, views = [], {}
    for path in src.rglob("*.ts*"):
        rel = app().under(str(path.relative_to(app_root())))
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if layout.is_test(rel):
            tests.append(text)
        elif marker in rel and rel.endswith(".tsx"):
            views[path.name.removesuffix(".tsx")] = text

    def imports(text: str, module: str) -> bool:
        return f"/{module}'" in text or f'/{module}"' in text
    parents = [other for other, text in views.items() if other != name and imports(text, name)]
    return any(imports(test, name) or any(imports(test, parent) for parent in parents) for test in tests)


def verify(component: layout.Component, written: list[str], tracker) -> str | bool:
    """A screen the run wrote (under the directory the profile names as `views`) is seen by a test that renders it
    (testing-library and jsdom are installed, package.json), or the report says it was not. Refused once, like the
    other once-gates."""
    marker = component.options.get("views")
    views = [p for p in sorted(written) if marker and f"/{marker}/" in p and p.endswith(".tsx") and not layout.is_test(p)]
    if views:
        untested = [view for view in views if not rendered_by_a_test(view)]
        tracker.render_tested = not untested
        if untested and not tracker.render_nudged:
            tracker.render_nudged = True
            return (f"render test for {untested[0]} missing: @testing-library/react and jsdom are installed "
                    f"({component.path}/package.json); write_file one under __tests__ that renders it and asserts "
                    "what the user sees (a new test is allowed in every family), then run_vitest with its path")
    return True


def _where(component: layout.Component) -> str:
    """The component's directory as the user would type it."""
    return os.path.join(os.environ.get("AGENT_ROOT") or os.environ.get("ERP_ROOT", ""), component.path)


def missing(component: layout.Component, targets: list[str]) -> str:
    """Why a plan that writes these files cannot be built yet, or "": the project declares its tooling (package.json)
    and has none installed, so tsc, eslint and vitest could only answer "not installed"."""
    if tsc_installed() or not (app_root() / "package.json").is_file():
        return ""
    return (f"{component.path}/ has no node_modules/.bin/tsc and the plan writes {targets[0]}: tsc, eslint and "
            f"vitest cannot judge it. Run npm ci in {_where(component)}, then --resume")


def preflight(component: layout.Component) -> list[str]:
    """What a run would meet only at the gates: said before a token is spent, as a warning."""
    if tsc_installed() or vitest_installed():
        return []
    return [f"{component.path}/node_modules/.bin has no tsc and no vitest: a run that writes under "
            f"{component.path}/ pauses at the gates (npm ci in {_where(component)})"]


def test_map(component: layout.Component, root: Path, shortest) -> str:
    """Where this component's tests live and one to follow, read off the tree."""
    src = root / component.path / "src"
    example = shortest(list(src.rglob("__tests__/*.test.tsx"))) if src.is_dir() else None
    return f"{component.path}/: vitest with @testing-library/react, as {example.relative_to(root)}" if example else ""
