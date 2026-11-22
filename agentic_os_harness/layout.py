"""The project the harness works on, read from a profile (profiles/<name>.toml, or the file AGENT_PROFILE names): the
components under the root (the prefix their paths carry, the toolchain adapter that checks each, where its code and
its tests sit) and what names the project in Phoenix, the vector database and var/. Every path the model sees is
relative to the root. The ERP is the profile `erp`: api/ (Rails) and frontend/ (React). Since 2026-11-07 erp/ is one
git repository; before it, api/ and frontend/ were sibling repositories, and both layouts are still served (repos)."""
import fnmatch
import functools
import importlib
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]


@dataclass(eq=False)
class Component:
    name: str
    path: str  # the prefix its files carry under the root; "" when the component is the root itself
    adapter: str  # the module under tools/ that knows its toolchain
    source: tuple  # the directories of its code: graphed, owed when a search lists them, read for their comments
    search: tuple  # what an unscoped search_repo covers
    listed: tuple  # what understand() lists beside the instruction
    suffixes: tuple  # its code files
    tests: tuple  # fnmatch patterns of its test files, from the component's own directory
    options: dict = field(default_factory=dict)  # the table as the profile wrote it: the adapter reads its own keys

    def under(self, inner: str) -> str:
        """A path of the component as the model names it."""
        return f"{self.path}/{inner}" if self.path else inner

    def holds(self, path: str) -> bool:
        return not self.path or path.startswith(self.path + "/")

    def inside(self, path: str) -> str:
        """The path as the component's own tools take it; a path it does not hold comes back as it was."""
        return path[len(self.path) + 1:] if self.path and path.startswith(self.path + "/") else path


@dataclass(eq=False)
class Check:
    """One verification an adapter offers for a component: the tool the model calls and the gate the harness reads.
    The engine asks a check its role, never its name."""
    name: str
    role: str  # test | lint | typecheck | rules
    component: str
    run: object  # (paths) -> ToolResult
    label: str = ""  # what the reports call it: a suite's "rails", a linter's "rubocop"
    unit: str = "finding"  # what one thing it reports is called in a verdict
    suffixes: tuple = ()  # the written files it judges; () judges whatever the component holds
    parse: object = None  # lint: the output's offences as {path: {(rule, message): position}}
    line: object = None  # (result) -> its line in the report, None to leave the first line of the output
    failed: object = None  # test: the regex of the test files a red output names, from the component's directory
    installed: object = None  # () -> bool; None when the toolchain always has it
    measure: object = None  # typecheck of a whole project: () -> every (path, message) the tree carries before the run
    baseline: tuple = ("", "0")  # test: the variable holding the fewest runs a green suite has, and its default
    always: bool = False  # test: owed by any write to the component, not only by one to its code
    says: dict = field(default_factory=dict)  # wording a gate kept from before profiles existed


@dataclass(eq=False)
class Profile:
    name: str
    components: tuple
    tables: dict  # the whole file: [project], [tools.*], [prompt], [plan], [[preflight]]

    @property
    def project(self) -> dict:
        return self.tables.get("project") or {}


def env_file() -> dict[str, str]:
    """The harness's .env. Read apart from os.environ: the profile is chosen before cli.load_env has run in every
    process that imports the tools first (the graph build, the evals)."""
    path = HARNESS / ".env"
    found = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            found[key.strip()] = value.strip()
    return found


def load(path) -> Profile:
    tables = tomllib.loads(Path(path).read_text())
    components = []
    for raw in tables.get("component") or []:
        prefix = raw.get("path", raw["name"]).strip("/")
        source = tuple(raw.get("source") or ())
        components.append(Component(raw["name"], "" if prefix == "." else prefix, raw.get("adapter", "command"), source,
                                    tuple(raw.get("search") or source), tuple(raw.get("listed") or source),
                                    tuple(raw.get("suffixes") or ()), tuple(raw.get("tests") or ()), raw))
    if not components:
        raise ValueError(f"{path} names no [[component]]: a profile has at least one")
    # A component at the root holds every path: asked last, the ones with a prefix answer for their own first.
    components.sort(key=lambda c: not c.path)
    return Profile((tables.get("project") or {}).get("name") or Path(path).stem, tuple(components), tables)


@functools.cache
def profile() -> Profile:
    named = os.environ.get("AGENT_PROFILE") or env_file().get("AGENT_PROFILE") or "erp"
    return load(named if named.endswith(".toml") else HARNESS / "profiles" / f"{named}.toml")


def raw_root() -> str:
    """The directory the components sit under, as it was set. ERP_ROOT is the name it had while the ERP was the only
    project; AGENT_ROOT wins when both are set."""
    return os.environ.get("AGENT_ROOT") or os.environ["ERP_ROOT"]


def root() -> Path:
    return Path(raw_root()).resolve()


def use_root(path: str):
    """Point this process at another tree (the evals' worktree). Both names are set: either may be the one in use."""
    os.environ["AGENT_ROOT"] = os.environ["ERP_ROOT"] = str(path)


def state() -> Path:
    """Where the project's graph, episodes and approvals are kept: one directory per profile, so two never share a graph."""
    return HARNESS / (profile().project.get("state") or f"var/{profile().name}")


def components() -> tuple:
    return profile().components


def component(name: str) -> Component:
    return next(c for c in components() if c.name == name)


def component_of(path: str) -> Component | None:
    return next((c for c in components() if c.holds(path)), None)


def served(adapter_name: str) -> Component:
    """The component an adapter's tools work on. One per adapter: its tools carry no component in their names."""
    found = next((c for c in components() if c.adapter == adapter_name), None)
    if found is None:
        raise LookupError(f"profile {profile().name} has no component with adapter {adapter_name!r}")
    return found


def adapter(of: Component):
    return importlib.import_module(f"agentic_os_harness.tools.{of.adapter}")


@functools.cache
def _checks() -> tuple:
    return tuple(check for c in components() for check in adapter(c).checks(c))


def checks(component_name: str = "", role: str = "") -> list:
    return [c for c in _checks() if (not component_name or c.component == component_name) and (not role or c.role == role)]


def check(name: str) -> Check | None:
    return next((c for c in _checks() if c.name == name), None)


def suite(label: str = "") -> Check | None:
    """The test check a summary's `suite` names; without one, the first: summaries recorded before they said."""
    suites = checks(role="test")
    return next((c for c in suites if c.label == label), None) if label else next(iter(suites), None)


def is_test(path: str) -> bool:
    found = component_of(path)
    return found is not None and any(fnmatch.fnmatchcase(found.inside(path), pattern) for pattern in found.tests)


def suffixes() -> tuple:
    """Every code suffix of the project, in the components' order."""
    return tuple(dict.fromkeys(s for c in components() for s in c.suffixes))


def suffix_pattern() -> str:
    """The suffixes as a regex alternation without the dot: rb|ts|tsx."""
    return "|".join(re.escape(s.lstrip(".")) for s in suffixes())


def path_pattern() -> str:
    """A repository path as the model writes it: its component's prefix and what follows. With a component at the root
    no prefix marks a path, so one is a word with a directory in it: a file at the top of such a project is not seen."""
    if all(c.path for c in components()):
        return f"(?:{'|'.join(re.escape(c.path) for c in components())})/[\\w./-]+"
    return r"(?:[\w.-]+/)+[\w.-]+"


def listed(names, last: str = "and") -> str:
    """a, b and c."""
    names = list(names)
    return (", ".join(names[:-1]) + f" {last} " if names[:-1] else "") + names[-1] if names else "the repository"


def dirs(kind: str) -> tuple:
    """The directories of one kind (source, search, listed) of every component, as the model names them."""
    return tuple(c.under(d) for c in components() for d in getattr(c, kind))


def owed(path: str) -> bool:
    """Code a listing owes a read or a dismissal: under a source directory, not a test, not what the profile skips
    (the ERP's locale files)."""
    return any(path.startswith(d + "/") for d in dirs("source")) and not is_test(path) and not skipped(path)


def skipped(path: str) -> bool:
    return any(skip in path for skip in profile().project.get("skip") or ())


def hook(path: str, name: str):
    """What the toolchain of the component holding the path knows by that name (does it parse, what does it import),
    or None: no component holds it, or its adapter has nothing to say."""
    found = component_of(path)
    return getattr(adapter(found), name, None) if found else None


def repos(root: Path) -> list[tuple[str, Path]]:
    """The git repositories under root, by the prefix their files carry: ("", root) when the root itself is one,
    else each component that is a repository of its own, with its prefix."""
    if (root / ".git").exists():
        return [("", root)]
    return [(c.path, root / c.path) for c in components() if c.path and (root / c.path / ".git").exists()]


# The ERP's two prefixes by name, for the callers that still ask which of the two a path is in.
API_DIR = os.environ.get("API_DIR", "api")
FRONTEND_DIR = os.environ.get("FRONTEND_DIR", "frontend")


def in_api(path: str) -> bool:
    return path.startswith(f"{API_DIR}/")


def in_frontend(path: str) -> bool:
    return path.startswith(f"{FRONTEND_DIR}/")


def api_relative(path: str) -> str:
    return path[len(API_DIR) + 1:] if in_api(path) else path


def frontend_relative(path: str) -> str:
    return path[len(FRONTEND_DIR) + 1:] if in_frontend(path) else path
