import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "agentic_os_harness"
# What prints and launches a run sits above the engine; everything else is below it and is what the engine calls.
ABOVE = ("cli.py", "render.py")
# The one module under engine/ the helpers may import: the model backends are a leaf (they import telemetry and the
# compactor), and the reviewer, the researcher and the postmortem each make their own calls through them.
LEAF = "backends"


def imported(source: str) -> set[str]:
    """The harness modules a file imports, dotted from the package: `engine.loop`, `tools.files`. An import under
    `if __name__ == "__main__":` is the script's, not the module's."""
    tree = ast.parse(source)
    script = {id(node) for block in tree.body if isinstance(block, ast.If) and "__main__" in ast.unparse(block.test)
              for node in ast.walk(block)}
    found = set()
    for node in ast.walk(tree):
        if id(node) in script:
            continue
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            # `from agentic_os_harness.engine import loop` names engine.loop, and so does `from …engine.loop import Engine`.
            names = [node.module or ""] + [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        found.update(name.removeprefix("agentic_os_harness.") for name in names if name.startswith("agentic_os_harness."))
    return found


def violations(files: dict[str, str]) -> list[str]:
    """files: source by path from the package. The imports that point the wrong way."""
    found = set()
    for path, source in files.items():
        # The module, not the name taken from it: `from …engine.loop import Engine` is one import of engine.loop.
        for name in {".".join(name.split(".")[:2]) for name in imported(source)}:
            if path == "cli.py":
                continue
            if name == "cli":
                found.add(f"{path} imports cli: the entry point is imported by nothing")
            elif name == "engine.loop":
                found.add(f"{path} imports engine.loop: only cli.py starts the engine")
            elif name.startswith("engine.") and not path.startswith("engine/") and path not in ABOVE \
                    and name != f"engine.{LEAF}":
                found.add(f"{path} imports {name}: below the engine only engine.{LEAF} is imported")
    return sorted(found)


def test_the_packages_below_the_engine_do_not_import_it():
    files = {str(path.relative_to(PACKAGE)): path.read_text() for path in PACKAGE.rglob("*.py")}
    assert violations(files) == []


def test_an_import_that_points_up_is_reported():
    wrong = {"tools/files.py": "from agentic_os_harness.engine.loop import Engine\n",
             "graph/local.py": "def f():\n    from agentic_os_harness.engine import planner\n",
             "memory/working.py": "from agentic_os_harness import cli\n",
             "engine/gates.py": "from agentic_os_harness.engine import loop\n",
             "reflect/review.py": "from agentic_os_harness.engine.backends import LLMError\n",
             "graph/build.py": "if __name__ == '__main__':\n    from agentic_os_harness import cli\n"}
    assert violations(wrong) == [
        "engine/gates.py imports engine.loop: only cli.py starts the engine",
        "graph/local.py imports engine.planner: below the engine only engine.backends is imported",
        "memory/working.py imports cli: the entry point is imported by nothing",
        "tools/files.py imports engine.loop: only cli.py starts the engine",
    ]
