"""Where the two code bases sit under ERP_ROOT: erp/ holds the Rails API and the React frontend, and every
path the model sees is relative to erp/ with that prefix. Since 2026-11-07 erp/ is one git repository; before
it, api/ and frontend/ were sibling repositories, and both layouts are still served (repos)."""
import os
from pathlib import Path

API_DIR = os.environ.get("API_DIR", "api")
FRONTEND_DIR = os.environ.get("FRONTEND_DIR", "frontend")


def repos(root: Path) -> list[tuple[str, Path]]:
    """The git repositories under root, by the prefix their files carry: ("", root) when erp/ itself is one,
    else api/ and frontend/ as siblings, each with its prefix."""
    if (root / ".git").exists():
        return [("", root)]
    return [(prefix, root / prefix) for prefix in (API_DIR, FRONTEND_DIR) if (root / prefix / ".git").exists()]


def in_api(path: str) -> bool:
    return path.startswith(f"{API_DIR}/")


def in_frontend(path: str) -> bool:
    return path.startswith(f"{FRONTEND_DIR}/")


def api_relative(path: str) -> str:
    return path[len(API_DIR) + 1:] if in_api(path) else path


def frontend_relative(path: str) -> str:
    return path[len(FRONTEND_DIR) + 1:] if in_frontend(path) else path


def is_test(path: str) -> bool:
    # Minitest under api/test; vitest under src/**/__tests__/ or *.test.ts(x) (frontend/CLAUDE.md).
    return path.startswith(f"{API_DIR}/test/") or "/__tests__/" in path or path.endswith((".test.ts", ".test.tsx"))
