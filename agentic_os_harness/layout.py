"""Where the two code bases sit under ERP_ROOT: erp/ holds the Rails API and the React frontend as
sibling git repositories, and every path the model sees is relative to erp/ with that prefix."""
import os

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


def is_test(path: str) -> bool:
    # Minitest under api/test; vitest under src/**/__tests__/ or *.test.ts(x) (frontend/CLAUDE.md).
    return path.startswith(f"{API_DIR}/test/") or "/__tests__/" in path or path.endswith((".test.ts", ".test.tsx"))
