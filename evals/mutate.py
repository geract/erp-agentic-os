import shutil
import subprocess
import tomllib
from pathlib import Path

from agentic_os_harness import layout

TASKS = Path(__file__).resolve().parent / "tasks"


def load(name: str) -> dict:
    return tomllib.loads((TASKS / f"{name}.toml").read_text())


def repos(root: str) -> list[tuple[str, Path]]:
    """erp/ itself, or api/ and frontend/ as siblings; paths are named from erp/ with the repository's prefix."""
    return layout.repos(Path(root))


def status(root: str) -> list[str]:
    # No `check`: a failed git returned "" and inject() read that as a clean tree, then mutated
    # a working copy holding uncommitted work.
    lines = []
    for prefix, repo in repos(root):
        out = subprocess.run(["git", "-C", str(repo), "status", "--short"], capture_output=True, text=True, check=True).stdout
        # The erp API ignores /coverage/ but still tracks 33 files there, and every `rails test` rewrites them: what the
        # profile lists as noise is never a change.
        noise = tuple((layout.profile().tables.get("evals") or {}).get("noise") or ())
        lines += [f"{line[:3]}{prefix}/{line[3:]}" if prefix else line
                  for line in out.splitlines() if not (noise and line[3:].startswith(noise))]
    return lines


def inject(task: dict, root: str):
    if status(root):
        raise RuntimeError(f"working tree not clean: {status(root)}")
    mutation = task.get("mutation")
    if not mutation:
        return
    target = Path(root) / mutation["file"]
    text = target.read_text()
    if text.count(mutation["old"]) != 1:
        raise RuntimeError(f"{mutation['file']}: old must match exactly once")
    target.write_text(text.replace(mutation["old"], mutation["new"], 1))


def restore(root: str):
    for _, repo in repos(root):
        subprocess.run(["git", "-C", str(repo), "checkout", "--", "."], check=True)
    # Untracked files are the agent's leftovers (a stub model broke 24 tests once); named, not `clean -fd`.
    for line in status(root):
        if line.startswith("??"):
            # git names a directory with nothing tracked in it as one line (`?? api/test/evals_accept/`): unlink raised
            # on the hidden tests' directory and three rows of experiment 31 ended as crashes.
            target = Path(root) / line[3:]
            shutil.rmtree(target) if target.is_dir() else target.unlink()
