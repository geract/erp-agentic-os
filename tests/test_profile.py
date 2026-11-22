"""The ERP's interface as it stood before the harness learned profiles (2026-11-22): the tools each step offers, the
prompts and the step templates. Moving the ERP's wording into profiles/erp.toml leaves every hash here as it was."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from agentic_os_harness import cli
from agentic_os_harness.engine import planner
from agentic_os_harness.tools import registry


def digest(value) -> str:
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def test_the_erp_is_offered_the_tools_it_was():
    steps = sorted({step for spec in registry.SPECS.values() for step in spec["steps"]})
    offered = {f"{step}|kept={kept}|one={one}|later={later}|bounded={bounded}":
               registry.tools_for_step(step, kept=kept, one_area=one, gates_later=later, bounded=bounded)
               for step in steps for kept in (0, 1) for one in (0, 1) for later in (0, 1) for bounded in (0, 1)}
    assert len(registry.SPECS) == 26 and len(offered) == 160
    assert digest(offered) == "0d7d4bfebcf2"


def test_the_erp_reads_the_prompts_it_did(monkeypatch):
    # seed_prompts loads .env as it is imported; here that would hand the machine's settings to every later test.
    monkeypatch.setattr(cli, "load_env", lambda: None)
    import seed_prompts
    assert len(seed_prompts.PROMPTS) == 21
    assert digest(seed_prompts.PROMPTS) == "d80216a32af5"


def test_the_erp_plans_with_the_steps_it_did():
    assert digest(planner.TEMPLATES) == "bb94b28ce28c"
