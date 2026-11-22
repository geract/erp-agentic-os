import os

import pytest

# The suite describes the ERP's profile and points ERP_ROOT at trees of its own: a caller's profile or root (the harness
# run on itself with profiles/self.toml) must not reach it. Set before any test module imports the harness.
os.environ["AGENT_PROFILE"] = "erp"
os.environ.pop("AGENT_ROOT", None)


def pytest_collection_modifyitems(items):
    # ENV_ONLY is read by the runner at the end of test_core.py only: under pytest a clean checkout failed on it.
    if os.environ.get("CI"):
        for item in items:
            if item.name in getattr(item.module, "ENV_ONLY", ()):
                item.add_marker(pytest.mark.skip(reason="needs the local environment"))
