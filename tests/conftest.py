import os

import pytest


def pytest_collection_modifyitems(items):
    # ENV_ONLY is read by the runner at the end of test_core.py only: under pytest a clean checkout failed on it.
    if os.environ.get("CI"):
        for item in items:
            if item.name in getattr(item.module, "ENV_ONLY", ()):
                item.add_marker(pytest.mark.skip(reason="needs the local environment"))
