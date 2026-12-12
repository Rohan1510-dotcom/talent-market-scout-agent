import pytest

from talent_scout import tools


@pytest.fixture(autouse=True)
def no_cache_no_budget(monkeypatch):
    """Tests use stubbed API responses: disable the disk cache and the per-run call budget."""
    monkeypatch.setattr(tools, "CACHE_HOURS", 0)
    monkeypatch.setattr(tools, "API_BUDGET", 1000)
