import pytest


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Every test gets its own data dir and a pinned 'today'."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("COPILOT_TODAY", "2026-11-30")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    yield
