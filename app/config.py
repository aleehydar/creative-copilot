"""Central configuration. Everything comes from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    gemini_api_key: str | None
    gemini_model: str
    openai_api_key: str | None
    openai_base_url: str | None
    openai_model: str
    data_dir: Path

    @property
    def app_db_path(self) -> str:
        return str(self.data_dir / "copilot.db")

    @property
    def checkpoint_db_path(self) -> str:
        # Separate file from the app DB so checkpoint writes never contend with app writes.
        return str(self.data_dir / "checkpoints.db")


def get_settings() -> Settings:
    """Read env on every call (cheap) so tests can change it freely."""
    data_dir = Path(os.getenv("DATA_DIR", "./data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        data_dir=data_dir,
    )


def today() -> date:
    """'Today' in the business timezone. COPILOT_TODAY=YYYY-MM-DD pins it (tests, demos)."""
    override = os.getenv("COPILOT_TODAY")
    if override:
        return date.fromisoformat(override)
    return datetime.now(ZoneInfo(os.getenv("APP_TIMEZONE", "Asia/Karachi"))).date()


def month_bounds(d: date) -> tuple[date, date]:
    """First and last day of the calendar month containing d."""
    start = d.replace(day=1)
    next_start = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    return start, next_start - timedelta(days=1)


def last_month_bounds(d: date) -> tuple[date, date]:
    return month_bounds(d.replace(day=1) - timedelta(days=1))
