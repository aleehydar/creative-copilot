from datetime import date

from app.seed import HOOKS, generate_ads, seed_database
from app.db import connect

ANCHOR = date(2026, 11, 30)


def test_at_least_30_unique_ads_with_valid_shape():
    rows = generate_ads(ANCHOR)
    assert len(rows) >= 30
    assert len({r["ad_id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["clicks"] <= r["impressions"] and r["purchases"] <= r["clicks"]
        assert (r["format"] == "video") == (r["duration_s"] is not None)
        if r["format"] == "video":
            assert 10 <= r["duration_s"] <= 60


def test_deterministic():
    assert generate_ads(ANCHOR) == generate_ads(ANCHOR)


def test_last_month_has_enough_ads_and_a_zero_purchase_case():
    rows = generate_ads(ANCHOR)
    last_month = [r for r in rows if r["launched_on"].startswith("2026-10")]
    assert len(last_month) >= 10
    assert any(r["purchases"] == 0 for r in last_month)


def test_works_when_run_on_the_first_of_a_month():
    rows = generate_ads(date(2026, 12, 1))
    assert len([r for r in rows if r["launched_on"].startswith("2026-11")]) >= 10


def test_rule_breaking_hooks_present():
    assert sum(1 for _, _, b in HOOKS if b) >= 10 and sum(1 for _, _, b in HOOKS if not b) >= 10


def test_seed_is_idempotent():
    assert seed_database(ANCHOR) == 40
    assert seed_database(ANCHOR) == 0
    assert seed_database(ANCHOR, reset=True) == 40
    conn = connect()
    assert conn.execute("SELECT COUNT(*) FROM ads").fetchone()[0] == 40
