import json
from datetime import date

import pytest
from pydantic import ValidationError

from app.seed import generate_ads, seed_database
from app.tools.ads import QueryAdsInput, query_ads, run_query_ads

ANCHOR = date(2026, 11, 30)


@pytest.fixture()
def rows():
    seed_database(ANCHOR)
    return generate_ads(ANCHOR)


def q(**kw):
    return run_query_ads(QueryAdsInput(**kw))


def test_top5_roas_last_month_matches_python_reference(rows):
    lm = [r for r in rows if r["launched_on"].startswith("2026-10") and r["spend"] > 0]
    expected = sorted(lm, key=lambda r: (-r["revenue"] / r["spend"], r["ad_id"]))[:5]
    out = q(launched_from="2026-10-01", launched_to="2026-10-31", sort_by="roas", limit=5)
    assert [r["ad_id"] for r in out["rows"]] == [r["ad_id"] for r in expected]
    assert out["rows"][0]["roas"] == round(expected[0]["revenue"] / expected[0]["spend"], 2)


def test_ctr_is_clicks_over_impressions(rows):
    out = q(sort_by="ctr", limit=1)
    best = max(rows, key=lambda r: r["clicks"] / r["impressions"])
    assert out["rows"][0]["ad_id"] == best["ad_id"]
    assert out["rows"][0]["ctr_pct"] == round(100 * best["clicks"] / best["impressions"], 2)


def test_zero_purchase_ads_have_null_cpa_and_sort_last(rows):
    out = q(sort_by="cpa", order="asc", limit=50)
    cpas = [r["cost_per_purchase_pkr"] for r in out["rows"]]
    first_null = cpas.index(None)
    assert all(c is None for c in cpas[first_null:]) and all(c is not None for c in cpas[:first_null])
    out_desc = q(sort_by="cpa", order="desc", limit=50)
    assert out_desc["rows"][-1]["cost_per_purchase_pkr"] is None  # NULLs last in both directions


def test_followup_by_ad_ids(rows):
    top = q(sort_by="ctr", limit=5)
    ids = [r["ad_id"] for r in top["rows"]]
    out = q(ad_ids=ids, sort_by="cpa", order="asc", limit=1)
    ref = [r for r in rows if r["ad_id"] in ids and r["purchases"] > 0]
    best = min(ref, key=lambda r: r["spend"] / r["purchases"])
    assert out["rows"][0]["ad_id"] == best["ad_id"]
    assert out["ads_matching_filters"] == 5


def test_group_by_uses_ratio_of_sums_not_average_of_ratios(rows):
    out = q(group_by="campaign", sort_by="roas")
    g = out["rows"][0]
    members = [r for r in rows if r["campaign"] == g["group_key"]]
    assert g["roas"] == round(sum(r["revenue"] for r in members) / sum(r["spend"] for r in members), 2)
    assert g["n_ads"] == len(members)


def test_filters_combine(rows):
    out = q(format="video", campaign="story", launched_from="2026-09-01")
    ref = [r for r in rows if r["format"] == "video" and "story" in r["campaign"].lower()
           and r["launched_on"] >= "2026-09-01"]
    assert out["ads_matching_filters"] == len(ref)


def test_bad_inputs_return_errors_not_exceptions(rows):
    assert "error" in q(launched_from="last month")
    assert "error" in q(launched_from="2026-11-01", launched_to="2026-10-01")
    assert "error" in q(sort_by="n_ads")                    # only valid with group_by
    assert "error" in q(group_by="format", sort_by="launched_on")
    with pytest.raises(ValidationError):
        QueryAdsInput(sort_by="1; DROP TABLE ads")           # whitelist enforced at the schema


def test_sql_injection_attempts_are_inert(rows):
    out = q(campaign="'; DROP TABLE ads; --", ad_ids=["x' OR '1'='1"])
    assert out["ads_matching_filters"] == 0
    assert q()["ads_matching_filters"] == 40


def test_tool_returns_json_string(rows):
    s = query_ads.invoke({"limit": 2})
    assert len(json.loads(s)["rows"]) == 2
