"""query_ads: the agent's only way to read ad performance.

Why a structured tool instead of free-form text-to-SQL:
  * numbers always come from SQL arithmetic, never from the model (requirement 3)
  * no injection / destructive-query surface: every column and sort key is whitelisted,
    every value is a bound parameter, and the connection is read-only
  * the model can't get metric definitions wrong: ROAS, CTR and cost-per-purchase are defined once, here
Trade-off: less flexible than raw SQL. The `group_by` and filter options cover the questions the
brief lists; adding a filter is a 3-line change.
"""
from __future__ import annotations

import json
from datetime import date
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..db import connect

# Per-row metrics (rows mode)
ROW_METRICS = {
    "roas": "1.0 * revenue / NULLIF(spend, 0)",
    "ctr": "1.0 * clicks / NULLIF(impressions, 0)",
    "cpa": "1.0 * spend / NULLIF(purchases, 0)",      # cost per purchase
    "cvr": "1.0 * purchases / NULLIF(clicks, 0)",     # click -> purchase rate
    "cpc": "1.0 * spend / NULLIF(clicks, 0)",
}
# The same metrics over a set of ads: ratio of sums, NOT average of ratios (that would be wrong).
AGG_METRICS = {
    "roas": "1.0 * SUM(revenue) / NULLIF(SUM(spend), 0)",
    "ctr": "1.0 * SUM(clicks) / NULLIF(SUM(impressions), 0)",
    "cpa": "1.0 * SUM(spend) / NULLIF(SUM(purchases), 0)",
    "cvr": "1.0 * SUM(purchases) / NULLIF(SUM(clicks), 0)",
    "cpc": "1.0 * SUM(spend) / NULLIF(SUM(clicks), 0)",
}
RAW_SORTS = {"spend", "impressions", "clicks", "purchases", "revenue"}
GROUP_KEYS = {
    "campaign": "campaign",
    "format": "format",
    "cta": "cta",
    "launch_month": "strftime('%Y-%m', launched_on)",
}
ROW_COLS = ("ad_id, ad_name, campaign, format, duration_s, hook, cta, launched_on, "
            "spend, impressions, clicks, purchases, revenue")

SortKey = Literal["roas", "ctr", "cpa", "cvr", "cpc", "spend", "impressions", "clicks",
                  "purchases", "revenue", "launched_on", "n_ads"]


class QueryAdsInput(BaseModel):
    launched_from: str | None = Field(None, description="Only ads launched on/after this date, YYYY-MM-DD (inclusive).")
    launched_to: str | None = Field(None, description="Only ads launched on/before this date, YYYY-MM-DD (inclusive).")
    campaign: str | None = Field(None, description="Case-insensitive substring of the campaign name.")
    format: Literal["video", "image"] | None = Field(None, description="Restrict to video or image ads.")
    cta: str | None = Field(None, description="Exact call-to-action text (case-insensitive).")
    ad_ids: list[str] | None = Field(None, description="Restrict to these ad IDs, e.g. ['AD-0012']. "
                                     "Use this for follow-ups about ads from an earlier answer.")
    group_by: Literal["campaign", "format", "cta", "launch_month"] | None = Field(
        None, description="If set, return one aggregated row per group instead of one row per ad.")
    sort_by: SortKey = Field("roas", description="Metric to sort by. 'cpa' = cost per purchase "
                             "(ads with 0 purchases always sort last). 'n_ads' only with group_by; "
                             "'launched_on' only without group_by.")
    order: Literal["desc", "asc"] = Field("desc", description="desc = highest first, asc = lowest first.")
    limit: int = Field(10, ge=1, le=50, description="Max rows to return.")


def _iso(value: str, field: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ValueError(f"{field} must be YYYY-MM-DD, got {value!r}") from None


def _round(v, nd):
    return None if v is None else round(v, nd)


def _present(r: dict) -> dict:
    """Round for display. Values stay SQL-derived; only precision changes."""
    out = dict(r)
    for k, nd in (("roas", 2), ("cpa", 2), ("cpc", 2)):
        if k in out:
            out[k] = _round(out[k], nd)
    if "ctr" in out:
        out["ctr_pct"] = _round(None if out["ctr"] is None else out["ctr"] * 100, 2)
        del out["ctr"]
    if "cvr" in out:
        out["cvr_pct"] = _round(None if out["cvr"] is None else out["cvr"] * 100, 2)
        del out["cvr"]
    if "cpa" in out:
        out["cost_per_purchase_pkr"] = out.pop("cpa")
    if "cpc" in out:
        out["cost_per_click_pkr"] = out.pop("cpc")
    return out


def run_query_ads(params: QueryAdsInput, db_path: str | None = None) -> dict:
    """Pure function (dict in, dict out) so it is unit-testable without the agent."""
    where: list[str] = []
    args: list = []
    try:
        if params.launched_from:
            where.append("launched_on >= ?"); args.append(_iso(params.launched_from, "launched_from"))
        if params.launched_to:
            where.append("launched_on <= ?"); args.append(_iso(params.launched_to, "launched_to"))
    except ValueError as e:
        return {"error": str(e)}
    if params.launched_from and params.launched_to and params.launched_from > params.launched_to:
        return {"error": "launched_from is after launched_to"}
    if params.campaign:
        where.append("instr(lower(campaign), ?) > 0"); args.append(params.campaign.lower())
    if params.format:
        where.append("format = ?"); args.append(params.format)
    if params.cta:
        where.append("lower(cta) = ?"); args.append(params.cta.lower())
    if params.ad_ids:
        where.append(f"ad_id IN ({', '.join('?' * len(params.ad_ids))})")
        args += [a.strip().upper() for a in params.ad_ids]
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    direction = "DESC" if params.order == "desc" else "ASC"
    grouped = params.group_by is not None

    # Validate sort key against the mode (whitelists => no SQL built from model text).
    if grouped:
        allowed = set(AGG_METRICS) | RAW_SORTS | {"n_ads"}
        sort_expr = AGG_METRICS.get(params.sort_by, params.sort_by)
    else:
        allowed = set(ROW_METRICS) | RAW_SORTS | {"launched_on"}
        sort_expr = ROW_METRICS.get(params.sort_by, params.sort_by)
    if params.sort_by not in allowed:
        return {"error": f"sort_by={params.sort_by!r} is not valid {'with' if grouped else 'without'} "
                         f"group_by. Valid: {sorted(allowed)}"}

    conn = connect(db_path, readonly=True)
    try:
        totals = conn.execute(
            "SELECT COUNT(*) AS n_ads, COALESCE(SUM(spend),0) AS spend, COALESCE(SUM(impressions),0) AS impressions, "
            "COALESCE(SUM(clicks),0) AS clicks, COALESCE(SUM(purchases),0) AS purchases, "
            "COALESCE(SUM(revenue),0) AS revenue, "
            + ", ".join(f"{expr} AS {name}" for name, expr in AGG_METRICS.items())
            + f" FROM ads {where_sql}", args).fetchone()
        totals = _present(dict(totals))

        if grouped:
            key = GROUP_KEYS[params.group_by]
            sql = (f"SELECT {key} AS group_key, COUNT(*) AS n_ads, SUM(spend) AS spend, "
                   f"SUM(impressions) AS impressions, SUM(clicks) AS clicks, SUM(purchases) AS purchases, "
                   f"SUM(revenue) AS revenue, "
                   + ", ".join(f"{expr} AS {name}" for name, expr in AGG_METRICS.items())
                   + f" FROM ads {where_sql} GROUP BY group_key "
                   f"ORDER BY ({sort_expr}) IS NULL, ({sort_expr}) {direction}, group_key ASC LIMIT ?")
        else:
            sql = (f"SELECT {ROW_COLS}, "
                   + ", ".join(f"{expr} AS {name}" for name, expr in ROW_METRICS.items())
                   + f" FROM ads {where_sql} "
                   f"ORDER BY ({sort_expr}) IS NULL, ({sort_expr}) {direction}, ad_id ASC LIMIT ?")
        rows = [_present(dict(r)) for r in conn.execute(sql, [*args, params.limit]).fetchall()]
    finally:
        conn.close()

    return {
        "mode": "grouped" if grouped else "per_ad",
        "filters_applied": {k: v for k, v in params.model_dump().items()
                            if v is not None and k not in ("sort_by", "order", "limit", "group_by")},
        "sorted_by": f"{params.sort_by} {params.order}",
        "ads_matching_filters": totals["n_ads"],
        "rows_returned": len(rows),
        "rows": rows,
        "totals_for_matching_ads": totals,
        "notes": "Metrics are lifetime totals per ad. cost_per_purchase_pkr is null when purchases = 0.",
    }


DESCRIPTION = """Query the stored ad-performance table (the ONLY source for numbers about our ads).
Returns per-ad rows (or per-group rows with group_by) with metrics computed in SQL:
  ROAS = revenue / spend; CTR = clicks / impressions (as ctr_pct); cost per purchase = spend / purchases;
  plus cost per click and click-to-purchase rate. Money is in PKR.
Columns per ad: ad_id, ad_name, campaign, format (video|image), duration_s, hook (first line spoken
or shown), cta, launched_on, spend, impressions, clicks, purchases, revenue.
Filter by launch date range, campaign, format, cta or ad_ids; sort by any metric. Metrics are lifetime
totals per ad, so a date filter selects ads by LAUNCH date. Never do arithmetic yourself: call this again."""


def _tool_fn(**kwargs) -> str:
    return json.dumps(run_query_ads(QueryAdsInput(**kwargs)), ensure_ascii=False)


query_ads = StructuredTool.from_function(
    func=_tool_fn, name="query_ads", description=DESCRIPTION, args_schema=QueryAdsInput,
)
