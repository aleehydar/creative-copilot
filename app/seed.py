"""Synthetic ad-performance data.

Run:  python -m app.seed --reset
Rows are generated, not hand-typed, so the data is reproducible (fixed RNG seed) and dated
relative to the run date. That matters: reviewers will ask about "last month", and a hard-coded
date range would leave that month empty a few weeks from now.

Design notes
- ~40% of hooks deliberately break the sample brand guide (sample_docs/brand_guide.pdf):
  superlatives, ALL CAPS, shaming openers, competitor digs, fake scarcity, over-long hooks.
- Rule-breaking hooks get a CTR boost and a conversion penalty (clickbait gets clicks, not
  customers). That makes "do our top-CTR hooks follow the guide?" a genuinely interesting question.
- A few ads have 0 purchases so cost-per-purchase is undefined for them (division-by-zero path).
"""
from __future__ import annotations

import argparse
import random
from datetime import date, timedelta

from .config import month_bounds, today
from .db import connect, init_db

# (hook, angle, rule codes it breaks in the brand guide; empty tuple = compliant)
# R2 superlatives/guarantees, R3 caps/exclamations, R4 fear/shame opener, R5 too long,
# R6 competitor dig, R9 fake scarcity/urgency.
HOOKS: list[tuple[str, str, tuple[str, ...]]] = [
    # --- compliant ---
    ("I almost returned it, then…", "customer testimonial", ()),
    ("Three minutes. That's my whole morning routine now.", "routine demo", ()),
    ("Here's what's inside this month's box.", "unboxing", ()),
    ("We asked our customers what to fix. This is what we built.", "product story", ()),
    ("Meet Ayesha, who tried it for thirty days.", "customer testimonial", ()),
    ("Why we changed the lid, in twenty seconds.", "behind the scenes", ()),
    ("A quiet little upgrade for your evenings.", "lifestyle", ()),
    ("Let me show you how I pack it for the weekend.", "how-to", ()),
    ("Small batch, made in Lahore, shipped this week.", "brand story", ()),
    ("This is what a slow Sunday looks like at our place.", "lifestyle", ()),
    ("Our founder explains why this took two years.", "founder story", ()),
    ("Honest question: would you use this every day?", "question", ()),
    ("Before you scroll on, here's one thing we got right.", "product demo", ()),
    ("How to wear it three ways.", "how-to", ()),
    ("From our kitchen to yours, a new recipe card.", "recipe", ()),
    ("What our packaging team does on a Friday.", "behind the scenes", ()),
    ("Hamza showed us how he uses it at the office.", "customer testimonial", ()),
    ("Day one versus day thirty, in his own words.", "customer testimonial", ()),
    ("The new colours are here, and they're soft.", "new arrivals", ()),
    ("Here's how we pick the fabric, step by step.", "process", ()),
    ("Tried it for a week. Here's what I noticed.", "review", ()),
    ("If your mornings feel rushed, this might help.", "lifestyle", ()),
    ("Meet the team behind your parcel.", "brand story", ()),
    ("A gentle reminder to look after yourself today.", "brand mood", ()),
    # --- rule-breaking ---
    ("The BEST moisturiser you'll EVER try!!!", "hype", ("R2", "R3")),
    ("Guaranteed glowing skin in just seven days", "claim", ("R2",)),
    ("Stop wasting money on cheap serums", "shame", ("R4",)),
    ("Still washing your face the wrong way?", "shame", ("R4",)),
    ("Why settle for those big-name brands when ours is better?", "comparison", ("R2", "R6")),
    ("Only three left, grab yours NOW", "scarcity", ("R3", "R9")),
    ("This one trick dermatologists hate", "clickbait", ("R2",)),
    ("The #1 rated cleanser in all of Pakistan", "superlative", ("R2",)),
    ("You won't believe this before-and-after", "clickbait", ("R2",)),
    ("After years of trying every product on the market, I finally found one that actually "
     "works for my sensitive skin", "customer testimonial", ("R5",)),
    ("WARNING: your current routine is damaging your skin", "fear", ("R3", "R4")),
    ("Last chance! Prices go back up at midnight", "scarcity", ("R9",)),
    ("Perfect results every single time, no exceptions", "claim", ("R2",)),
    ("Everyone is switching, don't be the last one", "pressure", ("R4",)),
    ("Our rivals can't compete with this quality", "comparison", ("R2", "R6")),
    ("Say goodbye to dull skin FOREVER!", "hype", ("R2", "R3")),
]

APPROVED_CTAS = ["Shop now", "Learn more", "Order today", "See how it works"]
OTHER_CTAS = ["Buy now before it's gone", "Grab yours NOW", "Don't miss out", "Get 50% off today"]

CAMPAIGN_BY_ANGLE = {
    "customer testimonial": "Customer Stories",
    "review": "Customer Stories",
    "behind the scenes": "Brand Story",
    "brand story": "Brand Story",
    "founder story": "Brand Story",
    "process": "Brand Story",
    "new arrivals": "New Arrivals",
    "unboxing": "New Arrivals",
    "scarcity": "Seasonal Promo",
    "hype": "Seasonal Promo",
    "pressure": "Seasonal Promo",
}


def _month_windows(anchor: date) -> list[tuple[date, date, int]]:
    """(start, end, n_ads) for the three previous calendar months + the current one so far."""
    first_this = anchor.replace(day=1)
    m1 = month_bounds(first_this - timedelta(days=1))
    m2 = month_bounds(m1[0] - timedelta(days=1))
    m3 = month_bounds(m2[0] - timedelta(days=1))
    windows = [(m3[0], m3[1], 8), (m2[0], m2[1], 10), (m1[0], m1[1], 14)]
    cur_end = anchor - timedelta(days=1)
    if cur_end >= first_this:
        windows.append((first_this, cur_end, 8))
    else:  # run on the 1st: nothing launched yet this month, fold those ads into last month
        windows[-1] = (m1[0], m1[1], 22)
    return windows


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def generate_ads(anchor: date, seed: int = 7) -> list[dict]:
    """Deterministic for a given (anchor, seed)."""
    rng = random.Random(seed)
    hooks = HOOKS[:]
    rng.shuffle(hooks)

    # Assign launch dates across the month windows.
    launch_dates: list[date] = []
    for start, end, n in _month_windows(anchor):
        span = (end - start).days
        launch_dates += [start + timedelta(days=rng.randint(0, span)) for _ in range(n)]
    launch_dates = sorted(launch_dates)[: len(hooks)]

    rows: list[dict] = []
    for launched, (hook, angle, breaks) in zip(launch_dates, hooks):
        campaign = CAMPAIGN_BY_ANGLE.get(angle) or rng.choice(["New Arrivals", "Retargeting"])
        if campaign == "Seasonal Promo":
            campaign = f"Seasonal Promo {anchor.year}"
        is_video = rng.random() < 0.6
        quality = rng.uniform(0.7, 1.35)
        broke = bool(breaks)

        ctr = _clip(0.011 * quality * (1.30 if broke else 1.0) * rng.uniform(0.85, 1.15), 0.004, 0.045)
        cvr = _clip(0.017 * quality * (0.75 if broke else 1.0) * rng.uniform(0.7, 1.3), 0.004, 0.09)

        days_live = max((anchor - launched).days, 1)
        daily_spend = rng.choice([2000, 3000, 4500, 6000, 8000])
        spend = int(round(_clip(daily_spend * days_live * rng.uniform(0.8, 1.15), 15_000, 380_000) / 500)) * 500
        cpm = rng.uniform(180, 420)  # PKR per 1,000 impressions
        impressions = int(spend / cpm * 1000)
        clicks = int(impressions * ctr)
        purchases = int(clicks * cvr)
        aov = rng.randrange(2400, 6800, 10)  # average order value, PKR

        cta_pool = OTHER_CTAS if rng.random() < (0.6 if broke else 0.1) else APPROVED_CTAS
        rows.append({
            "ad_name": f"{campaign.rsplit(' ', 1)[0] if campaign.startswith('Seasonal') else campaign}, {angle}",
            "campaign": campaign,
            "format": "video" if is_video else "image",
            "duration_s": rng.randint(12, 58) if is_video else None,
            "hook": hook,
            "cta": rng.choice(cta_pool),
            "launched_on": launched.isoformat(),
            "spend": spend,
            "impressions": impressions,
            "clicks": clicks,
            "purchases": purchases,
            "revenue": purchases * aov,
        })

    # Brand-new ads haven't converted yet: the two most recent get zero purchases.
    for r in sorted(rows, key=lambda r: r["launched_on"], reverse=True)[:2]:
        r["purchases"], r["revenue"] = 0, 0
    # ...plus the cheapest ad launched last month, so "cost per purchase" has a zero case there too.
    lm_start, lm_end = month_bounds(anchor.replace(day=1) - timedelta(days=1))
    last_month = [r for r in rows if lm_start.isoformat() <= r["launched_on"] <= lm_end.isoformat()]
    if last_month:
        cheapest = min(last_month, key=lambda r: r["spend"])
        cheapest["purchases"], cheapest["revenue"] = 0, 0

    rows.sort(key=lambda r: (r["launched_on"], r["hook"]))
    for i, r in enumerate(rows, start=1):
        r["ad_id"] = f"AD-{i:04d}"
    return rows


COLUMNS = ["ad_id", "ad_name", "campaign", "format", "duration_s", "hook", "cta",
           "launched_on", "spend", "impressions", "clicks", "purchases", "revenue"]


def seed_database(anchor: date | None = None, *, reset: bool = False, db_path: str | None = None) -> int:
    """Insert synthetic ads. No-op if the table already has rows (unless reset). Returns rows inserted."""
    init_db(db_path)
    conn = connect(db_path)
    try:
        if reset:
            conn.execute("DELETE FROM ads")
        elif conn.execute("SELECT COUNT(*) FROM ads").fetchone()[0] > 0:
            return 0
        rows = generate_ads(anchor or today())
        conn.executemany(
            f"INSERT INTO ads ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
            [tuple(r[c] for c in COLUMNS) for r in rows],
        )
        conn.commit()
        return len(rows)
    finally:
        conn.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Seed the synthetic ads table.")
    p.add_argument("--reset", action="store_true", help="delete existing ads first")
    p.add_argument("--anchor", help="pretend today is YYYY-MM-DD (default: real today)")
    args = p.parse_args()
    anchor = date.fromisoformat(args.anchor) if args.anchor else None
    n = seed_database(anchor, reset=args.reset)
    print(f"Inserted {n} ads." if n else "Ads table already populated (use --reset to regenerate).")


if __name__ == "__main__":
    main()
