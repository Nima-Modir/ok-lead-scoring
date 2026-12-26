import logging

import pandas as pd

from lead_scoring import config, data, db
from lead_scoring.plots import BLUE, GRAY, plt, save

log = logging.getLogger(__name__)
TARGET = config.TARGET


def data_quality_summary(raw: pd.DataFrame) -> None:
    dup_ids = raw["lead_id"].duplicated().sum()
    log.info("Rows: %d | duplicated lead_id rows: %d", len(raw), dup_ids)
    missing = raw.isna().sum()
    for col, n in missing[missing > 0].items():
        log.info("Missing %-18s %5d (%.1f%%)", col, n, n / len(raw) * 100)
    rate = raw["expected_margin"] / raw["price"]
    spread = rate.groupby([raw["product_type"], raw["insurance_company"], raw["payment_type"]]).std().max()
    log.info("expected_margin / price: max std inside (product, company, payment) groups = %.4f", spread)
    mismatch = ((raw["visited_offer_page"] == 1) & (raw["offer_views_last_7d"] == 0)).sum()
    log.info("visited_offer_page=1 but offer_views_last_7d=0: %d rows", mismatch)
    log.info("Expired policies (days_to_policy_expiry < 0): %d rows", (raw["days_to_policy_expiry"] < 0).sum())


def plot_target_over_time(df: pd.DataFrame) -> None:
    weekly = df.set_index("created_at").resample("W")[TARGET].agg(["mean", "size"])
    weekly = weekly[weekly["size"] > 1000]  # first/last week are partial
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(weekly.index, weekly["mean"] * 100, marker="o", ms=4, color=BLUE)
    ax.axhline(df[TARGET].mean() * 100, ls="--", color=GRAY, lw=1)
    ax.axvline(pd.Timestamp(config.TEST_START), color=GRAY, lw=1, ls=":")
    ax.text(pd.Timestamp(config.TEST_START), ax.get_ylim()[1] * 0.98, " test period", fontsize=8, va="top")
    ax.set_ylim(0, None)
    ax.set(title="Weekly conversion rate", ylabel="Conversion rate (%)")
    save(fig, "eda_conversion_over_time")


def plot_conversion_by_feature(df: pd.DataFrame) -> None:
    d = df.assign(
        expiry_bucket=pd.cut(df["days_to_policy_expiry"], [-21, -1, 7, 14, 30, 61],
                             labels=["expired", "0-7", "8-14", "15-30", "31+"]),
        abandon_bucket=pd.cut(df["minutes_since_abandonment"], [0, 30, 60, 120, 240, 360],
                              labels=["<30m", "30-60m", "1-2h", "2-4h", "4-6h"]),
    )
    cols = ["visited_offer_page", "has_previous_purchase", "incoming_call_last_24h", "expiry_bucket",
            "abandon_bucket", "product_type", "channel", "payment_type", "insurance_company", "city"]
    base = df[TARGET].mean() * 100

    fig, axes = plt.subplots(2, 5, figsize=(16, 6.2))
    for ax, col in zip(axes.ravel(), cols):
        if col in ("expiry_bucket", "abandon_bucket"):
            rate = d.groupby(col, observed=True)[TARGET].mean()[::-1] * 100
            rate.index = rate.index.astype(str)
        else:
            rate = d.groupby(d[col].fillna("missing").astype(str))[TARGET].mean().sort_values() * 100
        ax.barh(rate.index, rate.values, color=BLUE, height=0.65)
        ax.axvline(base, ls="--", color=GRAY, lw=1)
        ax.set_title(col, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Conversion rate (%) by feature - dashed line = overall rate", fontsize=11)
    fig.tight_layout()
    save(fig, "eda_conversion_by_feature")


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    cols = ["minutes_since_abandonment", "days_to_policy_expiry", "price", "discount_percent",
            "sessions_last_7d", "offer_views_last_7d", "price_comparisons_last_7d", "days_since_last_visit"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5))
    for ax, col in zip(axes.ravel(), cols):
        ax.hist(df[col].dropna(), bins=40, color=BLUE, edgecolor="white", linewidth=0.4)
        ax.set_title(col, fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "eda_numeric_distributions")


def run_eda() -> None:
    raw = data.fetch_leads(db.get_engine())
    data_quality_summary(raw)
    df = data.clean_leads(raw)
    plot_target_over_time(df)
    plot_conversion_by_feature(df)
    plot_numeric_distributions(df)
    log.info("EDA charts saved to %s", config.CHARTS_DIR)
