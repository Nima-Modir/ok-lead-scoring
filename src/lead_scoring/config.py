import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
CHARTS_DIR = Path(os.getenv("CHARTS_DIR", ROOT_DIR / "charts"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT_DIR / "models"))
SQL_DIR = ROOT_DIR / "sql"

LEADS_CSV = DATA_DIR / "leads.csv"

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg2://lead_user:lead_pass@localhost:5432/lead_scoring"
)

SEED = 42
TARGET = "completed_purchase"
TEST_START = "2026-08-01"

COLUMN_MAP = {
    "Lead ID": "lead_id",
    "Created At": "created_at",
    "Product Type": "product_type",
    "Channel": "channel",
    "Device": "device",
    "Partner": "partner",
    "City": "city",
    "Insurance Company": "insurance_company",
    "Payment Type": "payment_type",
    "Minutes Since Abandonment": "minutes_since_abandonment",
    "Days To Policy Expiry": "days_to_policy_expiry",
    "Price": "price",
    "Discount Percent": "discount_percent",
    "Has Previous Purchase": "has_previous_purchase",
    "Visited Offer Page": "visited_offer_page",
    "Incoming Call Last 24h": "incoming_call_last_24h",
    "Sessions Last 7d": "sessions_last_7d",
    "Offer Views Last 7d": "offer_views_last_7d",
    "Price Comparisons Last 7d": "price_comparisons_last_7d",
    "Days Since Last Visit": "days_since_last_visit",
    "Expected Margin": "expected_margin",
    "Completed Purchase": "completed_purchase",
}

# P1 = top 10%, P2 = next 20%, P3 = next 30%, P4 = rest
TIER_QUANTILES = {"P1": 0.90, "P2": 0.70, "P3": 0.40}
