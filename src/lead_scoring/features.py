import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["product_type", "channel", "device", "partner", "city", "insurance_company", "payment_type"]

NUMERIC = [
    "minutes_since_abandonment", "days_to_policy_expiry", "price", "discount_percent",
    "has_previous_purchase", "visited_offer_page", "incoming_call_last_24h",
    "sessions_last_7d", "offer_views_last_7d", "price_comparisons_last_7d", "days_since_last_visit",
    "is_expired", "net_price", "log_price", "price_vs_product_median",
    "views_per_session", "comparisons_per_session", "offer_tracking_mismatch", "discount_missing",
]

# expected_margin is not a feature: it's just price * fixed rate of these three columns
RATE_KEYS = ["product_type", "insurance_company", "payment_type"]


class LeadFeatureBuilder(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y=None):
        rate = X["expected_margin"] / X["price"]
        self.margin_rate_ = rate.groupby([X[k] for k in RATE_KEYS]).median().to_dict()
        self.product_rate_ = rate.groupby(X["product_type"]).median().to_dict()
        self.price_median_ = X.groupby("product_type")["price"].median().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["city"] = X["city"].fillna("Unknown")

        # rebuild missing price from margin
        keys = list(zip(*(X[k] for k in RATE_KEYS)))
        rate = pd.Series([self.margin_rate_.get(k, np.nan) for k in keys], index=X.index)
        rate = rate.fillna(X["product_type"].map(self.product_rate_))
        X["price"] = X["price"].fillna(X["expected_margin"] / rate)

        X["discount_missing"] = X["discount_percent"].isna().astype(int)
        discount = X["discount_percent"].fillna(0)

        X["is_expired"] = (X["days_to_policy_expiry"] < 0).astype(int)
        X["net_price"] = X["price"] * (1 - discount / 100)
        X["log_price"] = np.log(X["price"])
        X["price_vs_product_median"] = X["price"] / X["product_type"].map(self.price_median_)
        sessions = X["sessions_last_7d"].clip(lower=1)
        X["views_per_session"] = X["offer_views_last_7d"] / sessions
        X["comparisons_per_session"] = X["price_comparisons_last_7d"] / sessions
        X["offer_tracking_mismatch"] = ((X["visited_offer_page"] == 1) & (X["offer_views_last_7d"] == 0)).astype(int)

        for c in CATEGORICAL:
            X[c] = X[c].astype(str)
        return X[CATEGORICAL + NUMERIC]


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
