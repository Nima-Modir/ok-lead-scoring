from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from lead_scoring.config import SEED
from lead_scoring.features import LeadFeatureBuilder, make_preprocessor

XGB_PARAMS = dict(
    n_estimators=400, learning_rate=0.03, max_depth=2, min_child_weight=50,
    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
    tree_method="hist", random_state=SEED, n_jobs=-1,
)


def logistic_regression() -> Pipeline:
    return Pipeline([
        ("features", LeadFeatureBuilder()),
        ("pre", make_preprocessor(scale_numeric=True)),
        ("clf", LogisticRegression(C=0.5, max_iter=2000)),
    ])


def xgboost(scale_pos_weight: float = 1.0) -> Pipeline:
    return Pipeline([
        ("features", LeadFeatureBuilder()),
        ("pre", make_preprocessor(scale_numeric=False)),
        ("clf", XGBClassifier(**XGB_PARAMS, scale_pos_weight=scale_pos_weight)),
    ])


# simplest first (used in select_model)
CANDIDATES = {
    "logistic_regression": lambda pos_weight: logistic_regression(),
    "xgboost": lambda pos_weight: xgboost(),
    "xgboost_weighted": lambda pos_weight: xgboost(scale_pos_weight=pos_weight),
}

SHORT_NAMES = {"logistic_regression": "lr", "xgboost": "xgb", "xgboost_weighted": "xgbw"}
