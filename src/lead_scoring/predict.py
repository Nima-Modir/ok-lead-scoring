import logging
import uuid
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from lead_scoring import config, data, db

log = logging.getLogger(__name__)


def load_artifact(model_version: str | None = None) -> dict:
    name = f"{model_version}.joblib" if model_version else "latest.joblib"
    path = config.MODELS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the 'train' command first")
    return joblib.load(path)


def assign_tiers(scores: np.ndarray, thresholds: dict) -> np.ndarray:
    return np.select(
        [scores >= thresholds["P1"], scores >= thresholds["P2"], scores >= thresholds["P3"]],
        ["P1", "P2", "P3"],
        default="P4",
    )


def score_leads(leads: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    scores = artifact["model"].predict_proba(leads)[:, 1]
    out = pd.DataFrame({
        "lead_id": leads["lead_id"].values,
        "score": scores.round(6),
        "expected_value": (scores * leads["expected_margin"].values).round(0),
        "priority_tier": assign_tiers(scores, artifact["tier_thresholds"]),
    })
    out["priority_rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("priority_rank").reset_index(drop=True)


def run_prediction(since: str | None = None, model_version: str | None = None) -> pd.DataFrame:
    artifact = load_artifact(model_version)
    engine = db.get_engine()
    db.run_sql_file(engine, "schema.sql")

    # TODO: in production only score new/open leads
    leads = data.clean_leads(data.fetch_leads(engine, since))
    if leads.empty:
        log.warning("No leads to score")
        return pd.DataFrame()

    scored = score_leads(leads, artifact)
    scored["model_version"] = artifact["model_version"]
    scored["scoring_run_id"] = uuid.uuid4().hex[:12]
    scored["scored_at"] = datetime.now(timezone.utc)

    with engine.begin() as conn:
        scored.to_sql("lead_scores", conn, if_exists="append", index=False, method="multi", chunksize=5000)

    log.info("Scored %d leads with model %s (run %s)", len(scored), artifact["model_version"],
             scored["scoring_run_id"].iloc[0])
    log.info("Tier sizes: %s", scored["priority_tier"].value_counts().sort_index().to_dict())
    return scored
