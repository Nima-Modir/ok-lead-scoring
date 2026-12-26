import json
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text

from lead_scoring import config, data, db, evaluate
from lead_scoring.models import CANDIDATES, SHORT_NAMES

log = logging.getLogger(__name__)
TARGET = config.TARGET


def pos_weight(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / (y == 1).sum())


def rolling_cv(dev: pd.DataFrame) -> pd.DataFrame:
    months = dev["created_at"].dt.to_period("M")
    month_list = sorted(months.unique())
    rows = []
    for i in range(1, len(month_list)):
        tr, va = dev[months < month_list[i]], dev[months == month_list[i]]
        for name, make_model in CANDIDATES.items():
            model = make_model(pos_weight(tr[TARGET])).fit(tr, tr[TARGET])
            p = model.predict_proba(va)[:, 1]
            rows.append({"eval_month": str(month_list[i]), "model": name, **evaluate.compute_metrics(va[TARGET], p)})
            log.info("CV %s | %-20s pr_auc=%.4f roc_auc=%.4f", month_list[i], name, rows[-1]["pr_auc"], rows[-1]["roc_auc"])
    return pd.DataFrame(rows)


def select_model(cv: pd.DataFrame) -> str:
    per_fold = cv.pivot(index="eval_month", columns="model", values="pr_auc")
    best = per_fold.mean().idxmax()
    # if a simpler model is within the fold-to-fold noise, take the simpler one
    for name in CANDIDATES:
        if name == best:
            break
        diff = per_fold[best] - per_fold[name]
        if diff.mean() <= diff.std():
            log.info("%s is within noise of %s (gap %.4f, std %.4f) -> choosing the simpler one",
                     name, best, diff.mean(), diff.std())
            return name
    return best


def tier_thresholds(scores: np.ndarray) -> dict:
    return {tier: float(np.quantile(scores, q)) for tier, q in config.TIER_QUANTILES.items()}


def run_training() -> dict:
    df = data.load_clean_leads()
    dev, test = data.time_split(df)
    log.info("dev: %d rows (%s -> %s), test: %d rows (%s -> %s)",
             len(dev), dev["created_at"].min().date(), dev["created_at"].max().date(),
             len(test), test["created_at"].min().date(), test["created_at"].max().date())

    cv = rolling_cv(dev)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cv.to_csv(config.MODELS_DIR / "cv_results.csv", index=False)
    evaluate.plot_cv_results(cv)
    log.info("Mean CV metrics:\n%s", cv.groupby("model")[["roc_auc", "pr_auc", "lift@10", "brier", "mean_score"]].mean().round(4))
    chosen = select_model(cv)
    log.info("Selected model: %s", chosen)

    test_preds, test_metrics, fitted = {}, {}, {}
    for name, make_model in CANDIDATES.items():
        fitted[name] = make_model(pos_weight(dev[TARGET])).fit(dev, dev[TARGET])
        test_preds[name] = fitted[name].predict_proba(test)[:, 1]
        test_metrics[name] = evaluate.compute_metrics(test[TARGET], test_preds[name])
    log.info("Test metrics:\n%s", pd.DataFrame(test_metrics).round(4))

    unweighted = {k: v for k, v in test_preds.items() if k != "xgboost_weighted"}
    evaluate.plot_roc_pr(test[TARGET], unweighted)
    evaluate.plot_calibration(test[TARGET], unweighted)
    evaluate.plot_gains_and_deciles(test[TARGET], test_preds[chosen], chosen)
    importance = evaluate.plot_permutation_importance(fitted[chosen], test, test[TARGET], config.SEED)
    log.info("Top features:\n%s", importance.head(8).to_string(index=False))

    final_model = CANDIDATES[chosen](pos_weight(df[TARGET])).fit(df, df[TARGET])
    trained_at = datetime.now(timezone.utc)
    data_end = df["created_at"].max()
    version = f"{SHORT_NAMES[chosen]}_{trained_at:%Y%m%d_%H%M}"

    artifact = {
        "model": final_model,
        "model_version": version,
        "algorithm": chosen,
        "trained_at": trained_at.isoformat(),
        "train_rows": len(df),
        "train_data_end": str(data_end),
        "tier_thresholds": tier_thresholds(final_model.predict_proba(df)[:, 1]),
        "test_metrics": test_metrics[chosen],
    }
    path = config.MODELS_DIR / f"{version}.joblib"
    joblib.dump(artifact, path)
    joblib.dump(artifact, config.MODELS_DIR / "latest.joblib")
    (config.MODELS_DIR / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    register_model(artifact, path.name)
    log.info("Saved model %s to %s", version, path)
    return artifact


def register_model(artifact: dict, artifact_path: str) -> None:
    engine = db.get_engine()
    db.run_sql_file(engine, "schema.sql")
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO model_registry (model_version, algorithm, trained_at, train_rows,
                                            train_data_end, test_metrics, artifact_path)
                VALUES (:v, :a, :t, :n, :e, CAST(:m AS JSONB), :p)
                ON CONFLICT (model_version) DO NOTHING
            """),
            {"v": artifact["model_version"], "a": artifact["algorithm"], "t": artifact["trained_at"],
             "n": artifact["train_rows"], "e": artifact["train_data_end"],
             "m": json.dumps(artifact["test_metrics"]), "p": artifact_path},
        )
