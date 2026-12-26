import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)

from lead_scoring.plots import GRAY, MODEL_COLORS, plt, save

TOP_K = (0.05, 0.10, 0.20, 0.30)


def top_k(y: np.ndarray, p: np.ndarray, k: float):
    n = max(1, int(round(len(p) * k)))
    idx = np.argsort(-p)[:n]
    precision = y[idx].mean()
    return precision, precision / y.mean(), y[idx].sum() / y.sum()


def compute_metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    m = {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "mean_score": p.mean(),
        "positive_rate": y.mean(),
    }
    for k in TOP_K:
        prec, lift, rec = top_k(y, p, k)
        m[f"precision@{int(k * 100)}"] = prec
        m[f"lift@{int(k * 100)}"] = lift
        m[f"recall@{int(k * 100)}"] = rec
    return {key: round(float(v), 4) for key, v in m.items()}


def plot_cv_results(cv: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, metric, title in zip(axes, ["pr_auc", "lift@10", "brier"],
                                 ["PR-AUC (higher is better)", "Lift in top 10% (higher is better)",
                                  "Brier score (lower is better)"]):
        for name, g in cv.groupby("model", sort=False):
            ax.plot(g["eval_month"], g[metric], marker="o", color=MODEL_COLORS.get(name), label=name)
        ax.set_title(title)
    axes[0].legend()
    fig.suptitle("Rolling monthly validation (train on all previous months)", fontsize=11)
    fig.tight_layout()
    save(fig, "model_cv_comparison")


def plot_roc_pr(y, preds: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        c = MODEL_COLORS.get(name)
        axes[0].plot(fpr, tpr, color=c, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
        axes[1].plot(rec, prec, color=c, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color=GRAY, lw=1)
    axes[1].axhline(np.mean(y), ls="--", color=GRAY, lw=1, label=f"random ({np.mean(y):.3f})")
    axes[0].set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-Recall curve (test)", xlabel="Recall", ylabel="Precision")
    axes[0].legend(loc="lower right")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "eval_roc_pr")


def plot_gains_and_deciles(y, p, model_name: str) -> None:
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p)
    frac = np.arange(1, len(y) + 1) / len(y) * 100
    gains = np.cumsum(y[order]) / y.sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(frac, gains, color=MODEL_COLORS.get(model_name), label=model_name)
    axes[0].plot([0, 100], [0, 100], "--", color=GRAY, lw=1, label="random")
    for k in (10, 20, 30):
        g = gains[int(len(y) * k / 100) - 1]
        axes[0].annotate(f"{g:.0f}%", (k, g), xytext=(-8, 8), textcoords="offset points", fontsize=8)
        axes[0].plot(k, g, "o", color="#444444", ms=4)
    axes[0].set(title="Cumulative gains (test)", xlabel="% of leads called (by score)",
                ylabel="% of purchases captured")
    axes[0].legend(loc="lower right")

    decile = pd.qcut(pd.Series(p).rank(method="first", ascending=False), 10, labels=range(1, 11))
    rate = pd.Series(y).groupby(decile, observed=True).mean() * 100
    axes[1].bar(rate.index.astype(int), rate.values, color=MODEL_COLORS.get(model_name), width=0.7)
    axes[1].axhline(y.mean() * 100, ls="--", color=GRAY, lw=1)
    axes[1].set(title="Conversion rate by score decile (test)", xlabel="Decile (1 = highest score)",
                ylabel="Conversion rate (%)")
    axes[1].set_xticks(range(1, 11))
    axes[1].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "eval_gains_deciles")


def plot_calibration(y, preds: dict) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    top = 0
    for name, p in preds.items():
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", ms=4, color=MODEL_COLORS.get(name), label=name)
        top = max(top, mean_pred.max(), frac_pos.max())
    ax.plot([0, top], [0, top], "--", color=GRAY, lw=1, label="perfect")
    ax.set(title="Calibration (test)", xlabel="Mean predicted probability", ylabel="Observed conversion rate")
    ax.legend()
    save(fig, "eval_calibration")


def plot_permutation_importance(model, X: pd.DataFrame, y, seed: int) -> pd.DataFrame:
    cols = [c for c in X.columns if c not in ("lead_id", "created_at", "completed_purchase")]
    r = permutation_importance(model, X[cols], y, scoring="average_precision",
                               n_repeats=5, random_state=seed, n_jobs=-1)
    imp = pd.DataFrame({"feature": cols, "importance": r.importances_mean, "std": r.importances_std})
    imp = imp.sort_values("importance")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(imp["feature"], imp["importance"], xerr=imp["std"], color="#257de0", height=0.65,
            error_kw={"ecolor": GRAY, "elinewidth": 1})
    ax.set(title="Permutation importance (test)", xlabel="Drop in PR-AUC when column is shuffled")
    ax.grid(axis="y", visible=False)
    save(fig, "eval_permutation_importance")
    return imp.sort_values("importance", ascending=False)
