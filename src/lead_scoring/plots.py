import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lead_scoring import config  # noqa: E402

BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
MODEL_COLORS = {"logistic_regression": BLUE, "xgboost": ORANGE, "xgboost_weighted": GREEN}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 120, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
})


def save(fig, name: str) -> None:
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.CHARTS_DIR / f"{name}.png")
    plt.close(fig)
