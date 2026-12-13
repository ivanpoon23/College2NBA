"""Final test figures and the validation-vs-test table (Task 3, step 8).

    python scripts/make_test_figures.py
Run after scripts/run_test.py. Reads results/test/<model>.csv,
results/tables/test_metrics.csv and results/tables/validation_metrics.csv; fits
nothing and changes no model. Writes:
  figures/roc_test.png                      ROC curves of the six models on test
  figures/auc_test.png                      test AUC with 95% bootstrap CIs
  figures/calibration_test.png              reliability curves of the three pick models
  results/tables/validation_vs_test_auc.csv validation and test AUC side by side
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from src.models import MODELS  # noqa: E402
from src.plotting import INK, MUTED, STYLE, style_axes  # noqa: E402

TEST_DIR = ROOT / "results" / "test"
TABLES = ROOT / "results" / "tables"
FIG = ROOT / "figures"
CALIBRATION_MODELS = ["pick_only", "logreg_stats_pick", "gbm_stats_pick"]
N_CAL_BINS = 6


def plot_roc(preds: dict, table: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(5.8, 5.4), dpi=200)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    for name in MODELS:
        p = preds[name]
        fpr, tpr, _ = roc_curve(p["y_true"], p["y_prob"])
        r = table[(table.model == name) & (table.subset == "all")].iloc[0]
        s = STYLE[name]
        ax.plot(fpr, tpr, color=s["color"], ls=s["ls"], lw=2,
                label=f"{s['label']} ({r.auc:.3f})")
    style_axes(ax, grid_axis="both")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate", color=INK, fontsize=9)
    ax.set_ylabel("True positive rate", color=INK, fontsize=9)
    n = len(preds["pick_only"])
    ax.set_title(f"ROC curves on the test set (2021–2023, {n} players)", loc="left",
                 color=INK, fontsize=10)
    ax.legend(title="Model (test AUC)", title_fontsize=8, frameon=False, fontsize=8,
              loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_auc(table: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
    names = list(MODELS)
    for i, name in enumerate(names):
        r = table[(table.model == name) & (table.subset == "all")].iloc[0]
        s = STYLE[name]
        face = s["color"] if s["filled"] else "white"
        ax.bar(i, r.auc, width=0.62, color=face, edgecolor=s["color"], linewidth=2,
               hatch=None if s["filled"] else "///")
        ax.errorbar(i, r.auc, yerr=[[r.auc - r.auc_low], [r.auc_high - r.auc]], fmt="none",
                    ecolor=INK, elinewidth=1.2, capsize=4)
        ax.annotate(f"{r.auc:.3f}", (i, r.auc_high), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    labels = []
    for name in names:
        labels.append(STYLE[name]["label"].replace(", ", ",\n"))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=0)
    style_axes(ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test AUC (95% bootstrap CI)", color=INK, fontsize=9)
    n = int(table[(table.model == "pick_only") & (table.subset == "all")].n.iloc[0])
    ax.set_title(f"Test AUC by model (2021–2023, {n} players)", loc="left", color=INK,
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(preds: dict, path: Path):
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=200)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    for name in CALIBRATION_MODELS:
        p = preds[name]
        s = STYLE[name]
        frac, mean_pred = calibration_curve(p["y_true"], p["y_prob"], n_bins=N_CAL_BINS,
                                            strategy="quantile")
        ax.plot(mean_pred, frac, color=s["color"], ls=s["ls"], lw=2, marker="o", ms=6,
                mec="white", mew=1.2, label=s["label"])
    style_axes(ax, grid_axis="both")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"Mean predicted probability ({N_CAL_BINS} equal-count bins)", color=INK,
                  fontsize=9)
    ax.set_ylabel("Share that reached a 3rd season", color=INK, fontsize=9)
    ax.set_title("Calibration on the test set (2021–2023)", loc="left", color=INK,
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def validation_vs_test(validation: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """AUC (with CI), base rate and n on validation and test, per model and subset."""
    cols = ["model", "subset", "n", "base_rate", "auc", "auc_low", "auc_high", "brier"]
    val_names = {}
    test_names = {}
    for c in cols[2:]:
        val_names[c] = f"val_{c}"
        test_names[c] = f"test_{c}"
    v = validation[cols].rename(columns=val_names)
    t = test[cols].rename(columns=test_names)
    out = v.merge(t, on=["model", "subset"], how="inner", validate="one_to_one")
    out["test_minus_val_auc"] = out["test_auc"] - out["val_auc"]
    return out


def main():
    preds = {}
    for name in MODELS:
        preds[name] = pd.read_csv(TEST_DIR / f"{name}.csv")
    table = pd.read_csv(TABLES / "test_metrics.csv")
    validation = pd.read_csv(TABLES / "validation_metrics.csv")

    plot_roc(preds, table, FIG / "roc_test.png")
    plot_auc(table, FIG / "auc_test.png")
    plot_calibration(preds, FIG / "calibration_test.png")
    shift = validation_vs_test(validation, table)
    shift.to_csv(TABLES / "validation_vs_test_auc.csv", index=False)
    with pd.option_context("display.width", 200):
        print(shift[["model", "subset", "val_base_rate", "val_auc", "test_base_rate",
                     "test_auc", "test_minus_val_auc"]].round(3).to_string(index=False))
    print("written: figures/roc_test.png, figures/auc_test.png, figures/calibration_test.png, "
          "results/tables/validation_vs_test_auc.csv")


if __name__ == "__main__":
    main()
