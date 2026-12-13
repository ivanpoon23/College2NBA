"""Metrics, bootstrap confidence intervals and paired significance tests."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.data import ID_COL, RANDOM_STATE

METRICS = ["auc", "accuracy", "brier", "log_loss"]


def _auc(y, p):
    return roc_auc_score(y, p)


def _accuracy(y, p, threshold=0.5):
    return accuracy_score(y, (np.asarray(p) >= threshold).astype(int))


def _brier(y, p):
    return brier_score_loss(y, p)


def _log_loss(y, p):
    return log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])


METRIC_FNS = {"auc": _auc, "accuracy": _accuracy, "brier": _brier, "log_loss": _log_loss}


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """{'auc', 'accuracy', 'brier', 'log_loss'}; accuracy thresholds y_prob at `threshold`.

    AUC is NaN when y_true has only one class.
    """
    y, p = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    return {
        "auc": _auc(y, p) if len(np.unique(y)) == 2 else np.nan,
        "accuracy": _accuracy(y, p, threshold),
        "brier": _brier(y, p),
        "log_loss": _log_loss(y, p),
    }


def bootstrap_ci(y_true, y_prob, metric_fn, n: int = 2000, seed: int = RANDOM_STATE,
                 alpha: float = 0.05):
    """Percentile bootstrap: returns (point, low, high) for metric_fn(y_true, y_prob).

    Resamples with only one class are redrawn (so AUC is always defined).
    """
    y, p = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    point = metric_fn(y, p)
    vals = np.empty(n)
    i = 0
    while i < n:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals[i] = metric_fn(y[idx], p[idx])
        i += 1
    low, high = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(point), float(low), float(high)


# ---------------------------------------------------------------- DeLong test
def _midrank(x):
    """Midranks (1-based, ties averaged) of a 1-D array."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks_sorted = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks_sorted[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    ranks = np.empty(n)
    ranks[order] = ranks_sorted
    return ranks


def _fast_delong(preds_sorted, m):
    """Sun & Xu (2014) fast DeLong. preds_sorted: (k, n) with the m positives first.

    Returns (aucs, covariance matrix of the aucs).
    """
    n = preds_sorted.shape[1] - m
    k = preds_sorted.shape[0]
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_test(y_true, p1, p2):
    """Two-sided DeLong test for two correlated AUCs on the same rows.

    Returns (auc1, auc2, z, p_value).
    """
    y = np.asarray(y_true).astype(int)
    order = np.argsort(-y, kind="mergesort")  # positives first
    m = int(y.sum())
    preds = np.vstack([np.asarray(p1, float), np.asarray(p2, float)])[:, order]
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    if var <= 0:
        z = 0.0 if diff == 0 else np.sign(diff) * np.inf
    else:
        z = diff / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)


# ---------------------------------------------------------------- McNemar test
def mcnemar_test(y_true, p1, p2, threshold: float = 0.5):
    """McNemar test on the thresholded predictions of two models.

    b = rows model 1 gets right and model 2 gets wrong; c = the reverse.
    Exact binomial test when b + c < 25, otherwise chi-square with continuity
    correction. Returns (b, c, statistic, p_value); statistic is b for the
    exact test and the chi-square value otherwise.
    """
    y = np.asarray(y_true).astype(int)
    r1 = (np.asarray(p1) >= threshold).astype(int) == y
    r2 = (np.asarray(p2) >= threshold).astype(int) == y
    b = int(np.sum(r1 & ~r2))
    c = int(np.sum(~r1 & r2))
    if b + c == 0:
        return b, c, 0.0, 1.0
    if b + c < 25:
        return b, c, float(b), float(stats.binomtest(b, b + c, 0.5).pvalue)
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, float(stat), float(stats.chi2.sf(stat, 1))


# ---------------------------------------------------------------- comparison table
def _load_preds(path_or_df):
    if isinstance(path_or_df, pd.DataFrame):
        return path_or_df
    return pd.read_csv(Path(path_or_df))


SUBSETS = {"all": None, "round1": 1, "round2": 2}


def compare_models(pred_files: dict, baseline: str, threshold: float = 0.5,
                   n_boot: int = 2000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """One table comparing models on their prediction files.

    pred_files: {model_name: path to a prediction CSV (or a DataFrame)}.
    baseline: a key of pred_files; every other model is tested against it.
    Rows are (model, subset) with subset in all / round1 / round2. Columns: n,
    base_rate, each metric with <metric>_low/<metric>_high (95% bootstrap CI),
    and delong_p / mcnemar_p / mcnemar_b / mcnemar_c against the baseline
    (NaN on the baseline's own rows). Models are aligned on bbref_id; every
    file must cover the same players.
    """
    if baseline not in pred_files:
        raise KeyError(f"baseline {baseline!r} not in pred_files")
    preds = {k: _load_preds(v) for k, v in pred_files.items()}
    base = preds[baseline].set_index(ID_COL)

    rows = []
    for name, df in preds.items():
        df = df.set_index(ID_COL)
        if set(df.index) != set(base.index):
            raise ValueError(f"{name} does not cover the same players as {baseline}")
        df = df.loc[base.index]
        if not np.array_equal(df["y_true"].to_numpy(), base["y_true"].to_numpy()):
            raise ValueError(f"{name} has different labels from {baseline}")
        for subset, rnd in SUBSETS.items():
            mask = np.ones(len(df), bool) if rnd is None else (base["round"] == rnd).to_numpy()
            y = df["y_true"].to_numpy()[mask].astype(int)
            p = df["y_prob"].to_numpy()[mask]
            pb = base["y_prob"].to_numpy()[mask]
            row = {"model": name, "subset": subset, "n": int(mask.sum()),
                   "base_rate": float(y.mean())}
            for metric in METRICS:
                fn = METRIC_FNS[metric]
                if metric == "accuracy":
                    fn = lambda yy, pp: _accuracy(yy, pp, threshold)  # noqa: E731
                point, low, high = bootstrap_ci(y, p, fn, n=n_boot, seed=seed)
                row.update({metric: point, f"{metric}_low": low, f"{metric}_high": high})
            # Pooled AUC mixes folds whose models were fit on different years, so a
            # model that is constant within each fold (majority) is not exactly 0.5
            # pooled. The mean of per-year AUCs removes that effect.
            years = df["draft_year"].to_numpy()[mask] if "draft_year" in df else None
            if years is not None:
                per_year = [_auc(y[years == yr], p[years == yr]) for yr in np.unique(years)
                            if len(np.unique(y[years == yr])) == 2]
                row["auc_year_mean"] = float(np.mean(per_year)) if per_year else np.nan
            if name == baseline:
                row.update(delong_p=np.nan, mcnemar_b=np.nan, mcnemar_c=np.nan, mcnemar_p=np.nan)
            else:
                _, _, _, dp = delong_test(y, p, pb)
                b, c, _, mp = mcnemar_test(y, p, pb, threshold)
                row.update(delong_p=dp, mcnemar_b=b, mcnemar_c=c, mcnemar_p=mp)
            rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(pred_files: dict, pairs, threshold: float = 0.5) -> pd.DataFrame:
    """DeLong and McNemar tests for chosen pairs of models, overall and by round.

    pred_files: {model_name: path to a prediction CSV (or a DataFrame)}.
    pairs: list of (model, reference) names, both keys of pred_files.
    Returns one row per (model, reference, subset) with columns model, reference,
    subset, n, auc_model, auc_reference, delong_z, delong_p, mcnemar_b, mcnemar_c,
    mcnemar_p. b counts rows the model gets right and the reference gets wrong.
    Added in Task 3 (compare_models tests every model against one baseline only).
    """
    rows = []
    for name, reference in pairs:
        ref = _load_preds(pred_files[reference]).set_index(ID_COL)
        df = _load_preds(pred_files[name]).set_index(ID_COL)
        if set(df.index) != set(ref.index):
            raise ValueError(f"{name} and {reference} do not cover the same players")
        df = df.loc[ref.index]
        if not np.array_equal(df["y_true"].to_numpy(), ref["y_true"].to_numpy()):
            raise ValueError(f"{name} and {reference} have different labels")
        for subset, rnd in SUBSETS.items():
            if rnd is None:
                mask = np.ones(len(ref), bool)
            else:
                mask = (ref["round"] == rnd).to_numpy()
            y = ref["y_true"].to_numpy()[mask].astype(int)
            p1 = df["y_prob"].to_numpy()[mask]
            p2 = ref["y_prob"].to_numpy()[mask]
            auc1, auc2, z, dp = delong_test(y, p1, p2)
            b, c, _, mp = mcnemar_test(y, p1, p2, threshold)
            rows.append({"model": name, "reference": reference, "subset": subset,
                         "n": int(mask.sum()), "auc_model": auc1, "auc_reference": auc2,
                         "delong_z": z, "delong_p": dp, "mcnemar_b": b, "mcnemar_c": c,
                         "mcnemar_p": mp})
    return pd.DataFrame(rows)
