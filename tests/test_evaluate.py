"""Run with `python -m pytest tests` or `python tests/test_evaluate.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.evaluate import delong_test, mcnemar_test  # noqa: E402


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    signal = y + rng.normal(0, 1, n)
    p1 = signal + rng.normal(0, 0.5, n)   # strong model
    p2 = signal + rng.normal(0, 1.5, n)   # weaker, correlated model
    return y, p1, p2


def test_delong_aucs_match_sklearn():
    y, p1, p2 = _synthetic()
    a1, a2, _, _ = delong_test(y, p1, p2)
    assert np.isclose(a1, roc_auc_score(y, p1))
    assert np.isclose(a2, roc_auc_score(y, p2))


def test_delong_se_matches_bootstrap():
    y, p1, p2 = _synthetic()
    a1, a2, z, p = delong_test(y, p1, p2)
    se_delong = (a1 - a2) / z
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        diffs.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    se_boot = np.std(diffs, ddof=1)
    assert abs(se_delong - se_boot) / se_boot < 0.15, (se_delong, se_boot)
    assert p < 0.05


def test_delong_identical_models():
    y, p1, _ = _synthetic()
    _, _, z, p = delong_test(y, p1, p1)
    assert z == 0 and p == 1


def test_mcnemar_exact_and_chi2():
    y = np.array([1] * 10 + [0] * 10)
    p1 = np.where(y == 1, 0.9, 0.1)
    p2 = p1.copy(); p2[:3] = 0.1          # model 2 wrong on 3 rows -> b=3, c=0
    b, c, _, p = mcnemar_test(y, p1, p2)
    assert (b, c) == (3, 0) and np.isclose(p, 0.25)
    y = np.ones(100, int)
    p1 = np.full(100, 0.9); p2 = p1.copy(); p2[:30] = 0.1
    b, c, stat, p = mcnemar_test(y, p1, p2)
    assert (b, c) == (30, 0) and np.isclose(stat, 29 ** 2 / 30)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
