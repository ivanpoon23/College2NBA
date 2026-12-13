"""Smoke test of the test-evaluation code on a pretend holdout from train.csv.

Run with `python -m pytest tests` or `python tests/test_run_test.py`.
The models are fit on the 2010-2017 classes and "tested" on 2018-2020, so the
code in scripts/run_test.py and scripts/make_test_figures.py is checked before
the real (one-time) run. test.csv is never loaded, and every output goes to a
temporary folder.
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.cv import PRED_COLUMNS  # noqa: E402
from src.data import load_train  # noqa: E402
from src.evaluate import delong_test, mcnemar_test, paired_tests  # noqa: E402
from src.models import MODELS  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_CACHE = {}


def _pretend_run():
    """Predictions and metrics table on the pretend holdout, computed once per session."""
    if "preds" not in _CACHE:
        run_test = _load_script("run_test")
        df = load_train()
        train = df[df.draft_year < 2018].reset_index(drop=True)
        holdout = df[df.draft_year >= 2018].reset_index(drop=True)
        _CACHE["holdout"] = holdout
        _CACHE["preds"] = run_test.predict_holdout(train, holdout)
        _CACHE["table"] = run_test.metrics_table(_CACHE["preds"])
    return _CACHE["holdout"], _CACHE["preds"], _CACHE["table"]


def test_predict_holdout_and_metrics_table():
    run_test = _load_script("run_test")
    holdout, preds, table = _pretend_run()
    assert list(preds) == list(MODELS)
    for name, p in preds.items():
        assert list(p.columns) == PRED_COLUMNS
        assert len(p) == len(holdout)
        assert p["y_prob"].between(0, 1).all()
        assert (p["model"] == name).all()

    assert len(table) == 3 * len(MODELS)
    for col in ("auc_low", "auc_high", "brier_low", "log_loss_high", "delong_p",
                "mcnemar_p", "vs_logreg_delong_p", "vs_logreg_mcnemar_p"):
        assert col in table.columns, col
    gbm = table[table.model.isin(["gbm_stats", "gbm_stats_pick"])]
    assert gbm["vs_logreg_delong_p"].notna().all()
    others = table[~table.model.isin(["gbm_stats", "gbm_stats_pick"])]
    assert others["vs_logreg_delong_p"].isna().all()

    with tempfile.TemporaryDirectory() as tmp:
        run_test.write_predictions(preds, Path(tmp))
        for name in MODELS:
            assert (Path(tmp) / f"{name}.csv").exists()


def test_paired_tests_match_single_tests():
    _, preds, _ = _pretend_run()
    out = paired_tests(preds, [("gbm_stats_pick", "logreg_stats_pick")])
    row = out[out.subset == "all"].iloc[0]
    a = preds["gbm_stats_pick"]
    b = preds["logreg_stats_pick"]
    _, _, _, p = delong_test(a.y_true, a.y_prob, b.y_prob)
    bb, cc, _, mp = mcnemar_test(a.y_true, a.y_prob, b.y_prob)
    assert np.isclose(row.delong_p, p)
    assert (row.mcnemar_b, row.mcnemar_c) == (bb, cc)
    assert np.isclose(row.mcnemar_p, mp)
    assert list(out.subset) == ["all", "round1", "round2"]


def test_test_figures_render():
    figures = _load_script("make_test_figures")
    _, preds, table = _pretend_run()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        figures.plot_roc(preds, table, tmp / "roc.png")
        figures.plot_auc(table, tmp / "auc.png")
        figures.plot_calibration(preds, tmp / "cal.png")
        for f in ("roc.png", "auc.png", "cal.png"):
            assert (tmp / f).stat().st_size > 10_000
    shift = figures.validation_vs_test(table, table)
    assert len(shift) == 3 * len(MODELS)
    assert np.allclose(shift["test_minus_val_auc"], 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
