"""Run with `python -m pytest tests` or `python tests/test_cv.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.cv import forward_chain_splits  # noqa: E402
from src.data import FEATURES_PICK, FEATURES_STATS, LEAKAGE_COLS, YEAR_COL, load_test, load_train  # noqa: E402


def test_no_validation_year_in_its_training_fold():
    df = load_train()
    years = df[YEAR_COL].to_numpy()
    seen = []
    for train_idx, val_idx, year in forward_chain_splits(df):
        assert year not in set(years[train_idx])
        assert (years[train_idx] < year).all()
        assert (years[val_idx] == year).all()
        assert not set(train_idx) & set(val_idx)
        seen.append(year)
    assert seen == list(range(2016, 2021))


def test_feature_lists_have_no_leakage():
    for feats in (FEATURES_STATS, FEATURES_PICK):
        assert not set(feats) & set(LEAKAGE_COLS)
    assert "pick" not in FEATURES_STATS and "round" not in FEATURES_STATS


def test_row_counts():
    assert len(load_train()) == 535
    assert len(load_test()) == 141


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
