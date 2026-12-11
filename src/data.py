"""Data loading, engineered features, feature lists and the shared preprocessor.

Every model in the project should get its columns from FEATURES_STATS or
FEATURES_PICK and its preprocessing from build_preprocessor, so all models see
the same inputs.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

RANDOM_STATE = 441
TARGET = "made_3rd_season"
ID_COL = "bbref_id"
YEAR_COL = "draft_year"

# Outcome columns: known only after the draft, so they must never be features.
LEAKAGE_COLS = ["nba_g_season1", "nba_g_season2", "nba_g_season3", TARGET]

# Identifiers and bookkeeping columns: not leakage, but not features either.
NON_FEATURE_COLS = [
    "player", ID_COL, "cbb_id", "college", "nba_team", YEAR_COL, "split",
    "has_college_stats", "cbb_draft_year_check", "conf", "class",
]

POWER_CONFS = {"ACC", "Big Ten", "Big 12", "SEC", "Pac-10", "Pac-12", "Big East"}
CLASS_ORDER = {"FR": 1, "SO": 2, "JR": 3, "SR": 4}
POS_CATEGORIES = ["G", "F", "C"]
RSCI_UNRANKED_FILL = 150  # below every ranked recruit (RSCI lists the top 100)

CATEGORICAL_FEATURES = ["pos"]

_BIO = ["age_draft", "height_in", "weight_lb", "rsci_rank", "rsci_unranked"]
_CONTEXT = ["college_seasons", "class_ord", "power_conf", "sos", "career_sos",
            "team_srs", "team_win_pct"]
_BOX = ["games", "games_started", "mp_per_g", "fg_pct", "fg3_pct", "ft_pct",
        "efg_pct", "fg3a_per_g", "fta_per_g"]
_PER40 = ["pts_per40", "trb_per40", "orb_per40", "drb_per40", "ast_per40",
          "stl_per40", "blk_per40", "tov_per40", "pf_per40", "fga_per40",
          "fg3a_per40", "fta_per40"]
_ADV = ["per", "ts_pct", "usg_pct", "ast_pct", "trb_pct", "stl_pct", "blk_pct",
        "tov_pct", "ws_per_40", "obpm", "dbpm", "bpm", "fg3a_per_fga_pct",
        "fta_per_fga_pct"]
_CAREER = ["career_mp", "career_pts_per40", "career_trb_per40",
           "career_ast_per40", "career_stl_per40", "career_blk_per40",
           "career_tov_per40"]

# College stats and bio only: no draft position (no `pick`, no `round`).
FEATURES_STATS = _BIO + _CONTEXT + _BOX + _PER40 + _ADV + _CAREER + CATEGORICAL_FEATURES
# The same plus draft position.
FEATURES_PICK = FEATURES_STATS + ["pick"]

for _feats in (FEATURES_STATS, FEATURES_PICK):
    assert not set(_feats) & set(LEAKAGE_COLS), "leakage column in a feature list"
    assert not set(_feats) & set(NON_FEATURE_COLS), "identifier column in a feature list"
    assert len(_feats) == len(set(_feats)), "duplicate feature"
assert "pick" not in FEATURES_STATS and "round" not in FEATURES_STATS
assert "round" not in FEATURES_PICK


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered columns added.

    rsci_unranked  1 if rsci_rank was blank; rsci_rank is then filled with 150
    power_conf     1 for ACC, Big Ten, Big 12, SEC, Pac-10/Pac-12, Big East
    class_ord      FR=1, SO=2, JR=3, SR=4 (NaN when class is unknown)
    fg3_pct        0 where the player attempted no threes
    """
    df = df.copy()
    df["rsci_unranked"] = df["rsci_rank"].isna().astype(int)
    df["rsci_rank"] = df["rsci_rank"].fillna(RSCI_UNRANKED_FILL)
    df["power_conf"] = df["conf"].isin(POWER_CONFS).astype(int)
    df["class_ord"] = df["class"].map(CLASS_ORDER)
    df["fg3_pct"] = df["fg3_pct"].fillna(0.0)
    return df


def _load(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / name)
    return add_engineered_features(df).reset_index(drop=True)


def load_train() -> pd.DataFrame:
    """Draft classes 2010-2020 (535 rows), with engineered features."""
    return _load("train.csv")


def load_test() -> pd.DataFrame:
    """Draft classes 2021-2023 (141 rows), with engineered features.

    Held out: use it once, at the end of the project.
    """
    return _load("test.csv")


def build_preprocessor(features, scale: bool) -> ColumnTransformer:
    """ColumnTransformer for the given feature list.

    Numeric columns: median imputation with a missing-indicator column, then
    StandardScaler if scale=True. Categorical columns (pos): one-hot over
    G/F/C; a missing position becomes all zeros.
    """
    features = list(features)
    cat = [c for c in features if c in CATEGORICAL_FEATURES]
    num = [c for c in features if c not in CATEGORICAL_FEATURES]

    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    transformers = []
    if num:
        transformers.append(("num", Pipeline(num_steps), num))
    if cat:
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(categories=[POS_CATEGORIES] * len(cat),
                                     handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat))
    return ColumnTransformer(transformers, remainder="drop")
