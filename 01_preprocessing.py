# =====================================================================
# 01_preprocessing.py — Data loading, grouping, and array preparation
# =====================================================================
#
# Functions:
#   load_dataset(path)          -> pd.DataFrame (60 rows)
#   build_group_table(df)       -> pd.DataFrame (12 group means)
#   summarize_dataset(df)       -> pd.DataFrame (descriptive stats)
#   stage_load_and_summary()    -> (df, df_groups)
#   stage_prepare_arrays(df)    -> (X, y, groups, X_tr, X_te,
#                                   y_tr, y_te, split_labels)
#
# How to call:
#   from preprocessing import stage_load_and_summary, stage_prepare_arrays
#   df, df_groups = stage_load_and_summary()
#   X, y, groups, X_tr, X_te, y_tr, y_te, split_labels = stage_prepare_arrays(df)
# =====================================================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from config import FEATURE_COLS, TARGET_COLS, RANDOM_STATE
from utils import resolve_data_path


def load_dataset(path: str) -> pd.DataFrame:
    """Load the MDF Excel dataset and assign standard column names."""
    df = pd.read_excel(path, header=0)
    df.columns = ["Group", "Density", "SpindleSpeed", "FeedRate", "Ra", "Adhesion"]
    df = df.dropna().reset_index(drop=True)
    return df


def build_group_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate individual observations into group-level statistics.
    Returns one row per unique parameter combination (12 groups).
    """
    return (
        df.groupby("Group")
        .agg(
            Density       =("Density",      "first"),
            SpindleSpeed  =("SpindleSpeed", "first"),
            FeedRate      =("FeedRate",     "first"),
            Ra_mean       =("Ra",           "mean"),
            Ra_std        =("Ra",           "std"),
            Adhesion_mean =("Adhesion",     "mean"),
            Adhesion_std  =("Adhesion",     "std"),
            n             =("Ra",           "count"),
        )
        .reset_index()
        .round(4)
    )


def summarize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for all feature and target columns."""
    return df[FEATURE_COLS + TARGET_COLS].describe().T.round(4)


def stage_load_and_summary() -> tuple:
    """
    Resolve the dataset path, load data, and build the group table.
    Returns (df, df_groups).
    """
    path = resolve_data_path()
    print(f"Loading dataset: {path}")
    df        = load_dataset(path)
    df_groups = build_group_table(df)
    print(f"  Rows: {len(df)}  |  Groups: {len(df_groups)}"
          f"  |  Features: {FEATURE_COLS}  (Group No excluded)")
    return df, df_groups


def stage_prepare_arrays(df: pd.DataFrame) -> tuple:
    """
    Convert the dataframe into NumPy arrays for model training.

    NOTE — Group No is used only as the LOGO-CV grouping key.
    It is never included in FEATURE_COLS and never seen by any model.

    Within-group variance is near-zero (~0.003–0.010), so per-fold
    R² is meaningless. All LOGO-CV evaluations use pooled global R².

    Returns:
        X            — full feature matrix (60 x 3)
        y            — full target matrix  (60 x 2)
        groups       — group label per row (for LOGO-CV)
        X_tr, X_te   — 80/20 split feature arrays
        y_tr, y_te   — 80/20 split target arrays
        split_labels — array of 'Train'/'Test' strings (60,)
    """
    X      = df[FEATURE_COLS].values.astype(float)
    y      = df[TARGET_COLS].values.astype(float)
    groups = df["Group"].values.astype(int)

    idx_all = np.arange(len(df))
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=0.20, random_state=RANDOM_STATE
    )
    X_tr, X_te = X[idx_tr], X[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]

    split_labels = np.array(["Train"] * len(df), dtype=object)
    split_labels[idx_te] = "Test"

    print(f"\n--- Train/Test split (80/20) ---")
    print(f"  Train: {len(idx_tr)}   Test: {len(idx_te)}")
    return X, y, groups, X_tr, X_te, y_tr, y_te, split_labels
