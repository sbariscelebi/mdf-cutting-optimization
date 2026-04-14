# =====================================================================
# config.py — Global settings, paths, and constants
# =====================================================================

import os
import numpy as np
import matplotlib
import seaborn as sns

# ── Random seed ───────────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ── Data paths ────────────────────────────────────────────────────────
DATA_PATH_LOCAL  = "./barış veri seti.xlsx"
DATA_PATH_KAGGLE = "/kaggle/input/mdf-dataset/barış veri seti.xlsx"

# ── Output directory ──────────────────────────────────────────────────
OUTDIR = "./outputs_v2"

# ── Column names ──────────────────────────────────────────────────────
FEATURE_COLS = ["Density", "SpindleSpeed", "FeedRate"]
TARGET_COLS  = ["Ra", "Adhesion"]

FEATURE_UNITS = {
    "Density":      "g/cm³",
    "SpindleSpeed": "rpm",
    "FeedRate":     "m/min",
}

# ── Plot colors and model order ───────────────────────────────────────
BAR_COLORS  = ["#4472C4", "#ED7D31", "#70AD47", "#C00000"]
MODEL_NAMES = ["ANN", "RF", "SVR", "XGBoost"]

# ── Typography — Times New Roman 12 pt throughout all figures ─────────
matplotlib.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif"],
    "font.size":        12,
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
    "axes.labelsize":   12,
    "xtick.labelsize":  11,
    "ytick.labelsize":  11,
    "legend.fontsize":  11,
    "figure.dpi":       150,
    "svg.fonttype":     "none",
})
sns.set_style("whitegrid", {"font.family": "serif"})
