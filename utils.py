# =====================================================================
# utils.py — Shared utility functions
# =====================================================================

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from config import DATA_PATH_LOCAL, DATA_PATH_KAGGLE, OUTDIR


def resolve_data_path() -> str:
    """Find the dataset file in known locations."""
    for p in (DATA_PATH_LOCAL, DATA_PATH_KAGGLE, "./barış veri seti.xlsx"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Dataset not found in any known location.")


def make_outdir(path: str) -> None:
    """Create output directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def save_and_show(fig, outdir: str, basename: str) -> None:
    """Save figure as 300 DPI PNG and SVG, then display."""
    png = os.path.join(outdir, f"{basename}.png")
    svg = os.path.join(outdir, f"{basename}.svg")
    fig.savefig(png, dpi=300, bbox_inches="tight", format="png")
    fig.savefig(svg,           bbox_inches="tight", format="svg")
    plt.show()
    print(f"  Saved: {png}")
    print(f"  Saved: {svg}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return R², RMSE, MAE, and MAPE for a set of predictions."""
    r2   = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    eps  = 1e-8
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100.0)
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "MAPE": mape}


def print_metrics(label: str, m: dict) -> None:
    """Print a single metrics row to stdout."""
    print(f"  {label:38s}  R²={m['R2']:.4f}  RMSE={m['RMSE']:.4f}"
          f"  MAE={m['MAE']:.4f}  MAPE={m['MAPE']:.2f}%")
