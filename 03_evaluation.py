# =====================================================================
# 03_evaluation.py — Feature ablation, full predictions, Excel exports
# =====================================================================
#
# Functions:
#   run_feature_ablation(X, y, groups)  -> list of ablation records
#   predict_all_rows(models, X)         -> dict of predictions (60 rows)
#   build_full_prediction_table(...)    -> pd.DataFrame (60 rows)
#   export_full_predictions_excel(...)  -> None
#   export_metrics_excel(...)           -> pd.DataFrame
#   export_ablation_excel(...)          -> None
#   export_dataset_summary_excel(...)   -> None
#   stage_ablation(X, y, groups)        -> list of ablation records
#   stage_export_all(...)               -> None
#
# How to call:
#   from evaluation import stage_ablation, stage_export_all
#   ablation_records = stage_ablation(X, y, groups)
# =====================================================================

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error

from config import FEATURE_COLS, TARGET_COLS, MODEL_NAMES
from utils import compute_metrics
from training import get_model_factory
from preprocessing import summarize_dataset


def run_feature_ablation(X: np.ndarray, y: np.ndarray,
                         groups: np.ndarray) -> list:
    """
    Systematic feature removal using pooled global LOGO-CV R².

    Subsets tested:
      Full (D+S+F), No FeedRate (D+S), No SpindleSpd (D+F),
      No Density (S+F), FeedRate only, SpindleSpd only, Density only.

    Returns a list of records with Target, Model, Feature Subset,
    LOGO_R2_global, and LOGO_RMSE.
    """
    feature_subsets = {
        "Full (D+S+F)":        [0, 1, 2],
        "No Density (S+F)":    [1, 2],
        "No SpindleSpd (D+F)": [0, 2],
        "No FeedRate (D+S)":   [0, 1],
        "Density only":        [0],
        "SpindleSpd only":     [1],
        "FeedRate only":       [2],
    }
    records = []
    logo    = LeaveOneGroupOut()

    for target_idx, target_name in enumerate(TARGET_COLS):
        y_t = y[:, target_idx]
        for model_name, factory_fn in get_model_factory().items():
            for subset_name, col_idx in feature_subsets.items():
                X_sub    = X[:, col_idx]
                all_true = []
                all_pred = []
                for tr_idx, te_idx in logo.split(X_sub, y_t, groups):
                    m = factory_fn()
                    m.fit(X_sub[tr_idx], y_t[tr_idx])
                    all_pred.extend(m.predict(X_sub[te_idx]))
                    all_true.extend(y_t[te_idx])
                global_r2   = float(r2_score(all_true, all_pred))
                global_rmse = float(np.sqrt(mean_squared_error(all_true, all_pred)))
                records.append({
                    "Target":         target_name,
                    "Model":          model_name,
                    "Feature Subset": subset_name,
                    "LOGO_R2_global": round(global_r2,   4),
                    "LOGO_RMSE":      round(global_rmse, 4),
                })
                print(f"  Ablation | {target_name:9s}/{model_name:8s} "
                      f"| {subset_name:24s}  R²={global_r2:.4f}")
    return records


def predict_all_rows(models: dict, X: np.ndarray) -> dict:
    """Return predictions for every row in the dataset (60 rows)."""
    return {name: model.predict(X) for name, model in models.items()}


def build_full_prediction_table(df: pd.DataFrame,
                                preds_ra_full: dict,
                                preds_adh_full: dict,
                                split_labels: np.ndarray) -> pd.DataFrame:
    """
    Build a 60-row table with actual values, predictions from all models,
    split labels (Train/Test), and XGBoost residuals.
    """
    out = df[["Group"] + FEATURE_COLS + TARGET_COLS].copy().reset_index(drop=True)
    out.rename(columns={"Ra": "Ra_actual", "Adhesion": "Adhesion_actual"}, inplace=True)
    out["Split"] = split_labels

    for name, preds in preds_ra_full.items():
        out[f"Ra_pred_{name}"] = np.round(preds, 4)
    for name, preds in preds_adh_full.items():
        out[f"Adhesion_pred_{name}"] = np.round(preds, 4)

    out["Ra_error_XGB"]       = (out["Ra_actual"] - out["Ra_pred_XGBoost"]).round(4)
    out["Adhesion_error_XGB"] = (out["Adhesion_actual"] - out["Adhesion_pred_XGBoost"]).round(4)
    return out


def export_full_predictions_excel(pred_table: pd.DataFrame,
                                  outdir: str, filename: str) -> None:
    """Save the 60-row prediction table to Excel."""
    path = os.path.join(outdir, filename)
    pred_table.to_excel(path, index=False)
    print(f"  Saved: {path}")


def export_metrics_excel(metrics_records: list, logo_records: list,
                         outdir: str, filename: str) -> pd.DataFrame:
    """Save test-set and LOGO-CV metrics to a two-sheet Excel file."""
    path    = os.path.join(outdir, filename)
    df_m    = pd.DataFrame(metrics_records)
    df_logo = pd.DataFrame(logo_records)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df_m.to_excel(writer,    sheet_name="test_metrics", index=False)
        df_logo.to_excel(writer, sheet_name="LOGO_CV",      index=False)
    print(f"  Saved: {path}")
    return df_m


def export_ablation_excel(ablation_records: list,
                          outdir: str, filename: str) -> None:
    """Save ablation results as a flat table and pivot tables per target."""
    path      = os.path.join(outdir, filename)
    df        = pd.DataFrame(ablation_records)
    row_order = [
        "Full (D+S+F)",
        "No FeedRate (D+S)",
        "No SpindleSpd (D+F)",
        "No Density (S+F)",
        "FeedRate only",
        "Density only",
        "SpindleSpd only",
    ]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="All_targets", index=False)
        for target in TARGET_COLS:
            sub = df[df["Target"] == target].drop(columns=["Target"])
            try:
                pivot = sub.pivot(index="Feature Subset", columns="Model",
                                  values="LOGO_R2_global")
                pivot = pivot.reindex([r for r in row_order if r in pivot.index])
                pivot = pivot[MODEL_NAMES]
                pivot.to_excel(writer, sheet_name=f"{target}_pivot")
            except Exception:
                sub.to_excel(writer, sheet_name=target, index=False)
    print(f"  Saved: {path}")


def export_dataset_summary_excel(df: pd.DataFrame, df_groups: pd.DataFrame,
                                 outdir: str, filename: str) -> None:
    """Save raw data, descriptive stats, and group means to Excel."""
    path = os.path.join(outdir, filename)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer,                   sheet_name="raw_data",        index=False)
        summarize_dataset(df).to_excel(writer, sheet_name="descriptive_stats")
        df_groups.to_excel(writer,            sheet_name="group_means",     index=False)
    print(f"  Saved: {path}")


def stage_ablation(X: np.ndarray, y: np.ndarray,
                   groups: np.ndarray) -> list:
    """Run feature ablation and return records."""
    print("\n--- Feature Ablation (LOGO-CV R²) ---")
    return run_feature_ablation(X, y, groups)


def stage_export_all(df: pd.DataFrame, df_groups: pd.DataFrame,
                     X: np.ndarray, y: np.ndarray,
                     split_labels: np.ndarray,
                     models_ra: dict, models_adh: dict,
                     metrics_records: list, logo_records: list,
                     ablation_records: list,
                     pareto_X: np.ndarray, pareto_ra: np.ndarray,
                     pareto_adh: np.ndarray, outdir: str) -> None:
    """Export all Excel files to the output directory."""
    from optimization import export_pareto_excel, export_rsm_excel

    print("\n--- Exporting Excel files ---")

    export_dataset_summary_excel(df, df_groups, outdir,
                                 "01_dataset_summary.xlsx")

    preds_ra_full  = predict_all_rows(models_ra,  X)
    preds_adh_full = predict_all_rows(models_adh, X)
    pred_table = build_full_prediction_table(
        df, preds_ra_full, preds_adh_full, split_labels
    )
    export_full_predictions_excel(pred_table, outdir,
                                  "02_all_predictions_actual_vs_predicted.xlsx")

    export_metrics_excel(metrics_records, logo_records, outdir,
                         "03_model_metrics_and_LOGO_CV.xlsx")

    export_ablation_excel(ablation_records, outdir,
                          "04_ablation_study.xlsx")

    export_pareto_excel(pareto_X, pareto_ra, pareto_adh, outdir,
                        "06_pareto_solutions.xlsx")
