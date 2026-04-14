# =====================================================================
# 04_interpretability.py — All visualization and plotting functions
# =====================================================================
#
# Functions:
#   plot_correlation_heatmap(df, outdir, basename)
#   plot_pred_vs_actual_grid(y_true, preds_dict, target_name, unit, outdir, basename)
#   plot_metrics_comparison(metrics_df, target_name, logo_df, outdir, basename)
#   plot_feature_importance_both(model_xgb, model_rf, feature_names,
#                                target_name, outdir, basename)
#   plot_shap_summary(model_pipeline, X_data, feature_names,
#                     target_name, outdir, basename)
#   plot_partial_dependence(model_pipeline, X_train, feature_names,
#                           target_name, outdir, basename)
#   plot_residuals(y_true, y_pred, target_name, outdir, basename)
#   plot_ablation_heatmap(ablation_records, target_name, outdir, basename)
#   stage_plots_predictions(y_te, preds_ra, preds_adh, outdir)
#   stage_plots_metrics(metrics_records, logo_records, outdir)
#   stage_plots_feature_importance(models_ra, models_adh, outdir)
#   stage_plots_shap(models_ra, models_adh, X, outdir)
#   stage_plots_pdp_residuals(models_ra, models_adh, X_tr, X_te, y_te, outdir)
#   stage_plots_ablation(ablation_records, outdir)
#
# How to call:
#   from interpretability import (stage_plots_predictions,
#       stage_plots_metrics, stage_plots_feature_importance,
#       stage_plots_shap, stage_plots_pdp_residuals,
#       stage_plots_ablation)
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

from config import (FEATURE_COLS, TARGET_COLS, FEATURE_UNITS,
                    BAR_COLORS, MODEL_NAMES)
from utils import save_and_show


def plot_correlation_heatmap(df: pd.DataFrame, outdir: str,
                             basename: str) -> None:
    """Pearson correlation heatmap for all five variables."""
    corr = df[FEATURE_COLS + TARGET_COLS].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
                square=True, cbar_kws={"shrink": 0.8}, ax=ax,
                annot_kws={"size": 12, "family": "serif"})
    ax.set_title("Pearson Correlation Matrix")
    fig.tight_layout()
    save_and_show(fig, outdir, basename)
    plt.close(fig)


def plot_pred_vs_actual_grid(y_true: np.ndarray, preds_dict: dict,
                              target_name: str, unit: str,
                              outdir: str, basename: str) -> None:
    """Four-panel predicted vs actual scatter for all models."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5),
                             sharex=True, sharey=True)
    for ax, (name, y_pred), color in zip(axes, preds_dict.items(), BAR_COLORS):
        r2 = r2_score(y_true, y_pred)
        ax.scatter(y_true, y_pred, s=60, alpha=0.85, edgecolor="k",
                   linewidth=0.5, color=color, label=f"R² = {r2:.4f}")
        lo = min(y_true.min(), y_pred.min()) * 0.96
        hi = max(y_true.max(), y_pred.max()) * 1.04
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, alpha=0.6)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Actual {target_name} ({unit})")
        if ax is axes[0]:
            ax.set_ylabel(f"Predicted {target_name} ({unit})")
        ax.set_title(name)
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Predicted vs Actual — {target_name} ({unit})",
                 y=1.02, fontsize=14)
    fig.tight_layout()
    save_and_show(fig, outdir, basename)
    plt.close(fig)


def plot_metrics_comparison(metrics_df: pd.DataFrame, target_name: str,
                             logo_df: pd.DataFrame,
                             outdir: str, basename: str) -> None:
    """Bar chart comparison of R², RMSE, MAE (test set) and LOGO-CV R²."""
    df_test = metrics_df[
        (metrics_df["Target"] == target_name) &
        (metrics_df["Split"]  == "Test")
    ].copy()
    df_logo = logo_df[logo_df["Target"] == target_name].copy()
    models  = df_test["Model"].tolist()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    metrics_to_plot = [
        ("R2",             "R² (Test set)"),
        ("RMSE",           "RMSE (Test set)"),
        ("MAE",            "MAE (Test set)"),
        ("LOGO_R2_global", "R² (LOGO-CV, global)"),
    ]
    for ax, (metric_key, metric_label), color in zip(
        axes, metrics_to_plot,
        ["#4472C4", "#ED7D31", "#70AD47", "#7B2D8B"]
    ):
        if metric_key == "LOGO_R2_global":
            vals = df_logo["LOGO_R2_global"].values
        else:
            vals = df_test[metric_key].values
        bars = ax.bar(models, vals, color=color, edgecolor="k", linewidth=0.6)
        ax.set_title(metric_label)
        ax.set_ylabel(metric_key.replace("LOGO_", "").replace("_mean", ""))
        ax.grid(True, alpha=0.3, axis="y")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.001,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    fig.suptitle(f"Model Performance Comparison — {target_name}", y=1.02)
    fig.tight_layout()
    save_and_show(fig, outdir, basename)
    plt.close(fig)


def plot_feature_importance_both(model_xgb: Pipeline, model_rf: Pipeline,
                                  feature_names: list, target_name: str,
                                  outdir: str, basename: str) -> None:
    """Side-by-side gain-based feature importance for XGBoost and RF."""
    fi_xgb = model_xgb.named_steps["model"].feature_importances_
    fi_rf  = model_rf.named_steps["model"].feature_importances_
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    colors = ["#4472C4", "#ED7D31", "#70AD47"]
    for ax, fi, title in zip(axes, [fi_xgb, fi_rf], ["XGBoost", "Random Forest"]):
        bars = ax.barh(feature_names, fi, color=colors,
                       edgecolor="k", linewidth=0.5)
        ax.set_xlabel("Feature Importance (Gain)")
        ax.set_title(f"{title} — {target_name}")
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis="x")
        for b, v in zip(bars, fi):
            ax.text(v + 0.005, b.get_y() + b.get_height() / 2,
                    f"{v:.3f}", va="center")
    fig.suptitle(f"Feature Importance — {target_name}", y=1.02)
    fig.tight_layout()
    save_and_show(fig, outdir, basename)
    plt.close(fig)


def plot_shap_summary(model_pipeline: Pipeline, X_data: np.ndarray,
                      feature_names: list, target_name: str,
                      outdir: str, basename: str) -> None:
    """SHAP beeswarm summary plot using a model-agnostic explainer."""
    background = shap.sample(X_data, min(len(X_data), 30), random_state=42)
    explainer  = shap.Explainer(model_pipeline.predict, background)
    shap_vals  = explainer(X_data)
    fig = plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_vals.values, X_data,
                      feature_names=feature_names,
                      show=False, plot_size=None)
    ax = plt.gca()
    ax.set_title(f"SHAP Summary — {target_name}", pad=8)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    save_and_show(fig, outdir, basename)
    plt.close(fig)


def plot_partial_dependence(model_pipeline: Pipeline, X_train: np.ndarray,
                             feature_names: list, target_name: str,
                             outdir: str, basename: str) -> None:
    """One-dimensional partial dependence plots for each feature."""
    fig, axes  = plt.subplots(1, 3, figsize=(16, 5))
    x_medians  = np.median(X_train, axis=0)
    colors     = ["#4472C4", "#ED7D31", "#70AD47"]

    all_y_pd = []
    grids    = []
    for i in range(len(feature_names)):
        grid = np.linspace(X_train[:, i].min(), X_train[:, i].max(), 100)
        Xs   = np.tile(x_medians, (len(grid), 1))
        Xs[:, i] = grid
        y_pd = model_pipeline.predict(Xs)
        grids.append(grid)
        all_y_pd.append(y_pd)

    global_min = min(y.min() for y in all_y_pd)
    global_max = max(y.max() for y in all_y_pd)
    margin     = (global_max - global_min) * 0.10
    y_lo = global_min - margin
    y_hi = global_max + margin

    for i, (name, color) in enumerate(zip(feature_names, colors)):
        axes[i].plot(grids[i], all_y_pd[i], color=color, lw=2.5)
        axes[i].fill_between(grids[i], y_lo, all_y_pd[i],
                             alpha=0.12, color=color)
        unit = FEATURE_UNITS.get(name, "")
        axes[i].set_xlabel(f"{name} ({unit})")
        axes[i].set_ylim(y_lo, y_hi)
        if i == 0:
            axes[i].set_ylabel(f"Predicted {target_name}")
        axes[i].set_title(f"PDP — {name}")
        axes[i].grid(True, alpha=0.3)

    fig.suptitle(f"Partial Dependence Plots — {target_name}", y=1.02)
    fig.tight_layout()
    save_and_show(fig, outdir, basename)
    plt.close(fig)


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                   target_name: str, outdir: str, basename: str) -> None:
    """Residuals vs predicted and residual histogram for XGBoost."""
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_pred, residuals, s=60, alpha=0.8,
                    color="#4472C4", edgecolor="k", linewidth=0.5)
    axes[0].axhline(0, color="red", linestyle="--", lw=1.5)
    axes[0].set_xlabel(f"Predicted {target_name}")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")
    axes[0].grid(True, alpha=0.3)
    axes[1].hist(residuals, bins=15, color="#4472C4",
                 edgecolor="k", alpha=0.85)
    axes[1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")
    axes[1].grid(True, alpha=0.3, axis="y")
    fig.suptitle(f"Residual Analysis — {target_name} (XGBoost)", y=1.02)
    fig.tight_layout()
    save_and_show(fig, outdir, basename)
    plt.close(fig)


def plot_ablation_heatmap(ablation_records: list, target_name: str,
                          outdir: str, basename: str) -> None:
    """Heatmap of LOGO-CV R² across feature subsets and models."""
    df = pd.DataFrame(ablation_records)
    df = df[df["Target"] == target_name].copy()
    pivot = df.pivot(index="Feature Subset", columns="Model",
                     values="LOGO_R2_global")
    row_order = [
        "Full (D+S+F)",
        "No FeedRate (D+S)", "No SpindleSpd (D+F)", "No Density (S+F)",
        "FeedRate only", "SpindleSpd only", "Density only",
    ]
    pivot = pivot.reindex([r for r in row_order if r in pivot.index])
    pivot = pivot[MODEL_NAMES]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGn",
                ax=ax, vmin=0, vmax=1,
                annot_kws={"size": 12, "family": "serif"},
                linewidths=0.5, linecolor="gray")
    ax.set_title(f"Feature Ablation — LOGO-CV R² — {target_name}")
    ax.set_xlabel("Model")
    ax.set_ylabel("Feature Subset")
    fig.tight_layout()
    save_and_show(fig, outdir, basename)
    plt.close(fig)


# ── Stage functions ───────────────────────────────────────────────────

def stage_plots_predictions(y_te: np.ndarray, preds_ra: dict,
                             preds_adh: dict, outdir: str) -> None:
    print("\n--- Predicted vs Actual plots ---")
    plot_pred_vs_actual_grid(y_te[:, 0], preds_ra,
                             "Ra", "µm", outdir, "01_pred_vs_actual_Ra")
    plot_pred_vs_actual_grid(y_te[:, 1], preds_adh,
                             "Adhesion", "N/mm", outdir,
                             "02_pred_vs_actual_Adhesion")


def stage_plots_metrics(metrics_records: list, logo_records: list,
                        outdir: str) -> pd.DataFrame:
    print("\n--- Model performance comparison charts ---")
    df_metrics = pd.DataFrame(metrics_records)
    df_logo    = pd.DataFrame(logo_records)
    plot_metrics_comparison(df_metrics, "Ra",       df_logo, outdir, "03_metrics_Ra")
    plot_metrics_comparison(df_metrics, "Adhesion", df_logo, outdir, "04_metrics_Adhesion")
    return df_metrics


def stage_plots_feature_importance(models_ra: dict, models_adh: dict,
                                   outdir: str) -> None:
    print("\n--- Feature importance (XGBoost + RF) ---")
    plot_feature_importance_both(models_ra["XGBoost"], models_ra["RF"],
                                 FEATURE_COLS, "Ra (µm)",
                                 outdir, "05_featimp_Ra")
    plot_feature_importance_both(models_adh["XGBoost"], models_adh["RF"],
                                 FEATURE_COLS, "Adhesion (N/mm)",
                                 outdir, "06_featimp_Adhesion")


def stage_plots_shap(models_ra: dict, models_adh: dict,
                     X: np.ndarray, outdir: str) -> None:
    print("\n--- SHAP summary (XGBoost, full dataset) ---")
    plot_shap_summary(models_ra["XGBoost"],  X, FEATURE_COLS,
                      "Ra (µm)",        outdir, "07_shap_Ra")
    plot_shap_summary(models_adh["XGBoost"], X, FEATURE_COLS,
                      "Adhesion (N/mm)", outdir, "08_shap_Adhesion")


def stage_plots_pdp_residuals(models_ra: dict, models_adh: dict,
                               X_tr: np.ndarray, X_te: np.ndarray,
                               y_te: np.ndarray, outdir: str) -> None:
    print("\n--- Partial Dependence + Residual plots (XGBoost) ---")
    plot_partial_dependence(models_ra["XGBoost"],  X_tr, FEATURE_COLS,
                            "Ra (µm)",        outdir, "09_pdp_Ra")
    plot_partial_dependence(models_adh["XGBoost"], X_tr, FEATURE_COLS,
                            "Adhesion (N/mm)", outdir, "10_pdp_Adhesion")
    plot_residuals(y_te[:, 0], models_ra["XGBoost"].predict(X_te),
                   "Ra (µm)",        outdir, "11_residuals_Ra")
    plot_residuals(y_te[:, 1], models_adh["XGBoost"].predict(X_te),
                   "Adhesion (N/mm)", outdir, "12_residuals_Adhesion")


def stage_plots_ablation(ablation_records: list, outdir: str) -> None:
    print("\n--- Ablation heatmaps ---")
    plot_ablation_heatmap(ablation_records, "Ra",
                          outdir, "13_ablation_Ra")
    plot_ablation_heatmap(ablation_records, "Adhesion",
                          outdir, "14_ablation_Adhesion")
