# =====================================================================
# main.py — Pipeline orchestrator
# =====================================================================
#
# Run the full MDF cutting parameter optimization pipeline:
#
#   Step 1  (01_preprocessing.py)   Load data, build group table,
#                                   prepare feature/target arrays.
#   Step 2  (02_training.py)        Train ANN, RF, SVR, XGBoost.
#                                   Evaluate on 80/20 test split.
#   Step 3  (02_training.py)        LOGO-CV validation (pooled global R²).
#   Step 4  (03_evaluation.py)      Feature ablation study.
#   Step 5  (04_interpretability.py) All plots: predicted vs actual,
#                                   metrics, feature importance,
#                                   SHAP, PDP, residuals, ablation.
#   Step 6  (05_optimization.py)    RSM fitting + NSGA-II optimization.
#   Step 7  (03_evaluation.py)      Export all Excel outputs.
#
# How to run:
#   python main.py
#
# Requirements:
#   pip install -r requirements.txt
#
# Dataset:
#   Place "barış veri seti.xlsx" in the same directory as main.py.
# =====================================================================

import warnings
warnings.filterwarnings("ignore")

from config import OUTDIR
from utils import make_outdir

from preprocessing import stage_load_and_summary, stage_prepare_arrays
from training import stage_train_and_metrics, stage_logo_cv
from evaluation import stage_ablation, stage_export_all
from interpretability import (
    plot_correlation_heatmap,
    stage_plots_predictions,
    stage_plots_metrics,
    stage_plots_feature_importance,
    stage_plots_shap,
    stage_plots_pdp_residuals,
    stage_plots_ablation,
)
from optimization import stage_rsm_nsga2


def main():
    make_outdir(OUTDIR)

    # Step 1 — Load data
    df, df_groups = stage_load_and_summary()

    # Step 1b — Prepare arrays
    X, y, groups, X_tr, X_te, y_tr, y_te, split_labels = \
        stage_prepare_arrays(df)

    # Correlation heatmap
    print("\n--- Correlation heatmap ---")
    plot_correlation_heatmap(df, OUTDIR, "00_correlation_heatmap")

    # Step 2 — Train models and compute test-set metrics
    models_ra, models_adh, preds_ra_test, preds_adh_test, metrics_records = \
        stage_train_and_metrics(X_tr, X_te, y_tr, y_te)

    # Step 3 — LOGO-CV validation
    logo_records = stage_logo_cv(X, y, groups)

    # Step 4 — Feature ablation
    ablation_records = stage_ablation(X, y, groups)

    # Step 5 — Plots
    stage_plots_predictions(y_te, preds_ra_test, preds_adh_test, OUTDIR)
    stage_plots_metrics(metrics_records, logo_records, OUTDIR)
    stage_plots_feature_importance(models_ra, models_adh, OUTDIR)
    stage_plots_shap(models_ra, models_adh, X, OUTDIR)
    stage_plots_pdp_residuals(models_ra, models_adh, X_tr, X_te, y_te, OUTDIR)
    stage_plots_ablation(ablation_records, OUTDIR)

    # Step 6 — RSM + NSGA-II
    pareto_X, pareto_ra, pareto_adh, rsm_ra, rsm_adh = \
        stage_rsm_nsga2(df, df_groups, OUTDIR)

    # Step 7 — Export all Excel files
    stage_export_all(
        df, df_groups, X, y, split_labels,
        models_ra, models_adh,
        metrics_records, logo_records, ablation_records,
        pareto_X, pareto_ra, pareto_adh, OUTDIR,
    )

    print(f"\nPipeline completed. All outputs saved to: {OUTDIR}/")


if __name__ == "__main__":
    main()
