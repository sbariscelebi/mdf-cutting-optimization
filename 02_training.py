# =====================================================================
# 02_training.py — Model factories, training, and LOGO-CV validation
# =====================================================================
#
# Functions:
#   make_ann()                          -> sklearn Pipeline
#   make_rf()                           -> sklearn Pipeline
#   make_svr()                          -> sklearn Pipeline
#   make_xgb()                          -> sklearn Pipeline
#   get_model_factory()                 -> dict of factory functions
#   train_single_model(factory_fn, X_train, y_train) -> fitted Pipeline
#   train_all_models(X_train, y_train)  -> dict of fitted Pipelines
#   logo_crossval_single(factory_fn, X, y, groups)
#                                       -> (r2, rmse, mae, group_errs)
#   logo_crossval_all(X, y, groups)     -> list of metric records
#   stage_train_and_metrics(X_tr, X_te, y_tr, y_te)
#                                       -> (models_ra, models_adh,
#                                           preds_ra_test, preds_adh_test,
#                                           metrics_records)
#   stage_logo_cv(X, y, groups)         -> list of LOGO records
#
# How to call:
#   from training import stage_train_and_metrics, stage_logo_cv
#   models_ra, models_adh, preds_ra_test, preds_adh_test, metrics_records \
#       = stage_train_and_metrics(X_tr, X_te, y_tr, y_te)
#   logo_records = stage_logo_cv(X, y, groups)
# =====================================================================

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from xgboost import XGBRegressor

from config import RANDOM_STATE, TARGET_COLS
from utils import compute_metrics, print_metrics


def make_ann() -> Pipeline:
    """Multilayer Perceptron with two hidden layers and early stopping."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=5000,
            learning_rate_init=0.005,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=RANDOM_STATE,
        )),
    ])


def make_rf() -> Pipeline:
    """Random Forest with 500 trees and minimum leaf size of 2."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def make_svr() -> Pipeline:
    """Support Vector Regression with RBF kernel."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.01)),
    ])


def make_xgb() -> Pipeline:
    """XGBoost with L1/L2 regularization and constrained depth."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            objective="reg:squarederror",
            n_jobs=-1,
            verbosity=0,
        )),
    ])


def get_model_factory() -> dict:
    """Return a dictionary mapping model names to their factory functions."""
    return {"ANN": make_ann, "RF": make_rf, "SVR": make_svr, "XGBoost": make_xgb}


def train_single_model(factory_fn, X_train: np.ndarray,
                       y_train: np.ndarray) -> Pipeline:
    """Instantiate and fit a single model pipeline."""
    model = factory_fn()
    model.fit(X_train, y_train)
    return model


def train_all_models(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Train all four models and return a dict of fitted pipelines."""
    factories = get_model_factory()
    return {name: train_single_model(fn, X_train, y_train)
            for name, fn in factories.items()}


def logo_crossval_single(factory_fn, X: np.ndarray, y: np.ndarray,
                         groups: np.ndarray) -> tuple:
    """
    Leave-One-Group-Out CV over 12 experimental conditions.
    Each fold removes all 5 replicates of one condition from training.

    IMPORTANT — why pooled global R²:
      Within each group, 5 replicates share almost identical parameter
      values, so within-group variance is near-zero (~0.003-0.010).
      Per-fold R² has a near-zero SS_tot denominator, producing extreme
      negative values for any non-perfect prediction.
      The correct approach pools all 60 hold-out predictions across folds
      and computes R² against the full y range.

    Returns (global_R2, global_RMSE, global_MAE, per_group_errors_dict).
    """
    logo      = LeaveOneGroupOut()
    model     = factory_fn()
    all_true  = []
    all_pred  = []
    group_err = {}

    for tr_idx, te_idx in logo.split(X, y, groups):
        model.fit(X[tr_idx], y[tr_idx])
        preds = model.predict(X[te_idx])
        all_true.extend(y[te_idx])
        all_pred.extend(preds)
        g   = int(groups[te_idx[0]])
        mae = float(np.mean(np.abs(y[te_idx] - preds)))
        group_err[g] = {
            "y_true": float(np.mean(y[te_idx])),
            "y_pred": float(np.mean(preds)),
            "MAE":    round(mae, 4),
        }

    all_true    = np.array(all_true)
    all_pred    = np.array(all_pred)
    global_r2   = float(r2_score(all_true, all_pred))
    global_rmse = float(np.sqrt(mean_squared_error(all_true, all_pred)))
    global_mae  = float(mean_absolute_error(all_true, all_pred))
    return global_r2, global_rmse, global_mae, group_err


def logo_crossval_all(X: np.ndarray, y: np.ndarray,
                      groups: np.ndarray) -> list:
    """Run LOGO-CV for all 4 models across both targets."""
    records = []
    for target_idx, target_name in enumerate(TARGET_COLS):
        for name, fn in get_model_factory().items():
            r2, rmse, mae, _ = logo_crossval_single(
                fn, X, y[:, target_idx], groups
            )
            print(f"  {target_name:9s}/{name:8s}  "
                  f"LOGO R²={r2:.4f}  RMSE={rmse:.4f}  MAE={mae:.4f}")
            records.append({
                "Target":         target_name,
                "Model":          name,
                "LOGO_R2_global": round(r2,   4),
                "LOGO_RMSE":      round(rmse, 4),
                "LOGO_MAE":       round(mae,  4),
            })
    return records


def stage_train_and_metrics(X_tr: np.ndarray, X_te: np.ndarray,
                             y_tr: np.ndarray,
                             y_te: np.ndarray) -> tuple:
    """
    Train all four models on the 80% split, evaluate on the 20% test set.

    Returns:
        models_ra       — dict of fitted pipelines for Ra
        models_adh      — dict of fitted pipelines for Adhesion
        preds_ra_test   — dict of test-set Ra predictions
        preds_adh_test  — dict of test-set Adhesion predictions
        metrics_records — list of train/test metric dicts
    """
    print("\n--- Training 4 models per target ---")
    models_ra  = train_all_models(X_tr, y_tr[:, 0])
    models_adh = train_all_models(X_tr, y_tr[:, 1])

    preds_ra_test  = {n: m.predict(X_te) for n, m in models_ra.items()}
    preds_adh_test = {n: m.predict(X_te) for n, m in models_adh.items()}

    metrics_records = []
    for name in models_ra:
        m_tr = compute_metrics(y_tr[:, 0], models_ra[name].predict(X_tr))
        m_te = compute_metrics(y_te[:, 0], preds_ra_test[name])
        metrics_records.append({"Target": "Ra", "Model": name, "Split": "Train", **m_tr})
        metrics_records.append({"Target": "Ra", "Model": name, "Split": "Test",  **m_te})
        print_metrics(f"Ra/{name} Train", m_tr)
        print_metrics(f"Ra/{name} Test ", m_te)

    for name in models_adh:
        m_tr = compute_metrics(y_tr[:, 1], models_adh[name].predict(X_tr))
        m_te = compute_metrics(y_te[:, 1], preds_adh_test[name])
        metrics_records.append({"Target": "Adhesion", "Model": name, "Split": "Train", **m_tr})
        metrics_records.append({"Target": "Adhesion", "Model": name, "Split": "Test",  **m_te})
        print_metrics(f"Adh/{name} Train", m_tr)
        print_metrics(f"Adh/{name} Test ", m_te)

    return models_ra, models_adh, preds_ra_test, preds_adh_test, metrics_records


def stage_logo_cv(X: np.ndarray, y: np.ndarray,
                  groups: np.ndarray) -> list:
    """Run LOGO-CV for all models and return metric records."""
    print("\n--- LOGO-CV (Leave-One-Group-Out, 12-fold) ---")
    return logo_crossval_all(X, y, groups)
