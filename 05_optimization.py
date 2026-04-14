# =====================================================================
# 05_optimization.py — RSM fitting, NSGA-II, and optimization exports
# =====================================================================
#
# Functions:
#   fit_rsm(X, y)                          -> sklearn Pipeline
#   rsm_equation_string(rsm, feature_names) -> str
#   MDFProblem (class)                     — pymoo Problem definition
#   run_nsga2(rsm_ra, rsm_adh, xl, xu,
#             pop_size, n_gen)             -> (pareto_X, pareto_ra, pareto_adh)
#   export_pareto_excel(...)               -> None
#   export_rsm_excel(...)                  -> None
#   stage_rsm_nsga2(df, df_groups, outdir) -> (pareto_X, pareto_ra,
#                                              pareto_adh, rsm_ra, rsm_adh)
#
# How to call:
#   from optimization import stage_rsm_nsga2
#   pareto_X, pareto_ra, pareto_adh, rsm_ra, rsm_adh = \
#       stage_rsm_nsga2(df, df_groups, outdir)
# =====================================================================

import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from config import FEATURE_COLS, RANDOM_STATE
from interpretability import plot_pareto_front


def fit_rsm(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """
    Fit a second-degree polynomial (RSM) with standardized inputs.
    Pipeline: StandardScaler -> PolynomialFeatures(degree=2) -> LinearRegression
    """
    rsm = Pipeline([
        ("scaler", StandardScaler()),
        ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
        ("reg",    LinearRegression()),
    ])
    rsm.fit(X, y)
    return rsm


def rsm_equation_string(rsm: Pipeline, feature_names: list) -> str:
    """Return the RSM equation as a human-readable string."""
    poly  = rsm.named_steps["poly"]
    reg   = rsm.named_steps["reg"]
    names = poly.get_feature_names_out(feature_names)
    terms = [f"{reg.intercept_:.4f}"]
    for c, n in zip(reg.coef_, names):
        sign = "+" if c >= 0 else "-"
        terms.append(f" {sign} {abs(c):.4f}*{n}")
    return "".join(terms)


class MDFProblem(Problem):
    """
    pymoo Problem definition for two-objective MDF optimization.
    Objective 1: minimize Ra  (RSM surrogate)
    Objective 2: maximize Adhesion (passed as -Adhesion to pymoo)
    """

    def __init__(self, rsm_ra: Pipeline, rsm_adh: Pipeline,
                 xl: np.ndarray, xu: np.ndarray):
        super().__init__(n_var=3, n_obj=2, n_constr=0, xl=xl, xu=xu)
        self.rsm_ra  = rsm_ra
        self.rsm_adh = rsm_adh

    def _evaluate(self, x, out, *args, **kwargs):
        ra  = self.rsm_ra.predict(x)
        adh = self.rsm_adh.predict(x)
        out["F"] = np.column_stack([ra, -adh])


def run_nsga2(rsm_ra: Pipeline, rsm_adh: Pipeline,
              xl: np.ndarray, xu: np.ndarray,
              pop_size: int = 100, n_gen: int = 300) -> tuple:
    """
    Run NSGA-II on the RSM surrogate functions.

    Because Ra and Adhesion are nearly perfectly negatively correlated
    (r = -0.992), both objectives reach their optimum at the same
    parameter combination, so the Pareto front collapses to a single point.

    Returns (pareto_X, pareto_ra, pareto_adh).
    """
    problem     = MDFProblem(rsm_ra, rsm_adh, xl, xu)
    algorithm   = NSGA2(pop_size=pop_size, eliminate_duplicates=True)
    termination = get_termination("n_gen", n_gen)
    res = minimize(problem, algorithm, termination,
                   seed=RANDOM_STATE, verbose=False)
    pareto_X   = res.X
    pareto_ra  = res.F[:, 0]
    pareto_adh = -res.F[:, 1]
    return pareto_X, pareto_ra, pareto_adh


def export_pareto_excel(pareto_X: np.ndarray, pareto_ra: np.ndarray,
                        pareto_adh: np.ndarray, outdir: str,
                        filename: str) -> None:
    """Save the Pareto-optimal solutions to Excel."""
    path = os.path.join(outdir, filename)
    df = pd.DataFrame({
        "Density (g/cm3)":           np.round(pareto_X[:, 0], 4),
        "Spindle Speed (rpm)":       np.round(pareto_X[:, 1], 0).astype(int),
        "Feed Rate (m/min)":         np.round(pareto_X[:, 2], 2),
        "Predicted Ra (um)":         np.round(pareto_ra,  4),
        "Predicted Adhesion (N/mm)": np.round(pareto_adh, 4),
    })
    df = df.drop_duplicates(
        subset=["Predicted Ra (um)", "Predicted Adhesion (N/mm)"]
    )
    df = df.sort_values("Predicted Ra (um)").reset_index(drop=True)
    df.index += 1
    df.to_excel(path)
    print(f"  Saved: {path}")


def export_rsm_excel(rsm_ra: Pipeline, rsm_adh: Pipeline,
                     X: np.ndarray, y_ra: np.ndarray, y_adh: np.ndarray,
                     outdir: str, filename: str) -> None:
    """Save RSM equations and fit quality to Excel."""
    path = os.path.join(outdir, filename)
    r2_ra  = r2_score(y_ra,  rsm_ra.predict(X))
    r2_adh = r2_score(y_adh, rsm_adh.predict(X))
    records = [
        {"Target": "Ra",       "R2_fit": round(r2_ra,  4),
         "Equation": rsm_equation_string(rsm_ra,  FEATURE_COLS)},
        {"Target": "Adhesion", "R2_fit": round(r2_adh, 4),
         "Equation": rsm_equation_string(rsm_adh, FEATURE_COLS)},
    ]
    pd.DataFrame(records).to_excel(path, index=False)
    print(f"  Saved: {path}")


def stage_rsm_nsga2(df: pd.DataFrame, df_groups: pd.DataFrame,
                    outdir: str) -> tuple:
    """
    Fit RSM surrogates to the full dataset, run NSGA-II, and plot the
    Pareto front.

    Returns (pareto_X, pareto_ra, pareto_adh, rsm_ra, rsm_adh).
    """
    print("\n--- RSM fitting (degree-2 polynomial) ---")
    X     = df[FEATURE_COLS].values.astype(float)
    y_ra  = df["Ra"].values.astype(float)
    y_adh = df["Adhesion"].values.astype(float)

    rsm_ra  = fit_rsm(X, y_ra)
    rsm_adh = fit_rsm(X, y_adh)

    r2_ra  = r2_score(y_ra,  rsm_ra.predict(X))
    r2_adh = r2_score(y_adh, rsm_adh.predict(X))
    print(f"  RSM Ra       R² = {r2_ra:.4f}")
    print(f"  RSM Adhesion R² = {r2_adh:.4f}")
    print("  Ra       =", rsm_equation_string(rsm_ra,  FEATURE_COLS))
    print("  Adhesion =", rsm_equation_string(rsm_adh, FEATURE_COLS))

    xl = np.array([df["Density"].min(),
                   df["SpindleSpeed"].min(),
                   df["FeedRate"].min()])
    xu = np.array([df["Density"].max(),
                   df["SpindleSpeed"].max(),
                   df["FeedRate"].max()])

    print("\n--- NSGA-II on RSM ---")
    pareto_X, pareto_ra, pareto_adh = run_nsga2(rsm_ra, rsm_adh, xl, xu)

    unique_count = len(np.unique(
        np.round(np.column_stack([pareto_ra, pareto_adh]), 4), axis=0
    ))
    print(f"  Pareto front: {len(pareto_X)} solutions, "
          f"{unique_count} unique objective combinations")
    print("  Note: Ra-Adhesion r = -0.992. Both objectives optimised "
          "simultaneously -> single global optimum.")

    plot_pareto_front(pareto_ra, pareto_adh,
                      df_groups["Ra_mean"].values,
                      df_groups["Adhesion_mean"].values,
                      outdir, "15_pareto_front")

    export_rsm_excel(rsm_ra, rsm_adh, X, y_ra, y_adh,
                     outdir, "05_rsm_equations.xlsx")

    return pareto_X, pareto_ra, pareto_adh, rsm_ra, rsm_adh
