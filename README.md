# MDF Cutting Parameter Optimization — ML Pipeline

Machine learning framework for predicting and optimizing MDF circular-saw cutting parameters.
Targets: surface roughness (Ra, µm) and edge banding adhesion strength (N/mm).

## Project Structure

```
mdf_pipeline/
├── main.py               # Pipeline orchestrator — run this
├── config.py             # Global settings, paths, column names
├── utils.py              # Shared utilities (metrics, file saving)
├── 01_preprocessing.py   # Data loading and array preparation
├── 02_training.py        # Model factories, training, LOGO-CV
├── 03_evaluation.py      # Feature ablation and Excel exports
├── 04_interpretability.py # All plots (SHAP, PDP, residuals, etc.)
├── 05_optimization.py    # RSM fitting and NSGA-II optimization
├── requirements.txt      # Python dependencies
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Place the dataset file `barış veri seti.xlsx` in the same directory as `main.py`.

## Run

```bash
python main.py
```

All outputs (PNG figures, SVG figures, Excel files) are saved to `./outputs_v2/`.

## Pipeline Steps

| Step | Module | Description |
|------|--------|-------------|
| 1 | `01_preprocessing.py` | Load Excel dataset, build group table (12 groups), prepare 80/20 train/test arrays |
| 2 | `02_training.py` | Train ANN, RF, SVR, XGBoost (all with StandardScaler pipeline) |
| 3 | `02_training.py` | LOGO-CV validation with pooled global R² |
| 4 | `03_evaluation.py` | Feature ablation across 7 input subsets |
| 5 | `04_interpretability.py` | Correlation heatmap, predicted vs actual, feature importance, SHAP, PDP, residuals, ablation heatmaps |
| 6 | `05_optimization.py` | RSM (degree-2 polynomial) fitting + NSGA-II multi-objective optimization |
| 7 | `03_evaluation.py` | Export 6 Excel files with all results |

## Validation Note

Standard 80/20 random splits are reported but **not** used as the primary benchmark.
Within-group variance is near-zero (~0.003–0.010), so random splitting leaks replicate data
and inflates R² values. All primary results use **pooled global LOGO-CV R²**.

## Dataset

- Design: 2×2×3 full-factorial
- Factors: Density (0.65, 0.72 g/cm³), SpindleSpeed (3000, 4500 rpm), FeedRate (6, 9, 12 m/min)
- Groups: 12 unique combinations × 5 replicates = 60 observations
- Source: Kılınç (2025), DOI: 10.33725/mamad.1795653

## Key Results

| Model | LOGO R² Ra | LOGO R² Adhesion |
|-------|-----------|-----------------|
| XGBoost | 0.9578 | 0.9092 |
| SVR | 0.7297 | 0.7184 |
| RF | 0.6968 | 0.5261 |
| ANN | 0.6406 | 0.5016 |

Global optimum (NSGA-II): Density=0.72 g/cm³, SpindleSpeed=4500 rpm, FeedRate=6 m/min
→ Predicted Ra=4.141 µm, Adhesion=5.714 N/mm
