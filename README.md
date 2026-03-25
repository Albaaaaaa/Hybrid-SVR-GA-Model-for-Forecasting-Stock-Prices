# A Hybrid SVR-GA Model for Forecasting ANTM.JK Stock Prices

This repository contains a hybrid machine learning approach for forecasting the stock price of **PT Aneka Tambang Tbk (ANTM.JK)** using:

- **Support Vector Regression (SVR)** with RBF kernel
- **Genetic Algorithm (GA)** for SVR hyperparameter optimization

The project compares a baseline SVR model against an optimized SVR+GA model and reports prediction performance using RMSE, MAE, and MAPE.

## Project Objectives

- Build a forecasting model for ANTM.JK closing price using OHLC time-series data
- Optimize SVR hyperparameters (`C`, `epsilon`, `gamma`) with Genetic Algorithm
- Evaluate whether GA optimization improves forecasting performance over baseline SVR

## Dataset

- Source file: `data/Data.csv`
- Main columns used for modeling:
  - `Pembukaan` (Open)
  - `Tertinggi` (High)
  - `Terendah` (Low)
  - `Terakhir` (Close)
- Total records: **1201**
- Train/test split: **960 train (80%)** and **241 test (20%)**

## Methodology

### 1) Data Preprocessing

Implemented in `src/preprocessing.py`:

- Missing value checks and cleaning on OHLC columns
- Date transformation and sorting by time
- Numeric transformation for OHLC, volume, and percentage change (if available)
- Time-series lag feature creation:
  - Features `X`: `Open(t-1)`, `High(t-1)`, `Low(t-1)`, `Close(t-1)`
  - Target `y`: `Close(t)`
- Normalization using `MinMaxScaler`

All intermediate artifacts are saved in the `output/` folder (raw, lag, scaled, and summary files).

### 2) Baseline SVR

Implemented in `src/svr_model.py` and tested through `src/uji_pipeline_svr.py`.

- Model: `SVR(kernel="rbf")`
- Hyperparameters selected from staged parameter tests:
  - Iterations: **1000**
  - `C`: **400**
  - `epsilon`: **0.0001**
  - `gamma`: **0.001**

Saved in: `output/summary_best_params.csv`

### 3) GA-Based Hyperparameter Optimization

Implemented in `src/ga_optimization.py` and executed via `src/uji_pipeline_ga.py`.

- Optimized SVR parameters: `C`, `epsilon`, `gamma`
- Search bounds:
  - `C`: [50, 600]
  - `epsilon`: [0.00001, 1.5]
  - `gamma`: [0.000001, 1.5]
- Best GA configuration:
  - Population size: **50**
  - Generations: **30**
  - Crossover rate: **0.8**
  - Mutation rate: **0.1**
  - Selection rate: **0.5**
- Best optimized SVR parameters:
  - `C`: **445.322767**
  - `epsilon`: **0.007791**
  - `gamma`: **0.003756**

Saved in: `output/summary_best_params_ga.csv`

### 4) Final Comparison

Final evaluation script: `src/main.py`  
Comparison output: `output/perbandingan_svr_ga.csv`

## Results

Performance on real scale:

| Model | RMSE | MAE | MAPE |
|---|---:|---:|---:|
| SVR Best Params | 85.4761 | 59.0209 | 2.6196% |
| SVR + GA Best Params | 75.9704 | 52.4151 | 2.4191% |

### Improvement from SVR to SVR+GA

- RMSE improvement: **11.12%**
- MAE improvement: **11.19%**
- MAPE improvement: **7.65%**

The hybrid **SVR+GA model** provides consistently better forecasting accuracy than the baseline SVR.

## Repository Structure

```text
.
├── data/
│   └── Data.csv
├── src/
│   ├── preprocessing.py
│   ├── svr_model.py
│   ├── ga_optimization.py
│   ├── uji_pipeline_svr.py
│   ├── uji_pipeline_ga.py
│   └── main.py
└── output/
    ├── summary_best_params.csv
    ├── summary_best_params_ga.csv
    ├── perbandingan_svr_ga.csv
    └── (other preprocessing and experiment outputs)
```

## Requirements

Use Python 3.9+ and install:

- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`

Example:

```bash
pip install numpy pandas matplotlib scikit-learn
```

## How to Run

From the project root:

1. Run baseline SVR parameter pipeline:

```bash
python src/uji_pipeline_svr.py
```

2. Run GA optimization pipeline:

```bash
python src/uji_pipeline_ga.py
```

3. Run final model comparison and export outputs:

```bash
python src/main.py
```

## Output Files (Key)

- `output/summary_best_params.csv`: best baseline SVR parameters
- `output/summary_best_params_ga.csv`: best GA and optimized SVR parameters
- `output/perbandingan_svr_ga.csv`: final metric comparison
- `output/hasil_data_uji_svr_best.csv`: actual vs predicted (SVR baseline)
- `output/hasil_data_uji_ga_best.csv`: actual vs predicted (SVR+GA)

## Conclusion

This project demonstrates that combining **SVR** with **Genetic Algorithm** hyperparameter optimization improves ANTM.JK stock price forecasting performance compared to using SVR parameter tuning alone.
