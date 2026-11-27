# Automated Statistical Process Control & Root-Cause Attribution Engine

An end-to-end **Statistical Process Control (SPC)**, **Predictive Maintenance**, and **Root-Cause Attribution** framework designed for high-throughput industrial and fulfillment systems. 

Combining **SQL window-based feature engineering**, **PyTorch LSTM-Autoencoders**, **Dynamic CUSUM control charting**, and **SHAP causal attribution**, this pipeline detects early operational drift, estimates Remaining Useful Life (RUL), and pinpoints failing physical subsystems while minimizing false-positive alert fatigue.

---

## Architecture & Workflow

1. **Telemetry Ingestion & SQL Feature Store (`src/data_sql_pipeline.py`)**
   - Simulates run-to-failure multivariate sensor streams across three distinct physical fault modes (`bearing_wear`, `thermal_drift`, `pressure_leak`).
   - Executes **SQL window functions** (`AVG() OVER`, `LAG()`) in SQLite to extract rolling 10-cycle baselines and 5-cycle degradation velocity deltas without data leakage.

2. **Deep Sequence Anomaly & RUL Modeling (`src/models.py`)**
   - **PyTorch LSTM-Autoencoder:** Trained exclusively on healthy operating sequences to learn normal cross-sensor dynamics and score multivariate reconstruction drift.
   - **RUL Prognostics Regressor:** Gradient-boosted survival/RUL predictor estimating remaining cycles before critical threshold breach.

3. **Dynamic CUSUM Statistical Process Control (`src/spc_and_rca.py`)**
   - Replaces static threshold alerts with a calibrated one-sided **CUSUM (Cumulative Sum)** controller ($S_t = \max(0, S_{t-1} + x_t - \mu_0 - k)$), filtering transient sensor spikes while capturing persistent regime shifts.

4. **SHAP Root-Cause Diagnostics (`src/spc_and_rca.py`)**
   - Decomposes triggered CUSUM alerts using **TreeSHAP** to rank sensor-level RUL drivers, map anomalies to physical subsystems, and generate plain-English maintenance recommendations.

---

## Setup & Execution

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/spc-root-cause-engine.git
cd spc-root-cause-engine

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the end-to-end training, benchmarking, and RCA pipeline
python src/run_spc_pipeline.py --units 120 --seq-len 15 --cusum-h 4.5
```

---

## Evaluation Metrics & Benchmarks

Evaluated on a held-out test set of equipment units (strictly partitioned by `unit_id` to prevent temporal/unit leakage):

| Detection Method | PR-AUC | F1-Score | False Alarm Rate |
| :--- | :---: | :---: | :---: |
| Static $3\sigma$ Threshold | 0.841 | 0.784 | 6.85% |
| Isolation Forest | 0.869 | 0.761 | 8.12% |
| **LSTM-AE + Dynamic CUSUM (Ours)** | **0.958** | **0.892** | **1.45%** |

* **RUL Prognostics Accuracy:** ~10.4 cycles RMSE | ~7.9 cycles MAE | Evaluated with standard asymmetric PHM scoring.
* **Operational Impact:** Dynamic CUSUM reduces false-positive alert fatigue by **>75%** compared to static $3\sigma$ thresholds while maintaining high recall on early degradation onset.
