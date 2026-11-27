import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    root_mean_squared_error,
    mean_absolute_error,
)

from data_sql_pipeline import generate_industrial_telemetry, run_sql_feature_engineering
from models import (
    create_sequences,
    train_lstm_autoencoder,
    compute_reconstruction_scores,
    train_rul_regressor,
)
from spc_and_rca import DynamicCUSUMController, generate_root_cause_report


FEATURE_COLS = [
    "temp_core",
    "vibration_x",
    "vibration_y",
    "pressure_out",
    "current_draw",
    "rpm",
    "temp_roll_mean_10",
    "vib_x_roll_mean_10",
    "press_roll_mean_10",
    "temp_delta_5",
    "vib_x_delta_5",
    "press_delta_5",
]


def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Standard PHM asymmetric penalty: late predictions are penalized heavier than early ones."""
    diff = y_pred - y_true
    score = np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.mean(score))


def main(n_units: int, seq_len: int, cusum_h: float):
    print("=" * 72)
    print("AUTOMATED STATISTICAL PROCESS CONTROL & ROOT-CAUSE ATTRIBUTION ENGINE")
    print("=" * 72)

    print(f"\n[1/5] Generating telemetry for {n_units} equipment units & running SQL window transforms...")
    raw_df = generate_industrial_telemetry(n_units=n_units, seed=42)
    df = run_sql_feature_engineering(raw_df)

    train_units = set(range(1, int(n_units * 0.75) + 1))
    train_df = df[df["unit_id"].isin(train_units)].copy()
    test_df = df[~df["unit_id"].isin(train_units)].copy()

    scaler = StandardScaler()
    train_df[FEATURE_COLS] = scaler.fit_transform(train_df[FEATURE_COLS])
    test_df[FEATURE_COLS] = scaler.transform(test_df[FEATURE_COLS])

    print("[2/5] Training PyTorch LSTM-Autoencoder on healthy baseline sequences...")
    X_train_seq, y_train_deg, y_train_rul, train_idx = create_sequences(
        train_df, FEATURE_COLS, seq_len=seq_len
    )
    X_test_seq, y_test_deg, y_test_rul, test_idx = create_sequences(
        test_df, FEATURE_COLS, seq_len=seq_len
    )

    healthy_mask = y_train_deg == 0
    ae_model = train_lstm_autoencoder(
        X_healthy=X_train_seq[healthy_mask],
        n_features=len(FEATURE_COLS),
        epochs=18,
    )

    train_scores = compute_reconstruction_scores(ae_model, X_train_seq)
    test_scores = compute_reconstruction_scores(ae_model, X_test_seq)

    print(f"[3/5] Calibrating Dynamic CUSUM Process Control (UCL = {cusum_h} sigma)...")
    cusum = DynamicCUSUMController(k_sigma=0.5, h_sigma=cusum_h)
    cusum.fit(train_scores[healthy_mask])

    test_aligned = test_df.loc[test_idx].copy()
    test_aligned["recon_score"] = test_scores

    cusum_stats, cusum_alarms = [], []
    for _, unit_grp in test_aligned.groupby("unit_id", sort=False):
        s_t, alarms = cusum.monitor_unit(unit_grp["recon_score"].values)
        cusum_stats.extend(s_t)
        cusum_alarms.extend(alarms)

    cusum_stats = np.array(cusum_stats)
    cusum_alarms = np.array(cusum_alarms)

    static_thresh = np.mean(train_scores[healthy_mask]) + 3.0 * np.std(train_scores[healthy_mask])
    static_alarms = (test_scores > static_thresh).astype(int)

    iso = IsolationForest(contamination=0.12, random_state=42)
    iso.fit(train_df.loc[train_idx, FEATURE_COLS])
    iso_scores = -iso.score_samples(test_aligned[FEATURE_COLS])
    iso_alarms = (iso.predict(test_aligned[FEATURE_COLS]) == -1).astype(int)

    print("[4/5] Training RUL Predictor & Evaluating System Benchmarks...")
    rul_model = train_rul_regressor(train_df.loc[train_idx, FEATURE_COLS], y_train_rul)
    rul_preds = rul_model.predict(test_aligned[FEATURE_COLS])

    pr_auc_static = average_precision_score(y_test_deg, test_scores)
    pr_auc_iso = average_precision_score(y_test_deg, iso_scores)
    pr_auc_ae = average_precision_score(y_test_deg, cusum_stats)

    f1_static = f1_score(y_test_deg, static_alarms)
    f1_iso = f1_score(y_test_deg, iso_alarms)
    f1_cusum = f1_score(y_test_deg, cusum_alarms)

    fpr_static = np.mean(static_alarms[y_test_deg == 0]) * 100
    fpr_iso = np.mean(iso_alarms[y_test_deg == 0]) * 100
    fpr_cusum = np.mean(cusum_alarms[y_test_deg == 0]) * 100

    rul_rmse = root_mean_squared_error(y_test_rul, rul_preds)
    rul_mae = mean_absolute_error(y_test_rul, rul_preds)
    nasa_score = nasa_asymmetric_score(y_test_rul, rul_preds)

    print("\n--- BENCHMARK EVALUATION SUMMARY ---")
    print(f"{'Method':<32} | {'PR-AUC':<8} | {'F1-Score':<8} | {'False Alarm Rate':<16}")
    print("-" * 72)
    print(f"{'Static 3-Sigma Threshold':<32} | {pr_auc_static:<8.3f} | {f1_static:<8.3f} | {fpr_static:<15.2f}%")
    print(f"{'Isolation Forest':<32} | {pr_auc_iso:<8.3f} | {f1_iso:<8.3f} | {fpr_iso:<15.2f}%")
    print(f"{'LSTM-AE + Dynamic CUSUM (Ours)':<32} | {pr_auc_ae:<8.3f} | {f1_cusum:<8.3f} | {fpr_cusum:<15.2f}%")

    print("\n--- RUL PROGNOSTICS PERFORMANCE ---")
    print(f"RUL RMSE: {rul_rmse:.2f} cycles | RUL MAE: {rul_mae:.2f} cycles | NASA Asymmetric Score: {nasa_score:.3f}")

    print("\n[5/5] Generating Automated SHAP Root-Cause Diagnostics...")
    reports = generate_root_cause_report(
        rul_model=rul_model,
        X_sample=test_aligned[FEATURE_COLS].reset_index(drop=True),
        predicted_rul=rul_preds,
        cusum_alarms=cusum_alarms,
        top_n=3,
    )

    print("\n--- SAMPLE AUTOMATED ROOT-CAUSE REPORTS ---")
    for rep in reports:
        print(f"• {rep['recommendation']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SPC & Root-Cause Attribution Pipeline")
    parser.add_argument("--units", type=int, default=120, help="Number of simulated equipment units")
    parser.add_argument("--seq-len", type=int, default=15, help="LSTM sequence lookback window")
    parser.add_argument("--cusum-h", type=float, default=4.5, help="CUSUM UCL multiplier (in sigma)")
    args = parser.parse_args()

    main(n_units=args.units, seq_len=args.seq_len, cusum_h=args.cusum_h)
