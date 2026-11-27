import numpy as np
import pandas as pd
import shap


class DynamicCUSUMController:
    """
    One-sided Upper CUSUM Statistical Process Control chart calibrated
    on baseline healthy reconstruction error distributions.
    """

    def __init__(self, k_sigma: float = 0.5, h_sigma: float = 4.5):
        self.k_sigma = k_sigma
        self.h_sigma = h_sigma
        self.mu_0 = 0.0
        self.sigma_0 = 1.0
        self.slack_k = 0.0
        self.ucl_h = 0.0

    def fit(self, healthy_scores: np.ndarray) -> "DynamicCUSUMController":
        self.mu_0 = float(np.mean(healthy_scores))
        self.sigma_0 = float(np.std(healthy_scores) + 1e-8)
        self.slack_k = self.k_sigma * self.sigma_0
        self.ucl_h = self.h_sigma * self.sigma_0
        return self

    def monitor_unit(self, unit_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computes cumulative sum statistic S_t and binary SPC alarm flags."""
        s_t = np.zeros_like(unit_scores, dtype=np.float64)
        alarms = np.zeros_like(unit_scores, dtype=np.int64)

        curr_s = 0.0
        for t, x_t in enumerate(unit_scores):
            curr_s = max(0.0, curr_s + (x_t - self.mu_0 - self.slack_k))
            s_t[t] = curr_s
            alarms[t] = 1 if curr_s > self.ucl_h else 0

        return s_t, alarms


SUBSYSTEM_MAP = {
    "temp_core": "Thermal Cooling Subsystem",
    "temp_roll_mean_10": "Thermal Cooling Subsystem",
    "temp_delta_5": "Thermal Cooling Subsystem",
    "vibration_x": "Drive-End Bearing Assembly",
    "vibration_y": "Non-Drive Bearing Assembly",
    "vib_x_roll_mean_10": "Drive-End Bearing Assembly",
    "vib_x_delta_5": "Drive-End Bearing Assembly",
    "pressure_out": "Pneumatic/Hydraulic Seal Circuit",
    "press_roll_mean_10": "Pneumatic/Hydraulic Seal Circuit",
    "press_delta_5": "Pneumatic/Hydraulic Seal Circuit",
    "current_draw": "Motor Power & Load Module",
    "rpm": "Rotational Speed Governor",
}


def generate_root_cause_report(
    rul_model,
    X_sample: pd.DataFrame,
    predicted_rul: np.ndarray,
    cusum_alarms: np.ndarray,
    top_n: int = 3,
) -> list[dict]:
    """
    Uses TreeSHAP to decompose RUL degradation predictions into sensor-level
    and subsystem-level root causes for triggered SPC alerts.
    """
    explainer = shap.TreeExplainer(rul_model)
    shap_values = explainer.shap_values(X_sample)

    reports = []
    alert_indices = np.where(cusum_alarms == 1)[0]

    for idx in alert_indices[:top_n]:
        row_shap = shap_values[idx]
        feature_impacts = list(zip(X_sample.columns, row_shap))
        feature_impacts.sort(key=lambda x: x[1])

        top_drivers = feature_impacts[:3]
        primary_sensor, _ = top_drivers[0]
        subsystem = SUBSYSTEM_MAP.get(primary_sensor, "General Mechanical System")

        driver_summary = ", ".join(
            [f"{feat} ({val:+.1f} cycles)" for feat, val in top_drivers]
        )

        recommendation = (
            f"ALERT [Sample #{idx}]: Predicted RUL = {predicted_rul[idx]:.1f} cycles. "
            f"Primary Root-Cause Subsystem: {subsystem} (driven by {primary_sensor}). "
            f"Top SHAP RUL Drivers: {driver_summary}. "
            f"Action: Schedule targeted inspection of {subsystem} before next shift."
        )
        reports.append(
            {
                "sample_index": int(idx),
                "predicted_rul": round(float(predicted_rul[idx]), 2),
                "primary_subsystem": subsystem,
                "top_drivers": driver_summary,
                "recommendation": recommendation,
            }
        )

    return reports
