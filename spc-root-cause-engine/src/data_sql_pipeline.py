import sqlite3
import numpy as np
import pandas as pd


def generate_industrial_telemetry(n_units: int = 120, seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic run-to-failure multivariate sensor telemetry
    modeled on electro-mechanical degradation (thermal, vibration, pressure).
    """
    rng = np.random.default_rng(seed)
    records = []

    for unit_id in range(1, n_units + 1):
        max_cycles = int(rng.integers(140, 260))
        fault_mode = rng.choice(["bearing_wear", "thermal_drift", "pressure_leak"])

        for cycle in range(1, max_cycles + 1):
            rul = max_cycles - cycle
            deg = np.exp((cycle - max_cycles) / 35.0)

            temp_core = 520.0 + rng.normal(0, 1.5)
            vibration_x = 0.45 + rng.normal(0, 0.03)
            vibration_y = 0.42 + rng.normal(0, 0.03)
            pressure_out = 30.0 + rng.normal(0, 0.2)
            current_draw = 14.5 + rng.normal(0, 0.15)
            rpm = 2400.0 + rng.normal(0, 8.0)

            if fault_mode == "bearing_wear":
                vibration_x += 0.85 * deg + rng.normal(0, 0.02 * deg)
                vibration_y += 0.70 * deg
                current_draw += 2.1 * deg
            elif fault_mode == "thermal_drift":
                temp_core += 48.0 * deg + rng.normal(0, 1.2 * deg)
                pressure_out -= 2.5 * deg
            elif fault_mode == "pressure_leak":
                pressure_out -= 6.5 * deg
                rpm -= 140.0 * deg
                current_draw += 1.5 * deg

            is_degrading = 1 if rul <= 25 else 0

            records.append(
                {
                    "unit_id": unit_id,
                    "cycle": cycle,
                    "temp_core": temp_core,
                    "vibration_x": vibration_x,
                    "vibration_y": vibration_y,
                    "pressure_out": pressure_out,
                    "current_draw": current_draw,
                    "rpm": rpm,
                    "fault_mode": fault_mode,
                    "is_degrading": is_degrading,
                    "rul": min(rul, 125),
                }
            )

    return pd.DataFrame(records)


def run_sql_feature_engineering(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes SQL window functions in SQLite to compute rolling means,
    rolling volatility, and lag-based degradation deltas.
    """
    conn = sqlite3.connect(":memory:")
    raw_df.to_sql("sensor_telemetry", conn, index=False, if_exists="replace")

    query = """
    WITH windowed_stats AS (
        SELECT
            unit_id,
            cycle,
            temp_core,
            vibration_x,
            vibration_y,
            pressure_out,
            current_draw,
            rpm,
            fault_mode,
            is_degrading,
            rul,
            AVG(temp_core) OVER (
                PARTITION BY unit_id ORDER BY cycle ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
            ) AS temp_roll_mean_10,
            AVG(vibration_x) OVER (
                PARTITION BY unit_id ORDER BY cycle ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
            ) AS vib_x_roll_mean_10,
            AVG(pressure_out) OVER (
                PARTITION BY unit_id ORDER BY cycle ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
            ) AS press_roll_mean_10,
            temp_core - LAG(temp_core, 5, temp_core) OVER (
                PARTITION BY unit_id ORDER BY cycle
            ) AS temp_delta_5,
            vibration_x - LAG(vibration_x, 5, vibration_x) OVER (
                PARTITION BY unit_id ORDER BY cycle
            ) AS vib_x_delta_5,
            pressure_out - LAG(pressure_out, 5, pressure_out) OVER (
                PARTITION BY unit_id ORDER BY cycle
            ) AS press_delta_5
        FROM sensor_telemetry
    )
    SELECT * FROM windowed_stats
    ORDER BY unit_id, cycle;
    """

    engineered_df = pd.read_sql_query(query, conn)
    conn.close()
    return engineered_df
