from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import text
from database import get_engine, init_db

DATA_DIR = Path("data")
ASSET_CSV_PATH = DATA_DIR / "office_asset_telemetry.csv"

# 18 Critical Assets in Apex Corporate Tower (keeps 101-106 compatible with Milestone 1)
OFFICE_ASSETS = [
    # (asset_id, name, type, floor, install_yr, lifespan_yrs, cost_usd, criticality, health_profile)
    (101, "Chiller Plant AHU-01 (Main)", "HVAC", "Basement / Roof", 2021, 15, 48000, "Critical", "healthy"),
    (102, "Chiller Plant AHU-02 (Floor 7 Zone)", "HVAC", "Floor 07", 2017, 15, 42000, "Critical", "critical_degrading"),
    (103, "Smart LED Lighting Controller (Floors 1-5)", "Lighting", "Floors 01-05", 2023, 12, 8500, "Medium", "healthy"),
    (104, "Smart LED Lighting Controller (Floors 6-10)", "Lighting", "Floors 06-10", 2022, 12, 8500, "Medium", "good"),
    (105, "Floor 10 Data Center UPS & CRAC", "Power/UPS", "Floor 10", 2020, 10, 65000, "Critical", "warning_thermal"),
    (106, "Main Domestic Water Booster Pump #1", "Plumbing", "Basement", 2019, 12, 14500, "High", "good"),
    (107, "Domestic Water Booster Pump #2 (Standby)", "Plumbing", "Basement", 2016, 12, 14500, "High", "critical_cavitation"),
    (108, "Cooling Tower Fan Motor #1", "HVAC", "Rooftop", 2018, 14, 22000, "Critical", "warning_vibration"),
    (109, "Cooling Tower Fan Motor #2", "HVAC", "Rooftop", 2022, 14, 22000, "Critical", "healthy"),
    (110, "Passenger Elevator Traction Motor #1", "Elevator", "Core Shaft A", 2020, 20, 55000, "Critical", "healthy"),
    (111, "Passenger Elevator Traction Motor #2", "Elevator", "Core Shaft B", 2019, 20, 55000, "Critical", "good"),
    (112, "Passenger Elevator Traction Motor #3", "Elevator", "Core Shaft C", 2014, 20, 55000, "Critical", "warning_vibration"),
    (113, "Service Freight Elevator Drive", "Elevator", "Service Core", 2021, 20, 49000, "High", "healthy"),
    (114, "Emergency Diesel Generator (1500 kVA)", "Power/UPS", "Basement Utility", 2019, 20, 120000, "Critical", "good"),
    (115, "Fire Suppression Jockey & Main Pump", "Fire Safety", "Basement", 2020, 18, 31000, "Critical", "healthy"),
    (116, "VAV Air Handler Box Cluster (Floors 3-5)", "HVAC", "Floors 03-05", 2021, 15, 19000, "Medium", "good"),
    (117, "VAV Air Handler Box Cluster (Floors 8-9)", "HVAC", "Floors 08-09", 2015, 15, 19000, "Medium", "warning_thermal"),
    (118, "Main Electrical Switchgear Transformer", "Power/UPS", "Basement Sub", 2018, 25, 95000, "Critical", "healthy"),
]


def generate_asset_telemetry_dataset(days: int = 30, seed: int = 101) -> pd.DataFrame:
    """Generates 30 days of 6-hourly IoT sensor telemetry across all 18 office assets."""
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp.now().floor("h")
    start_ts = end_ts - pd.Timedelta(hours=days * 24 - 6)
    timestamps = pd.date_range(start=start_ts, end=end_ts, freq="6h")
    n_steps = len(timestamps)

    rows = []
    for asset_id, name, atype, floor, install_yr, life, cost, crit, profile in OFFICE_ASSETS:
        base_runtime = (2026 - install_yr) * 3200.0
        for step_idx, ts in enumerate(timestamps):
            progress = step_idx / max(1, n_steps - 1)  # 0.0 -> 1.0 over 30 days

            # Baseline healthy sensor signatures by equipment class
            vib = 1.6 + rng.normal(0, 0.22)
            temp = 46.0 + rng.normal(0, 1.8)
            amps = 28.0 + rng.normal(0, 1.4)
            psi = 62.0 + rng.normal(0, 2.2)
            is_fault = 0
            fault_type = "Normal"

            if profile == "good":
                vib += 0.45
                temp += 4.5
                amps += 2.2
            elif profile == "warning_vibration":
                # Gradual bearing wear escalation
                vib += 1.4 + 2.4 * progress + rng.normal(0, 0.25)
                temp += 8.0 + 7.5 * progress
                amps += 4.0 + 3.0 * progress
                if progress > 0.65:
                    is_fault = 1
                    fault_type = "Bearing Vibration Drift"
            elif profile == "warning_thermal":
                # Gradual thermal/coil fouling buildup
                vib += 0.8 + 1.1 * progress
                temp += 12.0 + 13.5 * progress + rng.normal(0, 1.2)
                amps += 5.5 + 5.0 * progress
                if progress > 0.60:
                    is_fault = 1
                    fault_type = "Thermal Overload / Fouling"
            elif profile == "critical_degrading":
                # Severe progressive chiller/bearing degradation
                vib += 2.2 + 4.8 * (progress ** 1.3) + rng.normal(0, 0.35)
                temp += 14.0 + 22.0 * progress + rng.normal(0, 1.5)
                amps += 7.0 + 11.0 * progress
                psi -= 14.0 * progress
                if progress > 0.35:
                    is_fault = 1
                    fault_type = "Severe Bearing & Coil Degradation"
            elif profile == "critical_cavitation":
                # Pump cavitation & pressure drop
                vib += 2.6 + 4.2 * progress + rng.normal(0, 0.4)
                temp += 11.0 + 16.0 * progress
                amps += 8.0 + 9.0 * progress
                psi -= 24.0 * (progress ** 1.2)
                if progress > 0.40:
                    is_fault = 1
                    fault_type = "Pump Cavitation & Pressure Loss"

            rows.append({
                "asset_id": asset_id,
                "timestamp": ts,
                "vibration_mm_s": round(max(0.4, vib), 2),
                "motor_temp_c": round(max(24.0, temp), 2),
                "current_amps": round(max(4.0, amps), 2),
                "pressure_psi": round(max(12.0, psi), 2),
                "runtime_hours": round(base_runtime + step_idx * 6.0, 1),
                "is_fault_actual": is_fault,
                "fault_type": fault_type,
            })

    df = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ASSET_CSV_PATH, index=False)
    return df


def seed_milestone2_db(sensor_df: pd.DataFrame, reset_assets: bool = True) -> None:
    init_db()
    engine = get_engine()
    today_str = str(pd.Timestamp.now().date())

    with engine.begin() as conn:
        if reset_assets:
            conn.execute(text("DELETE FROM ASSET_IOT_TELEMETRY;"))
            conn.execute(text("DELETE FROM ASSET_LIFECYCLE;"))

        for aid, name, atype, floor, install_yr, life, cost, crit, profile in OFFICE_ASSETS:
            init_status = (
                "Critical" if "critical" in profile
                else "Warning" if "warning" in profile
                else "Operational"
            )
            conn.execute(
                text("""
                INSERT OR REPLACE INTO ASSETS (asset_id, facility_id, asset_name, asset_type, status)
                VALUES (:aid, 1, :name, :atype, :st)
                """),
                {"aid": aid, "name": name, "atype": atype, "st": init_status},
            )
            conn.execute(
                text("""
                INSERT OR REPLACE INTO ASSET_LIFECYCLE (
                    asset_id, location_floor, install_year, expected_lifespan_yrs, replacement_cost_usd, criticality
                ) VALUES (:aid, :fl, :iy, :el, :rc, :cr)
                """),
                {"aid": aid, "fl": floor, "iy": install_yr, "el": life, "rc": cost, "cr": crit},
            )

        # Ensure initial sample maintenance tickets exist if table is nearly empty
        m_cnt = conn.execute(text("SELECT COUNT(*) FROM MAINTENANCE_RECORDS;")).scalar()
        if m_cnt < 3:
            sample_tickets = [
                (101, "Annual Refrigerant & Valve Inspection", str((pd.Timestamp.now() - pd.Timedelta(days=12)).date()), "Completed"),
                (102, "Condenser Coil Descaling & Bearing Check", today_str, "In Progress"),
                (108, "Fan Belt Alignment & Vibration Balancing", str((pd.Timestamp.now() + pd.Timedelta(days=2)).date()), "Scheduled"),
                (114, "Generator Monthly Load Bank Test", str((pd.Timestamp.now() - pd.Timedelta(days=5)).date()), "Completed"),
            ]
            for aid, issue, mdate, st in sample_tickets:
                conn.execute(
                    text("INSERT INTO MAINTENANCE_RECORDS (asset_id, issue_type, maintenance_date, status) VALUES (:a, :i, :d, :s)"),
                    {"a": aid, "i": issue, "d": mdate, "s": st},
                )

        ins_df = sensor_df.copy()
        ins_df["timestamp"] = pd.to_datetime(ins_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        ins_df.to_sql("ASSET_IOT_TELEMETRY", conn, if_exists="append", index=False)


def simulate_asset_sensor_tick(asset_id: int, inject_fault: bool = False) -> dict:
    engine = get_engine()
    with engine.connect() as conn:
        last = pd.read_sql_query(
            text("SELECT * FROM ASSET_IOT_TELEMETRY WHERE asset_id = :aid ORDER BY timestamp DESC LIMIT 1"),
            conn, params={"aid": asset_id},
        )
    rng = np.random.default_rng()
    if last.empty:
        next_ts = pd.Timestamp.now().floor("h")
        vib, temp, amps, psi, rt = 1.8, 48.0, 28.0, 60.0, 5000.0
    else:
        r = last.iloc[0]
        next_ts = pd.to_datetime(r["timestamp"]) + pd.Timedelta(hours=6)
        vib = float(r["vibration_mm_s"]) + float(rng.normal(0.05, 0.15))
        temp = float(r["motor_temp_c"]) + float(rng.normal(0.2, 0.9))
        amps = float(r["current_amps"]) + float(rng.normal(0.1, 0.8))
        psi = float(r["pressure_psi"]) + float(rng.normal(0, 1.0))
        rt = float(r["runtime_hours"]) + 6.0

    is_fault = 0
    fault_type = "Normal"
    if inject_fault:
        vib = max(6.8, vib + 3.8)
        temp = max(78.0, temp + 21.0)
        amps = max(46.0, amps + 12.0)
        psi = max(18.0, psi - 16.0)
        is_fault = 1
        fault_type = "Live Injected Equipment Fault"

    new_row = {
        "asset_id": asset_id,
        "timestamp": next_ts.strftime("%Y-%m-%d %H:%M:%S"),
        "vibration_mm_s": round(max(0.5, vib), 2),
        "motor_temp_c": round(max(25.0, temp), 2),
        "current_amps": round(max(5.0, amps), 2),
        "pressure_psi": round(max(12.0, psi), 2),
        "runtime_hours": round(rt, 1),
        "is_fault_actual": is_fault,
        "fault_type": fault_type,
    }
    with engine.begin() as conn:
        conn.execute(
            text("""
            INSERT INTO ASSET_IOT_TELEMETRY (
                asset_id, timestamp, vibration_mm_s, motor_temp_c, current_amps,
                pressure_psi, runtime_hours, is_fault_actual, fault_type
            ) VALUES (
                :asset_id, :timestamp, :vibration_mm_s, :motor_temp_c, :current_amps,
                :pressure_psi, :runtime_hours, :is_fault_actual, :fault_type
            )
            """),
            new_row,
        )
    return new_row


def ensure_milestone2_data_ready() -> None:
    init_db()
    engine = get_engine()
    with engine.connect() as conn:
        cnt = conn.execute(text("SELECT COUNT(*) FROM ASSET_IOT_TELEMETRY;")).scalar()
    if cnt == 0:
        df = generate_asset_telemetry_dataset(days=30, seed=101)
        seed_milestone2_db(df, reset_assets=True)