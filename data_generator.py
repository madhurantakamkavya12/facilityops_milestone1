from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import text
from config import CONFIG
from database import get_engine, init_db, load_merged_energy_data, append_live_telemetry_tick

DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "office_energy_iot_dataset.csv"
FLOOR_CSV_PATH = DATA_DIR / "office_floor_telemetry.csv"

OFFICE_FLOORS = [
    ("Floor 01", "Lobby & Reception", 0.07, 1.0),
    ("Floor 02", "Cafeteria & Amenities", 0.09, 1.05),
    ("Floor 03", "HR & Operations", 0.09, 0.95),
    ("Floor 04", "Finance & Legal", 0.09, 1.15),   # Slightly higher after-hours lighting
    ("Floor 05", "Sales & Marketing", 0.10, 1.0),
    ("Floor 06", "Product & Design", 0.11, 1.0),
    ("Floor 07", "Cloud Engineering (HVAC Drift)", 0.13, 1.28),  # Chronic HVAC efficiency drift
    ("Floor 08", "AI & Data Science", 0.11, 1.05),
    ("Floor 09", "Executive Suites", 0.08, 0.92),
    ("Floor 10", "Server Room & NOC", 0.13, 1.35),   # 24/7 cooling load
]


def _simulate_single_hour(ts: pd.Timestamp, rng: np.random.Generator) -> tuple[dict, list[dict]]:
    hour = ts.hour
    dow = ts.dayofweek
    is_weekend = dow >= 5
    is_work_hour = (8 <= hour <= 18) and not is_weekend
    is_shoulder = (hour in [7, 19, 20]) and not is_weekend

    outdoor_temp = 24.5 + 6.5 * np.sin((hour - 9) * np.pi / 12.0) + rng.normal(0, 0.7)

    if is_weekend:
        occupancy = int(max(4, rng.normal(28, 7)))
    elif is_work_hour:
        peak_curve = np.sin((hour - 7) * np.pi / 12.0)
        occupancy = int(np.clip(360 + 520 * peak_curve + rng.normal(0, 32), 200, 920))
    elif is_shoulder:
        occupancy = int(np.clip(115 + rng.normal(0, 22), 30, 220))
    else:
        occupancy = int(max(6, rng.normal(16, 5)))

    cooling_delta = max(0.0, outdoor_temp - 21.0)
    if is_work_hour:
        hvac_kw = 72.0 + 0.095 * occupancy + 3.4 * cooling_delta + rng.normal(0, 2.8)
        indoor_temp = 22.0 + rng.normal(0, 0.3)
        hvac_cop = float(np.clip(3.88 - 0.03 * cooling_delta + rng.normal(0, 0.07), 2.75, 4.4))
        lighting_kw = 60.0 + 0.025 * occupancy + rng.normal(0, 1.8)
        equipment_kw = 34.0 + 0.028 * occupancy + rng.normal(0, 1.6)
        other_kw = 17.0 + 0.012 * occupancy + rng.normal(0, 0.8)
        water_usage = 380.0 + 3.9 * occupancy + rng.normal(0, 40.0)
        power_factor = float(np.clip(0.95 + rng.normal(0, 0.01), 0.90, 0.99))
    elif is_shoulder:
        hvac_kw = 45.0 + 0.08 * occupancy + 2.1 * cooling_delta + rng.normal(0, 2.0)
        indoor_temp = 23.0 + rng.normal(0, 0.35)
        hvac_cop = float(np.clip(3.65 + rng.normal(0, 0.07), 2.8, 4.2))
        lighting_kw = 38.0 + rng.normal(0, 1.8)
        equipment_kw = 23.0 + rng.normal(0, 1.2)
        other_kw = 12.0 + rng.normal(0, 0.7)
        water_usage = 210.0 + 2.8 * occupancy + rng.normal(0, 25.0)
        power_factor = float(np.clip(0.93 + rng.normal(0, 0.01), 0.88, 0.98))
    else:
        hvac_kw = 20.0 + 0.9 * cooling_delta + rng.normal(0, 1.2)
        indoor_temp = 24.8 + rng.normal(0, 0.45)
        hvac_cop = float(np.clip(3.55 + rng.normal(0, 0.07), 2.8, 4.1))
        lighting_kw = 11.5 + rng.normal(0, 0.9)
        equipment_kw = 15.0 + rng.normal(0, 0.8)
        other_kw = 8.0 + rng.normal(0, 0.6)
        water_usage = 90.0 + 1.4 * occupancy + rng.normal(0, 12.0)
        power_factor = float(np.clip(0.91 + rng.normal(0, 0.01), 0.86, 0.96))

    row = {
        "timestamp": ts,
        "hvac_kw": round(max(10.0, hvac_kw), 2),
        "lighting_kw": round(max(5.0, lighting_kw), 2),
        "equipment_kw": round(max(8.0, equipment_kw), 2),
        "other_kw": round(max(4.0, other_kw), 2),
        "outdoor_temp_c": round(outdoor_temp, 2),
        "indoor_temp_c": round(indoor_temp, 2),
        "hvac_cop": round(hvac_cop, 2),
        "power_factor": round(power_factor, 3),
        "occupancy_count": occupancy,
        "water_usage": round(max(40.0, water_usage), 2),
        "is_anomaly_actual": 0,
        "anomaly_reason": "Normal",
    }
    row["electricity_usage"] = round(
        row["hvac_kw"] + row["lighting_kw"] + row["equipment_kw"] + row["other_kw"], 2
    )

    # Distribute across 10 floors
    floor_rows = []
    for fname, dept, share, waste_factor in OFFICE_FLOORS:
        is_noc = "Server Room" in dept
        f_occ = max(2, int(occupancy * share)) if not is_noc else max(2, int(rng.integers(2, 6)))
        f_hvac = round(row["hvac_kw"] * share * (waste_factor if not is_noc else 1.45) * rng.uniform(0.95, 1.05), 2)
        f_light = round(row["lighting_kw"] * share * (1.25 if ("Finance" in dept and not is_work_hour) else 1.0) * rng.uniform(0.95, 1.05), 2)
        f_equip = round(row["equipment_kw"] * share * (1.8 if is_noc else 0.92) * rng.uniform(0.95, 1.05), 2)
        floor_rows.append({
            "floor_name": fname,
            "department": dept,
            "timestamp": ts,
            "hvac_kw": f_hvac,
            "lighting_kw": f_light,
            "equipment_kw": f_equip,
            "occupancy_count": f_occ,
            "temp_c": round(row["indoor_temp_c"] + (1.2 if "HVAC Drift" in dept else -2.5 if is_noc else rng.normal(0, 0.3)), 2),
        })

    return row, floor_rows


def generate_office_dataset(days: int = 30, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp.now().floor("h")
    start_ts = end_ts - pd.Timedelta(hours=days * 24 - 1)
    timestamps = pd.date_range(start=start_ts, end=end_ts, freq="1h")

    bldg_records = []
    floor_records = []
    for ts in timestamps:
        r, f_list = _simulate_single_hour(ts, rng)
        bldg_records.append(r)
        floor_records.extend(f_list)

    df = pd.DataFrame(bldg_records)
    floor_df = pd.DataFrame(floor_records)

    # Inject labeled realistic anomalies (~6% of dataset)
    n = len(df)
    anom_idx = rng.choice(np.arange(12, n - 3), size=max(32, int(n * 0.06)), replace=False)

    for idx in anom_idx:
        ts = df.loc[idx, "timestamp"]
        after_hours = (ts.hour < 7 or ts.hour > 20 or ts.dayofweek >= 5)

        if after_hours:
            df.loc[idx, "hvac_kw"] = round(df.loc[idx, "hvac_kw"] * 2.8 + 48.0, 2)
            df.loc[idx, "lighting_kw"] = round(df.loc[idx, "lighting_kw"] * 3.5 + 32.0, 2)
            df.loc[idx, "hvac_cop"] = round(max(1.65, df.loc[idx, "hvac_cop"] - 1.35), 2)
            df.loc[idx, "anomaly_reason"] = "After-Hours HVAC & Lighting Wastage"
        else:
            mode = idx % 3
            if mode == 0:
                df.loc[idx, "hvac_kw"] = round(df.loc[idx, "hvac_kw"] * 1.95 + 68.0, 2)
                df.loc[idx, "hvac_cop"] = round(max(1.40, df.loc[idx, "hvac_cop"] - 1.70), 2)
                df.loc[idx, "indoor_temp_c"] = round(df.loc[idx, "indoor_temp_c"] + 2.9, 2)
                df.loc[idx, "anomaly_reason"] = "HVAC Chiller Efficiency Fault"
            elif mode == 1:
                df.loc[idx, "equipment_kw"] = round(df.loc[idx, "equipment_kw"] * 2.45 + 58.0, 2)
                df.loc[idx, "other_kw"] = round(df.loc[idx, "other_kw"] * 2.1 + 24.0, 2)
                df.loc[idx, "anomaly_reason"] = "Unscheduled Peak Equipment Surge"
            else:
                df.loc[idx, "water_usage"] = round(df.loc[idx, "water_usage"] * 3.4 + 2900.0, 2)
                df.loc[idx, "other_kw"] = round(df.loc[idx, "other_kw"] + 28.0, 2)
                df.loc[idx, "anomaly_reason"] = "Water Pipe Leak / Booster Pump Spike"

        df.loc[idx, "is_anomaly_actual"] = 1
        df.loc[idx, "electricity_usage"] = round(
            df.loc[idx, "hvac_kw"] + df.loc[idx, "lighting_kw"] + df.loc[idx, "equipment_kw"] + df.loc[idx, "other_kw"],
            2,
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    floor_df.to_csv(FLOOR_CSV_PATH, index=False)
    return df, floor_df


def seed_database_from_dfs(df: pd.DataFrame, floor_df: pd.DataFrame | None = None, reset: bool = True) -> None:
    init_db()
    engine = get_engine()

    with engine.begin() as conn:
        if reset:
            for tbl in [
                "ALERTS", "COST_REPORTS", "SECURITY_EVENTS", "MAINTENANCE_RECORDS",
                "OCCUPANCY_RECORDS", "FLOOR_TELEMETRY", "IOT_HVAC_TELEMETRY",
                "ENERGY_USAGE", "ASSETS", "FACILITIES",
            ]:
                conn.execute(text(f"DELETE FROM {tbl};"))

        conn.execute(
            text("""
            INSERT OR REPLACE INTO FACILITIES (facility_id, facility_name, facility_type, location)
            VALUES (:fid, :fn, :ft, :loc)
            """),
            {
                "fid": CONFIG.facility_id, "fn": CONFIG.facility_name,
                "ft": CONFIG.facility_type, "loc": CONFIG.location,
            },
        )

        assets = [
            (101, 1, "Chiller Plant AHU-01 (Main)", "HVAC", "Operational"),
            (102, 1, "Chiller Plant AHU-02 (Floor 7 Zone)", "HVAC", "Warning"),
            (103, 1, "Smart LED Lighting Controller (Floors 1-5)", "Lighting", "Operational"),
            (104, 1, "Smart LED Lighting Controller (Floors 6-10)", "Lighting", "Operational"),
            (105, 1, "Floor 10 Data Center UPS & CRAC", "Equipment", "Operational"),
            (106, 1, "Main Domestic Water Booster Pump", "Plumbing", "Operational"),
        ]
        for aid, fid, aname, atype, st in assets:
            conn.execute(
                text("INSERT OR REPLACE INTO ASSETS (asset_id, facility_id, asset_name, asset_type, status) VALUES (:a, :f, :n, :t, :s)"),
                {"a": aid, "f": fid, "n": aname, "t": atype, "s": st},
            )

        today_str = str(pd.Timestamp.now().date())
        conn.execute(
            text("INSERT INTO MAINTENANCE_RECORDS (asset_id, issue_type, maintenance_date, status) VALUES (102, 'Condenser Coil Descaling & VFD Check', :d, 'Scheduled')"),
            {"d": today_str},
        )
        conn.execute(
            text("INSERT INTO SECURITY_EVENTS (facility_id, event_type, severity, timestamp) VALUES (1, 'After-Hours Badge Access (Floor 4)', 'Low', :ts)"),
            {"ts": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")},
        )

        energy_df = pd.DataFrame({
            "facility_id": 1,
            "timestamp": pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
            "electricity_usage": df["electricity_usage"],
            "water_usage": df["water_usage"],
        })
        energy_df.to_sql("ENERGY_USAGE", conn, if_exists="append", index=False)

        iot_df = pd.DataFrame({
            "facility_id": 1,
            "timestamp": pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
            "hvac_kw": df["hvac_kw"],
            "lighting_kw": df["lighting_kw"],
            "equipment_kw": df["equipment_kw"],
            "other_kw": df["other_kw"],
            "outdoor_temp_c": df["outdoor_temp_c"],
            "indoor_temp_c": df["indoor_temp_c"],
            "hvac_cop": df["hvac_cop"],
            "power_factor": df.get("power_factor", 0.94),
            "occupancy_count": df["occupancy_count"],
            "is_anomaly_actual": df.get("is_anomaly_actual", 0),
            "anomaly_reason": df.get("anomaly_reason", "Normal"),
        })
        iot_df.to_sql("IOT_HVAC_TELEMETRY", conn, if_exists="append", index=False)

        occ_df = pd.DataFrame({
            "facility_id": 1,
            "zone": "All Office Floors (1-10)",
            "occupancy_count": df["occupancy_count"],
            "timestamp": pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
        })
        occ_df.to_sql("OCCUPANCY_RECORDS", conn, if_exists="append", index=False)

        if floor_df is not None and not floor_df.empty:
            fl_insert = floor_df.copy()
            fl_insert["facility_id"] = 1
            fl_insert["timestamp"] = pd.to_datetime(fl_insert["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
            fl_insert.to_sql("FLOOR_TELEMETRY", conn, if_exists="append", index=False)

        elec_cost = round(float(df["electricity_usage"].sum()) * CONFIG.tariff_usd_per_kwh, 2)
        water_cost = round(float(df["water_usage"].sum()) / 1000.0 * CONFIG.water_usd_per_kl, 2)
        conn.execute(
            text("INSERT INTO COST_REPORTS (facility_id, category, amount, report_date) VALUES (1, 'Electricity Utility', :a, :d)"),
            {"a": elec_cost, "d": today_str},
        )
        conn.execute(
            text("INSERT INTO COST_REPORTS (facility_id, category, amount, report_date) VALUES (1, 'Water Utility', :a, :d)"),
            {"a": water_cost, "d": today_str},
        )


def simulate_live_hour_tick(inject_anomaly: bool = False) -> dict:
    df = load_merged_energy_data(1)
    next_ts = df["timestamp"].max() + pd.Timedelta(hours=1)
    rng = np.random.default_rng()
    row, floor_rows = _simulate_single_hour(next_ts, rng)

    if inject_anomaly:
        row["hvac_kw"] = round(row["hvac_kw"] * 2.2 + 55.0, 2)
        row["hvac_cop"] = 1.85
        row["is_anomaly_actual"] = 1
        row["anomaly_reason"] = "Live Injected HVAC Chiller Fault"
        row["electricity_usage"] = round(
            row["hvac_kw"] + row["lighting_kw"] + row["equipment_kw"] + row["other_kw"], 2
        )

    append_live_telemetry_tick(row, floor_rows)
    return row


def ensure_data_ready() -> None:
    init_db()
    engine = get_engine()
    with engine.connect() as conn:
        cnt = conn.execute(text("SELECT COUNT(*) FROM ENERGY_USAGE;")).scalar()
    if cnt == 0:
        df, floor_df = generate_office_dataset(days=30, seed=42)
        seed_database_from_dfs(df, floor_df, reset=True)