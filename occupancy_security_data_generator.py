from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import text
from database import get_engine, init_db, save_security_events

DATA_DIR = Path("data")
ZONE_OCC_CSV = DATA_DIR / "office_zone_occupancy.csv"
SEC_LOGS_CSV = DATA_DIR / "office_security_logs.csv"

# 8 Office Building Zones mapped to the 4 Milestone 3 Zone Categories
BUILDING_ZONES = [
    # (zone_name, zone_category, capacity, weekday_peak_ratio)
    ("Engineering & Product Floors (6-8)", "Office Floors", 340, 0.84),
    ("Operations, HR & Finance (3-5)", "Office Floors", 280, 0.79),
    ("Executive & Legal Suites (Floor 9)", "Office Floors", 90, 0.72),
    ("Conference & Boardrooms (All Floors)", "Meeting Rooms", 160, 0.65),
    ("Cafeteria & Collaboration Atrium", "Common Areas", 220, 0.48),
    ("Main Lobby & Visitor Lounge", "Common Areas", 120, 0.50),
    ("Basement Parking Levels B1-B2", "Parking Areas", 320, 0.38),
    ("Floor 10 Server Room & NOC (Restricted)", "Office Floors", 20, 0.25),
]


def generate_occupancy_and_security_datasets(days: int = 30, seed: int = 303) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp.now().floor("h")
    start_ts = end_ts - pd.Timedelta(hours=days * 24 - 1)
    timestamps = pd.date_range(start=start_ts, end=end_ts, freq="1h")

    occ_rows = []
    sec_rows = []

    for idx, ts in enumerate(timestamps):
        hour = ts.hour
        dow = ts.dayofweek
        is_weekend = dow >= 5
        is_work_hour = (8 <= hour <= 18) and not is_weekend
        is_shoulder = (hour in [7, 19, 20]) and not is_weekend

        # Office diurnal profile
        if is_weekend:
            day_factor = 0.05
        elif is_work_hour:
            # Lunch bump at 12-13, peak 10-16
            day_factor = float(np.clip(0.58 + 0.42 * np.sin((hour - 7) * np.pi / 12.0), 0.45, 1.0))
        elif is_shoulder:
            day_factor = 0.24
        else:
            day_factor = 0.03

        # Visitor count scales during business hours
        visitors_total = int(np.clip(rng.normal(85 * day_factor, 10), 2, 140)) if is_work_hour else int(max(0, rng.normal(4, 2)))

        for z_name, z_cat, cap, peak_ratio in BUILDING_ZONES:
            if "Cafeteria" in z_name and hour in [12, 13] and not is_weekend:
                z_factor = min(1.04, day_factor * 1.45)  # Lunch rush
            elif "Server Room" in z_name:
                z_factor = 0.22 if is_work_hour else 0.10
            else:
                z_factor = day_factor

            occ = int(np.clip(cap * peak_ratio * z_factor + rng.normal(0, cap * 0.025), 0, cap * 1.08))

            # Inject occasional realistic overcrowding spikes (~2% of business hours)
            if is_work_hour and idx % 47 == 0 and z_cat in ["Meeting Rooms", "Common Areas"]:
                occ = int(cap * rng.uniform(0.96, 1.09))

            z_visitors = int(visitors_total * (0.65 if "Lobby" in z_name else 0.25 if "Conference" in z_name else 0.10 if "Atrium" in z_name else 0.0))

            occ_rows.append({
                "timestamp": ts,
                "zone_name": z_name,
                "zone_category": z_cat,
                "capacity": cap,
                "occupancy_count": occ,
                "active_visitors": z_visitors,
            })

        # Access Control & CCTV Events (sample 1-2 representative events per hour, plus threats)
        if is_work_hour or is_shoulder or (idx % 3 == 0):
            is_visitor = rng.random() < 0.22
            ptype = "Visitor" if is_visitor else "Employee"
            pid = f"VIS-{rng.integers(1000, 9999)}" if is_visitor else f"EMP-{rng.integers(101, 899)}"
            z_pick = BUILDING_ZONES[int(rng.integers(0, len(BUILDING_ZONES) - 1))][0]
            sec_rows.append({
                "timestamp": ts,
                "person_id": pid,
                "person_type": ptype,
                "zone_name": z_pick,
                "entry_method": "QR Pass" if is_visitor else "Badge Swipe",
                "access_granted": 1,
                "cctv_event": "Normal Entry Verified",
                "severity": "Info",
                "is_threat": 0,
            })

        # Inject realistic Security Threats / Unauthorized Access (~22 events across 30 days)
        if idx % 34 == 5:
            threat_kind = idx % 4
            if threat_kind == 0:
                sec_rows.append({
                    "timestamp": ts,
                    "person_id": "UNKNOWN-00",
                    "person_type": "Unknown",
                    "zone_name": "Floor 10 Server Room & NOC (Restricted)",
                    "entry_method": "Tailgating",
                    "access_granted": 0,
                    "cctv_event": "CCTV Tailgating Alert at Server Mantrap",
                    "severity": "Critical",
                    "is_threat": 1,
                })
            elif threat_kind == 1:
                sec_rows.append({
                    "timestamp": ts,
                    "person_id": f"VIS-{rng.integers(2000, 2999)}",
                    "person_type": "Visitor",
                    "zone_name": "Executive & Legal Suites (Floor 9)",
                    "entry_method": "Expired QR Pass",
                    "access_granted": 0,
                    "cctv_event": "Unauthorized Restricted Floor Attempt",
                    "severity": "High",
                    "is_threat": 1,
                })
            elif threat_kind == 2:
                sec_rows.append({
                    "timestamp": ts,
                    "person_id": "UNKNOWN-PERIM",
                    "person_type": "Unknown",
                    "zone_name": "Basement Parking Levels B1-B2",
                    "entry_method": "CCTV Motion",
                    "access_granted": 0,
                    "cctv_event": "After-Hours Perimeter Loitering Detected",
                    "severity": "High",
                    "is_threat": 1,
                })
            else:
                sec_rows.append({
                    "timestamp": ts,
                    "person_id": f"CONT-{rng.integers(400, 499)}",
                    "person_type": "Contractor",
                    "zone_name": "Operations, HR & Finance (3-5)",
                    "entry_method": "Repeated Invalid Badge",
                    "access_granted": 0,
                    "cctv_event": "Multiple Failed Badge Swipes (Door Forced Alarm)",
                    "severity": "Medium",
                    "is_threat": 1,
                })

    occ_df = pd.DataFrame(occ_rows)
    sec_df = pd.DataFrame(sec_rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    occ_df.to_csv(ZONE_OCC_CSV, index=False)
    sec_df.to_csv(SEC_LOGS_CSV, index=False)
    return occ_df, sec_df


def seed_milestone3_db(occ_df: pd.DataFrame, sec_df: pd.DataFrame, reset: bool = True) -> None:
    init_db()
    engine = get_engine()
    with engine.begin() as conn:
        if reset:
            conn.execute(text("DELETE FROM ZONE_OCCUPANCY_TELEMETRY;"))
            conn.execute(text("DELETE FROM ACCESS_CONTROL_LOGS;"))
            conn.execute(text("DELETE FROM SECURITY_EVENTS;"))

        o_ins = occ_df.copy()
        o_ins["facility_id"] = 1
        o_ins["timestamp"] = pd.to_datetime(o_ins["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        o_ins.to_sql("ZONE_OCCUPANCY_TELEMETRY", conn, if_exists="append", index=False)

        s_ins = sec_df.copy()
        s_ins["facility_id"] = 1
        s_ins["timestamp"] = pd.to_datetime(s_ins["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        s_ins.to_sql("ACCESS_CONTROL_LOGS", conn, if_exists="append", index=False)

    # Seed Section 9 SECURITY_EVENTS from threats
    threats = sec_df[sec_df["is_threat"] == 1]
    ev_list = [
        {
            "event_type": f"{r['cctv_event']} ({r['zone_name']})",
            "severity": r["severity"],
            "timestamp": pd.Timestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
        }
        for _, r in threats.iterrows()
    ]
    save_security_events(1, ev_list)


def simulate_m3_live_tick(inject_threat: bool = False) -> dict:
    engine = get_engine()
    with engine.connect() as conn:
        last_ts = conn.execute(text("SELECT MAX(timestamp) FROM ZONE_OCCUPANCY_TELEMETRY;")).scalar()
    next_ts = (pd.to_datetime(last_ts) + pd.Timedelta(hours=1)) if last_ts else pd.Timestamp.now().floor("h")
    ts_str = next_ts.strftime("%Y-%m-%d %H:%M:%S")
    rng = np.random.default_rng()

    hour = next_ts.hour
    is_work = (8 <= hour <= 18) and (next_ts.dayofweek < 5)
    factor = 0.78 if is_work else 0.08

    with engine.begin() as conn:
        for z_name, z_cat, cap, peak_ratio in BUILDING_ZONES:
            occ = int(np.clip(cap * peak_ratio * factor + rng.normal(0, cap * 0.03), 0, cap))
            if inject_threat and "Conference" in z_name:
                occ = int(cap * 1.05)  # Also demo overcrowding!
            vis = int(rng.integers(5, 35)) if is_work and "Lobby" in z_name else 0
            conn.execute(
                text("""
                INSERT INTO ZONE_OCCUPANCY_TELEMETRY (
                    facility_id, timestamp, zone_name, zone_category, capacity, occupancy_count, active_visitors
                ) VALUES (1, :ts, :zn, :zc, :cap, :occ, :vis)
                """),
                {"ts": ts_str, "zn": z_name, "zc": z_cat, "cap": cap, "occ": occ, "vis": vis},
            )

        if inject_threat:
            ev = {
                "timestamp": ts_str,
                "person_id": "UNKNOWN-LIVE",
                "person_type": "Unknown",
                "zone_name": "Floor 10 Server Room & NOC (Restricted)",
                "entry_method": "Live Tailgating Attempt",
                "access_granted": 0,
                "cctv_event": "Live CCTV Unauthorized Entry Attempt",
                "severity": "Critical",
                "is_threat": 1,
            }
            save_security_events(1, [{"event_type": f"{ev['cctv_event']} ({ev['zone_name']})", "severity": "Critical", "timestamp": ts_str}])
        else:
            ev = {
                "timestamp": ts_str,
                "person_id": f"EMP-{rng.integers(101, 850)}",
                "person_type": "Employee",
                "zone_name": "Engineering & Product Floors (6-8)",
                "entry_method": "Badge Swipe",
                "access_granted": 1,
                "cctv_event": "Normal Entry Verified",
                "severity": "Info",
                "is_threat": 0,
            }

        conn.execute(
            text("""
            INSERT INTO ACCESS_CONTROL_LOGS (
                facility_id, timestamp, person_id, person_type, zone_name,
                entry_method, access_granted, cctv_event, severity, is_threat
            ) VALUES (
                1, :timestamp, :person_id, :person_type, :zone_name,
                :entry_method, :access_granted, :cctv_event, :severity, :is_threat
            )
            """),
            ev,
        )
    return ev


def ensure_milestone3_data_ready() -> None:
    init_db()
    engine = get_engine()
    with engine.connect() as conn:
        o_cnt = conn.execute(text("SELECT COUNT(*) FROM ZONE_OCCUPANCY_TELEMETRY;")).scalar()
        s_cnt = conn.execute(text("SELECT COUNT(*) FROM ACCESS_CONTROL_LOGS;")).scalar()
    if o_cnt == 0 or s_cnt == 0:
        occ_df, sec_df = generate_occupancy_and_security_datasets(days=30, seed=303)
        seed_milestone3_db(occ_df, sec_df, reset=True)