from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import text
from database import get_engine, init_db, save_cost_report

DATA_DIR = Path("data")
OPEX_CSV_PATH = DATA_DIR / "office_opex_ledger.csv"


def generate_cost_and_vendor_data(seed: int = 404) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    months = pd.date_range(end=pd.Timestamp.now().normalize(), periods=6, freq="MS").strftime("%Y-%m").tolist()

    # Realistic Monthly OpEx split matching Page 6 (~38% Energy, ~25% Maint, ~18% Security, ~19% Admin)
    category_baselines = [
        ("Energy Costs", 39500.0, 0.22),
        ("Maintenance", 26000.0, 0.28),
        ("Security Operations", 18700.0, 0.16),
        ("Administrative", 19800.0, 0.18),
    ]

    opex_rows = []
    for m_idx, m_label in enumerate(months):
        # Show progressive optimization impact over recent months
        opt_progress = m_idx / max(1, len(months) - 1)
        for cat, budget, max_save_pct in category_baselines:
            actual = budget * rng.uniform(0.95, 1.07) * (1.0 - 0.10 * opt_progress)
            target = budget * (1.0 - max_save_pct)
            opex_rows.append({
                "month_label": m_label,
                "category": cat,
                "budget_usd": round(budget, 2),
                "actual_usd": round(actual, 2),
                "optimized_target_usd": round(target, 2),
            })

    vendors = [
        ("AeroCool HVAC & Chiller Services", "Maintenance", 118000.0, 74.0, 91.5, 18500.0, "Consolidate preventive chiller visits with predictive alerts"),
        ("MetroGrid Utility & Solar PPA", "Energy Costs", 425000.0, 88.0, 98.0, 64000.0, "Shift 15% peak load to off-peak pre-cooling tariff"),
        ("ApexGuard 24/7 Security & Access", "Security Operations", 195000.0, 63.0, 89.0, 29000.0, "Replace 2 overnight lobby guard patrols with CCTV analytics"),
        ("VertiLift Elevator OEM Maintenance", "Maintenance", 86000.0, 81.0, 94.0, 9500.0, "Bundle Traction Motors #1-3 under unified annual SLA"),
        ("LumenSmart Building Controls", "Energy Costs", 52000.0, 68.0, 92.0, 12400.0, "Automate daylight dimming & weekend floor shutoffs"),
        ("UrbanCare Facilities & Admin", "Administrative", 142000.0, 59.0, 87.5, 24000.0, "Align cleaning & pantry staffing to low-occupancy Fri/Mon forecast"),
    ]
    vendor_df = pd.DataFrame(vendors, columns=[
        "vendor_name", "service_category", "annual_contract_usd",
        "utilization_pct", "sla_score", "potential_savings_usd", "recommendation",
    ])

    opex_df = pd.DataFrame(opex_rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    opex_df.to_csv(OPEX_CSV_PATH, index=False)
    return opex_df, vendor_df


def seed_milestone4_db(opex_df: pd.DataFrame, vendor_df: pd.DataFrame, reset: bool = True) -> None:
    init_db()
    engine = get_engine()
    today_str = str(pd.Timestamp.now().date())

    with engine.begin() as conn:
        if reset:
            conn.execute(text("DELETE FROM OPEX_LEDGER;"))
            conn.execute(text("DELETE FROM VENDOR_CONTRACTS;"))

        op_ins = opex_df.copy()
        op_ins["facility_id"] = 1
        op_ins.to_sql("OPEX_LEDGER", conn, if_exists="append", index=False)

        v_ins = vendor_df.copy()
        v_ins["facility_id"] = 1
        v_ins.to_sql("VENDOR_CONTRACTS", conn, if_exists="append", index=False)

        d_cnt = conn.execute(text("SELECT COUNT(*) FROM NOTIFICATION_DISPATCH_LOG;")).scalar()
        if d_cnt == 0:
            now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            samples = [
                (1, "Email", "facility.director@apextower.com", "Daily Executive Energy & Maintenance Digest", "Sent", now_str),
                (1, "Teams/Slack", "#facilityops-alerts", "Chiller AHU-02 Critical Health Score Alert Escalated", "Delivered", now_str),
                (1, "SMS", "+1-555-0194 (Chief Engineer)", "CRITICAL: Floor 10 Server Room Tailgating Attempt Blocked", "Sent", now_str),
            ]
            for fid, ch, rec, msg, st, ts in samples:
                conn.execute(
                    text("""
                    INSERT INTO NOTIFICATION_DISPATCH_LOG (facility_id, channel, recipient, message, status, dispatched_at)
                    VALUES (:f, :c, :r, :m, :s, :t)
                    """),
                    {"f": fid, "c": ch, "r": rec, "m": msg, "s": st, "t": ts},
                )

    # Sync latest monthly categories into Section 9 COST_REPORTS
    latest_m = opex_df["month_label"].max()
    for _, r in opex_df[opex_df["month_label"] == latest_m].iterrows():
        save_cost_report(1, r["category"], r["actual_usd"], today_str)


def ensure_milestone4_data_ready() -> None:
    init_db()
    engine = get_engine()
    with engine.connect() as conn:
        o_cnt = conn.execute(text("SELECT COUNT(*) FROM OPEX_LEDGER;")).scalar()
        v_cnt = conn.execute(text("SELECT COUNT(*) FROM VENDOR_CONTRACTS;")).scalar()
    if o_cnt == 0 or v_cnt == 0:
        opex_df, vendor_df = generate_cost_and_vendor_data(seed=404)
        seed_milestone4_db(opex_df, vendor_df, reset=True)