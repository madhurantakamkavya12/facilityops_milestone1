import pandas as pd
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.engine import Engine
from config import CONFIG

_ENGINE: Engine | None = None


def get_engine(db_url: str | None = None) -> Engine:
    global _ENGINE
    if _ENGINE is None or db_url is not None:
        url = db_url or CONFIG.db_url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _ENGINE = create_engine(url, connect_args=connect_args, future=True)
    return _ENGINE


def init_db() -> None:
    engine = get_engine()
    statements = [
        # 1. FACILITIES (Section 9)
        """
        CREATE TABLE IF NOT EXISTS FACILITIES (
            facility_id INTEGER PRIMARY KEY,
            facility_name TEXT NOT NULL,
            facility_type TEXT NOT NULL,
            location TEXT NOT NULL
        );
        """,
        # 2. ASSETS (Section 9)
        """
        CREATE TABLE IF NOT EXISTS ASSETS (
            asset_id INTEGER PRIMARY KEY,
            facility_id INTEGER NOT NULL,
            asset_name TEXT NOT NULL,
            asset_type TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # 3. ENERGY_USAGE (Section 9)
        """
        CREATE TABLE IF NOT EXISTS ENERGY_USAGE (
            energy_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            electricity_usage REAL NOT NULL,
            water_usage REAL NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # 4. OCCUPANCY_RECORDS (Section 9)
        """
        CREATE TABLE IF NOT EXISTS OCCUPANCY_RECORDS (
            occupancy_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            zone TEXT NOT NULL,
            occupancy_count INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # 5. MAINTENANCE_RECORDS (Section 9)
        """
        CREATE TABLE IF NOT EXISTS MAINTENANCE_RECORDS (
            maintenance_id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_id INTEGER NOT NULL,
            issue_type TEXT NOT NULL,
            maintenance_date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (asset_id) REFERENCES ASSETS(asset_id)
        );
        """,
        # 6. SECURITY_EVENTS (Section 9)
        """
        CREATE TABLE IF NOT EXISTS SECURITY_EVENTS (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # 7. COST_REPORTS (Section 9)
        """
        CREATE TABLE IF NOT EXISTS COST_REPORTS (
            report_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            category TEXT NOT NULL,
            amount REAL NOT NULL,
            report_date TEXT NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # 8. ALERTS (Section 9)
        """
        CREATE TABLE IF NOT EXISTS ALERTS (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            alert_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # Milestone 1 Sub-metered IoT & HVAC Efficiency Telemetry
        """
        CREATE TABLE IF NOT EXISTS IOT_HVAC_TELEMETRY (
            telemetry_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            hvac_kw REAL NOT NULL,
            lighting_kw REAL NOT NULL,
            equipment_kw REAL NOT NULL,
            other_kw REAL NOT NULL,
            outdoor_temp_c REAL NOT NULL,
            indoor_temp_c REAL NOT NULL,
            hvac_cop REAL NOT NULL,
            power_factor REAL NOT NULL,
            occupancy_count INTEGER NOT NULL,
            is_anomaly_actual INTEGER NOT NULL DEFAULT 0,
            anomaly_reason TEXT DEFAULT 'Normal',
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # Milestone 1 Floor-level Office Building Telemetry
        """
        CREATE TABLE IF NOT EXISTS FLOOR_TELEMETRY (
            floor_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            floor_name TEXT NOT NULL,
            department TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            hvac_kw REAL NOT NULL,
            lighting_kw REAL NOT NULL,
            equipment_kw REAL NOT NULL,
            occupancy_count INTEGER NOT NULL,
            temp_c REAL NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # Milestone 2 Asset Sensor Condition Telemetry
        """
        CREATE TABLE IF NOT EXISTS ASSET_IOT_TELEMETRY (
            sensor_id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            vibration_mm_s REAL NOT NULL,
            motor_temp_c REAL NOT NULL,
            current_amps REAL NOT NULL,
            pressure_psi REAL NOT NULL,
            runtime_hours REAL NOT NULL,
            is_fault_actual INTEGER NOT NULL DEFAULT 0,
            fault_type TEXT DEFAULT 'Normal',
            FOREIGN KEY (asset_id) REFERENCES ASSETS(asset_id)
        );
        """,
        # Milestone 2 Asset Lifecycle Metadata
        """
        CREATE TABLE IF NOT EXISTS ASSET_LIFECYCLE (
            asset_id INTEGER PRIMARY KEY,
            location_floor TEXT NOT NULL,
            install_year INTEGER NOT NULL,
            expected_lifespan_yrs INTEGER NOT NULL,
            replacement_cost_usd REAL NOT NULL,
            criticality TEXT NOT NULL,
            FOREIGN KEY (asset_id) REFERENCES ASSETS(asset_id)
        );
        """,
        # Milestone 3 Zone Occupancy & Capacity Telemetry
        """
        CREATE TABLE IF NOT EXISTS ZONE_OCCUPANCY_TELEMETRY (
            zone_occ_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            zone_name TEXT NOT NULL,
            zone_category TEXT NOT NULL,
            capacity INTEGER NOT NULL,
            occupancy_count INTEGER NOT NULL,
            active_visitors INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # Milestone 3 Access Control, Visitor & CCTV Logs
        """
        CREATE TABLE IF NOT EXISTS ACCESS_CONTROL_LOGS (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            person_id TEXT NOT NULL,
            person_type TEXT NOT NULL,
            zone_name TEXT NOT NULL,
            entry_method TEXT NOT NULL,
            access_granted INTEGER NOT NULL,
            cctv_event TEXT NOT NULL,
            severity TEXT NOT NULL,
            is_threat INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # Milestone 4 Operational Expenditure Ledger
        """
        CREATE TABLE IF NOT EXISTS OPEX_LEDGER (
            opex_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            month_label TEXT NOT NULL,
            category TEXT NOT NULL,
            budget_usd REAL NOT NULL,
            actual_usd REAL NOT NULL,
            optimized_target_usd REAL NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # Milestone 4 Vendor Contracts & Utilization
        """
        CREATE TABLE IF NOT EXISTS VENDOR_CONTRACTS (
            vendor_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            vendor_name TEXT NOT NULL,
            service_category TEXT NOT NULL,
            annual_contract_usd REAL NOT NULL,
            utilization_pct REAL NOT NULL,
            sla_score REAL NOT NULL,
            potential_savings_usd REAL NOT NULL,
            recommendation TEXT NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
        # Milestone 4 Module 8 Alert & Automation Dispatch Log
        """
        CREATE TABLE IF NOT EXISTS NOTIFICATION_DISPATCH_LOG (
            dispatch_id INTEGER PRIMARY KEY AUTOINCREMENT,
            facility_id INTEGER NOT NULL,
            channel TEXT NOT NULL,
            recipient TEXT NOT NULL,
            message TEXT NOT NULL,
            status TEXT NOT NULL,
            dispatched_at TEXT NOT NULL,
            FOREIGN KEY (facility_id) REFERENCES FACILITIES(facility_id)
        );
        """,
    ]

    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))

    inspector = inspect(engine)
    if "IOT_HVAC_TELEMETRY" in inspector.get_table_names():
        cols = {c["name"] for c in inspector.get_columns("IOT_HVAC_TELEMETRY")}
        if "power_factor" not in cols:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE IOT_HVAC_TELEMETRY ADD COLUMN power_factor REAL NOT NULL DEFAULT 0.94;"))


# ==================== MILESTONE 1 LOADERS ====================
def load_merged_energy_data(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    query = """
    SELECT
        e.energy_id, e.facility_id, e.timestamp, e.electricity_usage, e.water_usage,
        t.hvac_kw, t.lighting_kw, t.equipment_kw, t.other_kw,
        t.outdoor_temp_c, t.indoor_temp_c, t.hvac_cop, t.power_factor,
        t.occupancy_count, t.is_anomaly_actual, t.anomaly_reason
    FROM ENERGY_USAGE e
    JOIN IOT_HVAC_TELEMETRY t
      ON e.facility_id = t.facility_id AND e.timestamp = t.timestamp
    WHERE e.facility_id = :fid
    ORDER BY e.timestamp ASC
    """
    df = pd.read_sql_query(text(query), engine, params={"fid": facility_id})
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_floor_telemetry(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    query = """
    SELECT floor_name, department, timestamp, hvac_kw, lighting_kw, equipment_kw, occupancy_count, temp_c
    FROM FLOOR_TELEMETRY
    WHERE facility_id = :fid
    ORDER BY timestamp ASC
    """
    df = pd.read_sql_query(text(query), engine, params={"fid": facility_id})
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["total_kw"] = (df["hvac_kw"] + df["lighting_kw"] + df["equipment_kw"]).round(2)
    return df


# ==================== MILESTONE 2 LOADERS & WRITERS ====================
def load_asset_catalog(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    query = """
    SELECT
        a.asset_id, a.facility_id, a.asset_name, a.asset_type, a.status,
        l.location_floor, l.install_year, l.expected_lifespan_yrs, l.replacement_cost_usd, l.criticality
    FROM ASSETS a
    LEFT JOIN ASSET_LIFECYCLE l ON a.asset_id = l.asset_id
    WHERE a.facility_id = :fid
    ORDER BY a.asset_id ASC
    """
    return pd.read_sql_query(text(query), engine, params={"fid": facility_id})


def load_asset_telemetry(asset_id: int | None = None) -> pd.DataFrame:
    engine = get_engine()
    if asset_id is not None:
        query = """
        SELECT s.*, a.asset_name, a.asset_type
        FROM ASSET_IOT_TELEMETRY s
        JOIN ASSETS a ON s.asset_id = a.asset_id
        WHERE s.asset_id = :aid
        ORDER BY s.timestamp ASC
        """
        df = pd.read_sql_query(text(query), engine, params={"aid": asset_id})
    else:
        query = """
        SELECT s.*, a.asset_name, a.asset_type
        FROM ASSET_IOT_TELEMETRY s
        JOIN ASSETS a ON s.asset_id = a.asset_id
        ORDER BY s.asset_id ASC, s.timestamp ASC
        """
        df = pd.read_sql_query(text(query), engine)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_maintenance_records() -> pd.DataFrame:
    engine = get_engine()
    query = """
    SELECT m.maintenance_id, m.asset_id, a.asset_name, a.asset_type,
           m.issue_type, m.maintenance_date, m.status
    FROM MAINTENANCE_RECORDS m
    JOIN ASSETS a ON m.asset_id = a.asset_id
    ORDER BY m.maintenance_id DESC
    """
    return pd.read_sql_query(text(query), engine)


def create_maintenance_ticket(asset_id: int, issue_type: str, maintenance_date: str, status: str = "Scheduled") -> bool:
    engine = get_engine()
    with engine.begin() as conn:
        existing = conn.execute(
            text("""
            SELECT COUNT(*) FROM MAINTENANCE_RECORDS
            WHERE asset_id = :aid AND issue_type = :itype AND status IN ('Scheduled', 'In Progress')
            """),
            {"aid": asset_id, "itype": issue_type},
        ).scalar()
        if existing > 0:
            return False
        conn.execute(
            text("""
            INSERT INTO MAINTENANCE_RECORDS (asset_id, issue_type, maintenance_date, status)
            VALUES (:aid, :itype, :mdate, :st)
            """),
            {"aid": asset_id, "itype": issue_type, "mdate": maintenance_date, "st": status},
        )
    return True


def update_maintenance_ticket_status(maintenance_id: int, new_status: str) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE MAINTENANCE_RECORDS SET status = :st WHERE maintenance_id = :mid"),
            {"st": new_status, "mid": maintenance_id},
        )


def update_asset_status(asset_id: int, new_status: str) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE ASSETS SET status = :st WHERE asset_id = :aid"),
            {"st": new_status, "aid": asset_id},
        )


# ==================== MILESTONE 3 LOADERS & WRITERS ====================
def load_zone_occupancy(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    df = pd.read_sql_query(
        text("""
        SELECT timestamp, zone_name, zone_category, capacity, occupancy_count, active_visitors
        FROM ZONE_OCCUPANCY_TELEMETRY
        WHERE facility_id = :fid
        ORDER BY timestamp ASC
        """),
        engine,
        params={"fid": facility_id},
    )
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["utilization_pct"] = (df["occupancy_count"] / df["capacity"].clip(lower=1) * 100.0).round(1)
    return df


def load_access_control_logs(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    df = pd.read_sql_query(
        text("""
        SELECT log_id, timestamp, person_id, person_type, zone_name,
               entry_method, access_granted, cctv_event, severity, is_threat
        FROM ACCESS_CONTROL_LOGS
        WHERE facility_id = :fid
        ORDER BY timestamp DESC
        """),
        engine,
        params={"fid": facility_id},
    )
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_security_events(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    return pd.read_sql_query(
        text("SELECT * FROM SECURITY_EVENTS WHERE facility_id = :fid ORDER BY event_id DESC"),
        engine,
        params={"fid": facility_id},
    )


def save_security_events(facility_id: int, events: list[dict]) -> None:
    if not events:
        return
    engine = get_engine()
    with engine.begin() as conn:
        for ev in events:
            existing = conn.execute(
                text("SELECT COUNT(*) FROM SECURITY_EVENTS WHERE facility_id = :fid AND event_type = :et AND timestamp = :ts"),
                {"fid": facility_id, "et": ev["event_type"], "ts": ev["timestamp"]},
            ).scalar()
            if existing == 0:
                conn.execute(
                    text("INSERT INTO SECURITY_EVENTS (facility_id, event_type, severity, timestamp) VALUES (:fid, :et, :sev, :ts)"),
                    {"fid": facility_id, "et": ev["event_type"], "sev": ev["severity"], "ts": ev["timestamp"]},
                )


# ==================== MILESTONE 4 LOADERS & WRITERS ====================
def load_opex_ledger(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    return pd.read_sql_query(
        text("SELECT * FROM OPEX_LEDGER WHERE facility_id = :fid ORDER BY opex_id ASC"),
        engine,
        params={"fid": facility_id},
    )


def load_vendor_contracts(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    return pd.read_sql_query(
        text("SELECT * FROM VENDOR_CONTRACTS WHERE facility_id = :fid ORDER BY potential_savings_usd DESC"),
        engine,
        params={"fid": facility_id},
    )


def load_notification_log(facility_id: int = 1) -> pd.DataFrame:
    engine = get_engine()
    return pd.read_sql_query(
        text("SELECT * FROM NOTIFICATION_DISPATCH_LOG WHERE facility_id = :fid ORDER BY dispatch_id DESC"),
        engine,
        params={"fid": facility_id},
    )


def log_notification_dispatch(facility_id: int, channel: str, recipient: str, message: str, status: str = "Sent") -> None:
    engine = get_engine()
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    with engine.begin() as conn:
        conn.execute(
            text("""
            INSERT INTO NOTIFICATION_DISPATCH_LOG (facility_id, channel, recipient, message, status, dispatched_at)
            VALUES (:fid, :ch, :rec, :msg, :st, :ts)
            """),
            {"fid": facility_id, "ch": channel, "rec": recipient, "msg": message, "st": status, "ts": now_str},
        )


def save_cost_report(facility_id: int, category: str, amount: float, report_date: str) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        existing = conn.execute(
            text("SELECT COUNT(*) FROM COST_REPORTS WHERE facility_id = :fid AND category = :cat AND report_date = :rd"),
            {"fid": facility_id, "cat": category, "rd": report_date},
        ).scalar()
        if existing == 0:
            conn.execute(
                text("INSERT INTO COST_REPORTS (facility_id, category, amount, report_date) VALUES (:fid, :cat, :amt, :rd)"),
                {"fid": facility_id, "cat": category, "amt": round(float(amount), 2), "rd": report_date},
            )


# ==================== SHARED UTILITIES ====================
def fetch_table(table_name: str, limit: int = 250) -> pd.DataFrame:
    allowed = {
        "FACILITIES", "ASSETS", "ENERGY_USAGE", "OCCUPANCY_RECORDS",
        "MAINTENANCE_RECORDS", "SECURITY_EVENTS", "COST_REPORTS",
        "ALERTS", "IOT_HVAC_TELEMETRY", "FLOOR_TELEMETRY",
        "ASSET_IOT_TELEMETRY", "ASSET_LIFECYCLE",
        "ZONE_OCCUPANCY_TELEMETRY", "ACCESS_CONTROL_LOGS",
        "OPEX_LEDGER", "VENDOR_CONTRACTS", "NOTIFICATION_DISPATCH_LOG",
    }
    if table_name not in allowed:
        raise ValueError(f"Invalid table: {table_name}")
    engine = get_engine()
    return pd.read_sql_query(text(f"SELECT * FROM {table_name} LIMIT :lim"), engine, params={"lim": int(limit)})


def run_readonly_sql(sql_query: str, token: str) -> pd.DataFrame:
    if token != CONFIG.db_access_token:
        raise PermissionError("Invalid DB_ACCESS_TOKEN. Access denied.")
    cleaned = sql_query.strip().upper()
    if not cleaned.startswith("SELECT"):
        raise ValueError("Only read-only SELECT queries are permitted in the SQL Console.")
    engine = get_engine()
    return pd.read_sql_query(text(sql_query), engine)


def save_agent_alerts(facility_id: int, alerts: list[dict]) -> None:
    if not alerts:
        return
    engine = get_engine()
    with engine.begin() as conn:
        for a in alerts:
            existing = conn.execute(
                text("SELECT COUNT(*) FROM ALERTS WHERE facility_id = :fid AND alert_type = :atype"),
                {"fid": facility_id, "atype": a["alert_type"]},
            ).scalar()
            if existing == 0:
                conn.execute(
                    text("""
                    INSERT INTO ALERTS (facility_id, alert_type, severity, created_at)
                    VALUES (:fid, :atype, :sev, :cat)
                    """),
                    {"fid": facility_id, "atype": a["alert_type"], "sev": a["severity"], "cat": a["created_at"]},
                )


def append_live_telemetry_tick(row: dict, floor_rows: list[dict]) -> None:
    engine = get_engine()
    ts_str = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO ENERGY_USAGE (facility_id, timestamp, electricity_usage, water_usage) VALUES (1, :ts, :elec, :water)"),
            {"ts": ts_str, "elec": row["electricity_usage"], "water": row["water_usage"]},
        )
        conn.execute(
            text("""
            INSERT INTO IOT_HVAC_TELEMETRY (
                facility_id, timestamp, hvac_kw, lighting_kw, equipment_kw, other_kw,
                outdoor_temp_c, indoor_temp_c, hvac_cop, power_factor, occupancy_count,
                is_anomaly_actual, anomaly_reason
            ) VALUES (
                1, :ts, :hvac, :light, :equip, :other,
                :otemp, :itemp, :cop, :pf, :occ, :anom, :reason
            )
            """),
            {
                "ts": ts_str, "hvac": row["hvac_kw"], "light": row["lighting_kw"],
                "equip": row["equipment_kw"], "other": row["other_kw"],
                "otemp": row["outdoor_temp_c"], "itemp": row["indoor_temp_c"],
                "cop": row["hvac_cop"], "pf": row["power_factor"],
                "occ": row["occupancy_count"], "anom": row["is_anomaly_actual"],
                "reason": row["anomaly_reason"],
            },
        )
        conn.execute(
            text("INSERT INTO OCCUPANCY_RECORDS (facility_id, zone, occupancy_count, timestamp) VALUES (1, 'All Office Floors (1-10)', :occ, :ts)"),
            {"occ": row["occupancy_count"], "ts": ts_str},
        )
        for f in floor_rows:
            conn.execute(
                text("""
                INSERT INTO FLOOR_TELEMETRY (
                    facility_id, floor_name, department, timestamp,
                    hvac_kw, lighting_kw, equipment_kw, occupancy_count, temp_c
                ) VALUES (1, :fn, :dept, :ts, :hvac, :light, :equip, :occ, :temp)
                """),
                {
                    "fn": f["floor_name"], "dept": f["department"], "ts": ts_str,
                    "hvac": f["hvac_kw"], "light": f["lighting_kw"],
                    "equip": f["equipment_kw"], "occ": f["occupancy_count"], "temp": f["temp_c"],
                },
            )