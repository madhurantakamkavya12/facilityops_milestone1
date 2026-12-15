import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_occupancy_kpis(zone_df: pd.DataFrame, sec_df: pd.DataFrame) -> dict:
    # Latest timestamp building-wide snapshot
    latest_ts = zone_df["timestamp"].max()
    latest = zone_df[zone_df["timestamp"] == latest_ts]

    total_cap = int(latest["capacity"].sum())
    latest_occ = int(latest["occupancy_count"].sum())
    live_occ_rate = round(latest_occ / max(1, total_cap) * 100.0, 1)

    # Peak weekday daytime occupancy rate (representative metric like 73% in Page 5)
    day_df = zone_df[(zone_df["timestamp"].dt.hour.between(9, 17)) & (zone_df["timestamp"].dt.dayofweek < 5)]
    if not day_df.empty:
        bldg_hourly = day_df.groupby("timestamp")[["occupancy_count", "capacity"]].sum()
        avg_daytime_occ_rate = round(float((bldg_hourly["occupancy_count"] / bldg_hourly["capacity"]).mean() * 100.0), 1)
    else:
        avg_daytime_occ_rate = live_occ_rate

    # Zone category average business-hours utilization (matches Page 5: Office Floors, Meeting Rooms, Common Areas, Parking Areas)
    cat_source = day_df if not day_df.empty else zone_df
    cat_summary = (
        cat_source.groupby("zone_category")[["occupancy_count", "capacity"]]
        .mean()
        .reset_index()
    )
    cat_summary["utilization_pct"] = (cat_summary["occupancy_count"] / cat_summary["capacity"].clip(lower=1) * 100.0).round(1)
    zone_cat_dist = dict(zip(cat_summary["zone_category"], cat_summary["utilization_pct"]))

    # Active visitors (daily unique/sum during latest business window)
    active_visitors = int(day_df.groupby("timestamp")["active_visitors"].sum().iloc[-1]) if not day_df.empty else int(latest["active_visitors"].sum())

    # Overcrowding events (>90% capacity)
    overcrowded_events = zone_df[zone_df["utilization_pct"] >= 90.0].copy()

    # Security KPIs
    threats = sec_df[sec_df["is_threat"] == 1]
    security_events_cnt = len(threats)
    unauthorized_cnt = int((threats["access_granted"] == 0).sum())

    return {
        "live_occupancy_count": latest_occ,
        "total_capacity": total_cap,
        "live_occ_rate_pct": live_occ_rate,
        "daytime_occ_rate_pct": avg_daytime_occ_rate,
        "active_visitors": active_visitors,
        "overcrowding_count": len(overcrowded_events),
        "security_events_cnt": security_events_cnt,
        "unauthorized_cnt": unauthorized_cnt,
        "zone_category_dist": zone_cat_dist,
        "overcrowded_df": overcrowded_events.sort_values("timestamp", ascending=False),
    }


def analyze_zone_utilization_and_allocation(zone_df: pd.DataFrame) -> pd.DataFrame:
    day_df = zone_df[(zone_df["timestamp"].dt.hour.between(8, 18)) & (zone_df["timestamp"].dt.dayofweek < 5)]
    src = day_df if not day_df.empty else zone_df

    agg = (
        src.groupby(["zone_name", "zone_category", "capacity"])
        .agg(
            avg_occupancy=("occupancy_count", "mean"),
            peak_occupancy=("occupancy_count", "max"),
            avg_util_pct=("utilization_pct", "mean"),
            peak_util_pct=("utilization_pct", "max"),
            overcrowd_hours=("utilization_pct", lambda s: int((s >= 90.0).sum())),
        )
        .reset_index()
        .round(1)
    )

    def allocation_rec(r):
        if r["overcrowd_hours"] > 0 or r["peak_util_pct"] >= 95:
            return "Overcrowded Peak — Expand Overflow / Stagger Bookings"
        if r["avg_util_pct"] < 30:
            return "Underutilized — Consolidate & Set Back HVAC/Lights"
        return "Optimal Space Utilization"

    agg["allocation_recommendation"] = agg.apply(allocation_rec, axis=1)
    return agg.sort_values("avg_util_pct", ascending=False).reset_index(drop=True)


def forecast_building_occupancy(zone_df: pd.DataFrame, horizon_hours: int = 48) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Trains GradientBoostingRegressor on total building occupancy with cyclical + lag features.
    Validates on chronological 20% holdout split to verify Occupancy Forecasting Accuracy >= 80%.
    """
    bldg = (
        zone_df.groupby("timestamp")[["occupancy_count", "capacity"]]
        .sum()
        .reset_index()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    bldg["lag_1h"] = bldg["occupancy_count"].shift(1).bfill()
    bldg["lag_24h"] = bldg["occupancy_count"].shift(24).bfill()

    def make_feats(frame: pd.DataFrame) -> pd.DataFrame:
        h = frame["timestamp"].dt.hour
        dow = frame["timestamp"].dt.dayofweek
        return pd.DataFrame({
            "hour_sin": np.sin(2 * np.pi * h / 24.0),
            "hour_cos": np.cos(2 * np.pi * h / 24.0),
            "dow_sin": np.sin(2 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * dow / 7.0),
            "is_weekend": (dow >= 5).astype(int),
            "lag_1h": frame["lag_1h"].values,
            "lag_24h": frame["lag_24h"].values,
        })

    X = make_feats(bldg)
    y = bldg["occupancy_count"].values

    split_idx = int(len(bldg) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = GradientBoostingRegressor(n_estimators=160, max_depth=4, learning_rate=0.07, random_state=42)
    model.fit(X_train, y_train)
    y_pred = np.clip(model.predict(X_test), 0, bldg["capacity"].max())

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    # WAPE-based Forecast Accuracy (%) — standard metric safe for zero-occupancy night hours
    wape = float(np.sum(np.abs(y_test - y_pred)) / max(1.0, np.sum(y_test)))
    forecast_accuracy_pct = round(max(0.0, (1.0 - wape) * 100.0), 2)

    val_df = pd.DataFrame({
        "timestamp": bldg["timestamp"].iloc[split_idx:].values,
        "actual_occupancy": y_test,
        "predicted_occupancy": np.round(y_pred, 0),
    })

    # Refit on all data for 48-hour recursive forecast
    model.fit(X, y)
    history = list(bldg["occupancy_count"].values)
    last_ts = bldg["timestamp"].max()
    future_rows = []
    residual_std = float(np.std(y_test - y_pred))

    for step in range(1, horizon_hours + 1):
        fts = last_ts + pd.Timedelta(hours=step)
        lag1 = history[-1]
        lag24 = history[-24] if len(history) >= 24 else history[0]
        row_df = pd.DataFrame([{"timestamp": fts, "lag_1h": lag1, "lag_24h": lag24}])
        pred = float(np.clip(model.predict(make_feats(row_df))[0], 0, bldg["capacity"].max()))
        history.append(pred)
        future_rows.append({
            "timestamp": fts,
            "predicted_occupancy": round(pred, 0),
            "lower_bound": round(max(0.0, pred - 1.64 * residual_std), 0),
            "upper_bound": round(min(float(bldg["capacity"].max()), pred + 1.64 * residual_std), 0),
        })

    metrics = {
        "forecast_accuracy_pct": forecast_accuracy_pct,
        "mae": round(mae, 1),
        "rmse": round(rmse, 1),
        "r2_pct": round(r2 * 100.0, 2),
    }
    return val_df, pd.DataFrame(future_rows), metrics