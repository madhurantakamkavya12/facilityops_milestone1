import os
from typing import TypedDict, List, Dict, Any
import pandas as pd
from langgraph.graph import StateGraph, END

from database import (
    load_asset_catalog,
    load_asset_telemetry,
    load_maintenance_records,
    create_maintenance_ticket,
    update_asset_status,
    save_agent_alerts,
)
from maintenance_analytics import (
    compute_asset_health_scores,
    train_and_predict_failures,
    compute_maintenance_kpis,
)


class MaintenanceAgentState(TypedDict):
    facility_id: int
    openai_api_key: str
    catalog_df: Any
    telemetry_df: Any
    scored_df: Any
    tickets_df: Any
    kpis: Dict[str, Any]
    ml_metrics: Dict[str, Any]
    new_tickets_created: int
    recommendations: List[Dict[str, str]]
    execution_trace: List[str]


def ingest_asset_telemetry_node(state: MaintenanceAgentState) -> MaintenanceAgentState:
    catalog_df = load_asset_catalog(state["facility_id"])
    telemetry_df = load_asset_telemetry()
    tickets_df = load_maintenance_records()
    trace = list(state.get("execution_trace", []))
    trace.append(
        f"[Node 1: Asset Telemetry Ingestion] Loaded {len(catalog_df)} office assets and "
        f"{len(telemetry_df)} multi-sensor readings."
    )
    return {
        **state,
        "catalog_df": catalog_df,
        "telemetry_df": telemetry_df,
        "tickets_df": tickets_df,
        "execution_trace": trace,
    }


def compute_health_scores_node(state: MaintenanceAgentState) -> MaintenanceAgentState:
    health_df = compute_asset_health_scores(state["catalog_df"], state["telemetry_df"])
    trace = list(state["execution_trace"])
    crit = int((health_df["condition_band"] == "Critical").sum())
    warn = int((health_df["condition_band"] == "Warning").sum())
    trace.append(
        f"[Node 2: Equipment Health Scoring] Scored {len(health_df)} assets | "
        f"Critical: {crit} | Warning: {warn} | Avg Health: {health_df['health_score'].mean():.1f}/100."
    )
    return {**state, "scored_df": health_df, "execution_trace": trace}


def predict_failures_node(state: MaintenanceAgentState) -> MaintenanceAgentState:
    scored_df, ml_metrics = train_and_predict_failures(state["telemetry_df"], state["scored_df"])
    trace = list(state["execution_trace"])
    high_risk = int((scored_df["failure_risk_7d_pct"] >= 50.0).sum())
    trace.append(
        f"[Node 3: ML Failure & RUL Prediction] RandomForest Accuracy: {ml_metrics['accuracy']}% | "
        f"Predicted High-Risk Assets (≥50%): {high_risk}."
    )
    return {**state, "scored_df": scored_df, "ml_metrics": ml_metrics, "execution_trace": trace}


def schedule_work_orders_node(state: MaintenanceAgentState) -> MaintenanceAgentState:
    scored_df = state["scored_df"]
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    created_count = 0
    alerts = []

    for _, row in scored_df.iterrows():
        aid = int(row["asset_id"])
        band = row["condition_band"]
        update_asset_status(aid, "Critical" if band == "Critical" else "Warning" if band == "Warning" else "Operational")

        if band in ["Critical", "Warning"] or row["failure_risk_7d_pct"] >= 50.0:
            issue = (
                f"Predictive Alert: {row['asset_name']} ({band}, "
                f"Health {row['health_score']}, Risk {row['failure_risk_7d_pct']}%)"
            )
            created = create_maintenance_ticket(
                asset_id=aid,
                issue_type=issue,
                maintenance_date=row["recommended_service_date"],
                status="Scheduled",
            )
            if created:
                created_count += 1
            alerts.append({
                "alert_type": f"Maintenance Risk: {row['asset_name']} (RUL {row['rul_days']}d)",
                "severity": "Critical" if band == "Critical" else "High",
                "created_at": now_str,
            })

    save_agent_alerts(state["facility_id"], alerts)
    tickets_df = load_maintenance_records()
    kpis = compute_maintenance_kpis(scored_df, tickets_df)

    trace = list(state["execution_trace"])
    trace.append(
        f"[Node 4: Automated Work Orders & Alerts] Auto-generated {created_count} new ticket(s) in "
        f"MAINTENANCE_RECORDS & logged {len(alerts)} predictive alerts."
    )
    return {
        **state,
        "tickets_df": tickets_df,
        "kpis": kpis,
        "new_tickets_created": created_count,
        "execution_trace": trace,
    }


def generate_maintenance_recommendations_node(state: MaintenanceAgentState) -> MaintenanceAgentState:
    scored_df = state["scored_df"]
    kpis = state["kpis"]
    recs = []

    for _, r in scored_df[scored_df["condition_band"].isin(["Critical", "Warning"])].iterrows():
        recs.append({
            "asset": f"{r['asset_name']} ({r['location_floor']})",
            "priority": "Critical" if r["condition_band"] == "Critical" else "High",
            "action": (
                f"Health Score: {r['health_score']}/100 | 7d Failure Risk: {r['failure_risk_7d_pct']}% | "
                f"Est. RUL: {r['rul_days']} days. Sensor snapshot: Vibration={r['vibration_mm_s']} mm/s, "
                f"Temp={r['motor_temp_c']}°C, Pressure={r['pressure_psi']} PSI. {r['recommended_action']} "
                f"by {r['recommended_service_date']}."
            ),
            "impact": f"Avoids ${r['replacement_cost_usd']*0.18:,.0f} emergency repair",
        })

    # Lifecycle replacement insight
    aging = scored_df[scored_df["life_used_pct"] >= 60.0]
    if not aging.empty:
        top_old = aging.sort_values("life_used_pct", ascending=False).iloc[0]
        recs.append({
            "asset": f"Lifecycle Planning: {top_old['asset_name']}",
            "priority": "Medium",
            "action": (
                f"Asset has reached {top_old['life_used_pct']}% of expected {top_old['expected_lifespan_yrs']}-yr lifespan "
                f"({top_old['remaining_life_yrs']} yrs remaining). Plan CapEx replacement budget (${top_old['replacement_cost_usd']:,.0f})."
            ),
            "impact": f"{kpis['downtime_reduction_pct']}% downtime reduction",
        })

    api_key = (state.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")).strip()
    if api_key:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0.2)
            top_names = list(scored_df.head(3)["asset_name"])
            resp = llm.invoke(
                f"Summarize predictive maintenance priority for an office building monitoring {kpis['assets_monitored']} assets, "
                f"avg health={kpis['avg_health_score']}, top at-risk={top_names} in 2 sentences."
            )
            recs.insert(0, {
                "asset": "AI Maintenance Director Summary (LLM)",
                "priority": "Info",
                "action": resp.content.strip(),
                "impact": f"{kpis['predicted_failures']} risks tracked",
            })
        except Exception:
            pass

    trace = list(state["execution_trace"])
    trace.append(f"[Node 5: Maintenance Recommendations] Produced {len(recs)} technician & lifecycle recommendations.")
    return {**state, "recommendations": recs, "execution_trace": trace}


def build_maintenance_agent_graph():
    wf = StateGraph(MaintenanceAgentState)
    wf.add_node("ingest_asset_telemetry", ingest_asset_telemetry_node)
    wf.add_node("compute_health_scores", compute_health_scores_node)
    wf.add_node("predict_failures", predict_failures_node)
    wf.add_node("schedule_work_orders", schedule_work_orders_node)
    wf.add_node("generate_recommendations", generate_maintenance_recommendations_node)

    wf.set_entry_point("ingest_asset_telemetry")
    wf.add_edge("ingest_asset_telemetry", "compute_health_scores")
    wf.add_edge("compute_health_scores", "predict_failures")
    wf.add_edge("predict_failures", "schedule_work_orders")
    wf.add_edge("schedule_work_orders", "generate_recommendations")
    wf.add_edge("generate_recommendations", END)
    return wf.compile()


def run_maintenance_agent(facility_id: int = 1, openai_api_key: str = "") -> MaintenanceAgentState:
    graph = build_maintenance_agent_graph()
    return graph.invoke({
        "facility_id": facility_id,
        "openai_api_key": openai_api_key,
        "catalog_df": None, "telemetry_df": None, "scored_df": None, "tickets_df": None,
        "kpis": {}, "ml_metrics": {}, "new_tickets_created": 0,
        "recommendations": [], "execution_trace": [],
    })


# ==================== CONVERSATIONAL MAINTENANCE Q&A ====================
class MaintChatState(TypedDict):
    question: str
    m_state: Dict[str, Any]
    tool_used: str
    answer: str


def route_maint_tool(state: MaintChatState) -> MaintChatState:
    q = state["question"].lower()
    ms = state["m_state"]
    scored = ms["scored_df"]
    kpis = ms["kpis"]
    tickets = ms["tickets_df"]

    if any(k in q for k in ["critical", "fail", "risk", "worst", "health", "rul"]):
        top3 = scored.head(3)
        lines = [
            f"- **{r['asset_name']}** ({r['condition_band']}): Health **{r['health_score']}/100**, "
            f"7d Risk **{r['failure_risk_7d_pct']}%**, RUL **{r['rul_days']} days**"
            for _, r in top3.iterrows()
        ]
        return {**state, "tool_used": "failure_risk_tool", "answer": "**Highest-Risk Office Assets:**\n" + "\n".join(lines)}

    if any(k in q for k in ["ticket", "work order", "schedule", "calendar", "open"]):
        open_t = tickets[tickets["status"].isin(["Scheduled", "In Progress"])].head(5)
        lines = [f"- `#{r['maintenance_id']}` **{r['asset_name']}** — {r['issue_type']} (`{r['maintenance_date']}`, *{r['status']}*)" for _, r in open_t.iterrows()]
        return {**state, "tool_used": "work_order_tracker_tool", "answer": "**Active Maintenance Work Orders:**\n" + ("\n".join(lines) if lines else "No open tickets.")}

    if any(k in q for k in ["lifecycle", "replace", "old", "age", "cost"]):
        aging = scored.sort_values("life_used_pct", ascending=False).head(3)
        lines = [f"- **{r['asset_name']}**: {r['life_used_pct']}% lifespan used ({r['remaining_life_yrs']} yrs left, Est. Replace ${r['replacement_cost_usd']:,.0f})" for _, r in aging.iterrows()]
        return {**state, "tool_used": "asset_lifecycle_tool", "answer": "**Asset Lifecycle Watchlist:**\n" + "\n".join(lines)}

    return {
        **state,
        "tool_used": "maintenance_kpi_tool",
        "answer": (
            f"**Predictive Maintenance Summary:**\n"
            f"- Assets Monitored: **{kpis['assets_monitored']}** | Avg Health: **{kpis['avg_health_score']}/100**\n"
            f"- Critical: **{kpis['critical_count']}** | Warning: **{kpis['warning_count']}** | Open Work Orders: **{kpis['open_tickets']}**\n"
            f"- Try asking about *'critical assets & RUL'*, *'open work orders'*, or *'asset lifecycle'*!"
        ),
    }


def answer_maintenance_question(question: str, m_state: dict) -> dict:
    wf = StateGraph(MaintChatState)
    wf.add_node("router", route_maint_tool)
    wf.set_entry_point("router")
    wf.add_edge("router", END)
    return wf.compile().invoke({"question": question, "m_state": m_state, "tool_used": "", "answer": ""})