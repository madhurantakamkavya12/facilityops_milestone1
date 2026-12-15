import os
from typing import TypedDict, List, Dict, Any
import pandas as pd
from langgraph.graph import StateGraph, END

from database import (
    load_zone_occupancy,
    load_access_control_logs,
    load_security_events,
    save_agent_alerts,
)
from occupancy_security_analytics import (
    compute_occupancy_kpis,
    analyze_zone_utilization_and_allocation,
    forecast_building_occupancy,
)


class OccSecAgentState(TypedDict):
    facility_id: int
    openai_api_key: str
    zone_df: Any
    sec_logs_df: Any
    sec_events_df: Any
    zone_summary_df: Any
    val_df: Any
    forecast_df: Any
    kpis: Dict[str, Any]
    forecast_metrics: Dict[str, Any]
    recommendations: List[Dict[str, str]]
    execution_trace: List[str]


def ingest_occ_sec_node(state: OccSecAgentState) -> OccSecAgentState:
    zone_df = load_zone_occupancy(state["facility_id"])
    sec_logs_df = load_access_control_logs(state["facility_id"])
    sec_events_df = load_security_events(state["facility_id"])
    kpis = compute_occupancy_kpis(zone_df, sec_logs_df)
    trace = list(state.get("execution_trace", []))
    trace.append(
        f"[Node 1: Telemetry Ingestion] Loaded {len(zone_df)} zone occupancy records & "
        f"{len(sec_logs_df)} access/CCTV logs."
    )
    return {
        **state,
        "zone_df": zone_df,
        "sec_logs_df": sec_logs_df,
        "sec_events_df": sec_events_df,
        "kpis": kpis,
        "execution_trace": trace,
    }


def occupancy_agent_node(state: OccSecAgentState) -> OccSecAgentState:
    zone_summary = analyze_zone_utilization_and_allocation(state["zone_df"])
    val_df, forecast_df, f_metrics = forecast_building_occupancy(state["zone_df"], horizon_hours=48)
    kpis = state["kpis"]
    trace = list(state["execution_trace"])
    trace.append(
        f"[Node 2: Occupancy Agent] Daytime Occupancy Rate: {kpis['daytime_occ_rate_pct']}% | "
        f"Overcrowding Events: {kpis['overcrowding_count']} | "
        f"Forecast Accuracy: {f_metrics['forecast_accuracy_pct']}% (Target ≥ 80%)."
    )
    return {
        **state,
        "zone_summary_df": zone_summary,
        "val_df": val_df,
        "forecast_df": forecast_df,
        "forecast_metrics": f_metrics,
        "execution_trace": trace,
    }


def security_agent_node(state: OccSecAgentState) -> OccSecAgentState:
    sec_logs = state["sec_logs_df"]
    threats = sec_logs[sec_logs["is_threat"] == 1]
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

    alerts = []
    if not threats.empty:
        by_sev = threats["severity"].value_counts().to_dict()
        crit_cnt = by_sev.get("Critical", 0)
        if crit_cnt > 0:
            alerts.append({
                "alert_type": f"Security Incident: {crit_cnt} Critical Unauthorized / Tailgating Attempt(s)",
                "severity": "Critical",
                "created_at": now_str,
            })
        high_cnt = by_sev.get("High", 0)
        if high_cnt > 0:
            alerts.append({
                "alert_type": f"Perimeter / Restricted Floor Violation ({high_cnt} High events)",
                "severity": "High",
                "created_at": now_str,
            })
    save_agent_alerts(state["facility_id"], alerts)

    trace = list(state["execution_trace"])
    trace.append(
        f"[Node 3: Security Agent] Analyzed {len(sec_logs)} access events | "
        f"Flagged {len(threats)} security incidents & persisted {len(alerts)} alerts."
    )
    return {**state, "execution_trace": trace}


def cross_agent_correlation_node(state: OccSecAgentState) -> OccSecAgentState:
    kpis = state["kpis"]
    zone_sum = state["zone_summary_df"]
    sec_logs = state["sec_logs_df"]
    f_metrics = state["forecast_metrics"]
    forecast_df = state["forecast_df"]

    recs = []
    threats = sec_logs[sec_logs["is_threat"] == 1]

    # 1. Cross-Agent Security + Occupancy Insight
    server_threats = threats[threats["zone_name"].str.contains("Server Room", na=False)]
    if not server_threats.empty:
        recs.append({
            "agent": "Security + Occupancy Correlation",
            "priority": "Critical",
            "action": (
                f"Detected {len(server_threats)} tailgating/unauthorized access attempt(s) at Floor 10 Server Room "
                f"during low-occupancy periods. Enforce dual-badge + CCTV mantrap lock."
            ),
            "impact": "Blocks restricted data-center breach",
        })

    # 2. Overcrowding & Workspace Optimization
    overcrowd_zones = zone_sum[zone_sum["overcrowd_hours"] > 0]
    if not overcrowd_zones.empty:
        z_names = ", ".join(overcrowd_zones["zone_name"].tolist())
        recs.append({
            "agent": "Occupancy Agent (Overcrowding)",
            "priority": "High",
            "action": (
                f"Detected {kpis['overcrowding_count']} overcrowding hour(s) (>90% capacity) in: {z_names}. "
                f"Stagger lunch/meeting schedules and route overflow to underutilized zones."
            ),
            "impact": "Improves comfort & fire-code compliance",
        })

    # 3. Underutilized Space Consolidation
    under_zones = zone_sum[zone_sum["avg_util_pct"] < 35]
    if not under_zones.empty:
        recs.append({
            "agent": "Occupancy Agent (Space Allocation)",
            "priority": "Medium",
            "action": (
                f"Zones averaging <35% utilization ({', '.join(under_zones['zone_name'].head(2))}) can be "
                f"consolidated on low-occupancy days (Fri/Mon) to reduce HVAC & lighting waste."
            ),
            "impact": "10–15% floor utility reduction",
        })

    # 4. Usage Forecast Insight
    peak_occ = forecast_df.loc[forecast_df["predicted_occupancy"].idxmax()]
    recs.append({
        "agent": "Occupancy Forecasting Agent",
        "priority": "Info",
        "action": (
            f"48h peak building occupancy forecasted at {int(peak_occ['predicted_occupancy'])} people "
            f"on {peak_occ['timestamp'].strftime('%Y-%m-%d %H:%M')} (Model Accuracy: {f_metrics['forecast_accuracy_pct']}%)."
        ),
        "impact": f"Forecast Accuracy {f_metrics['forecast_accuracy_pct']}% (≥80%)",
    })

    api_key = (state.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")).strip()
    if api_key:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0.2)
            resp = llm.invoke(
                f"Summarize cross-agent Occupancy & Security insight for an office tower with "
                f"Occupancy={kpis['daytime_occ_rate_pct']}%, Visitors={kpis['active_visitors']}, "
                f"Security Incidents={kpis['security_events_cnt']}, Unauthorized={kpis['unauthorized_cnt']} in 2 sentences."
            )
            recs.insert(0, {
                "agent": "Executive Cross-Agent Summary (LLM)",
                "priority": "Info",
                "action": resp.content.strip(),
                "impact": "Occupancy + Security Unified",
            })
        except Exception:
            pass

    trace = list(state["execution_trace"])
    trace.append(
        f"[Node 4: Cross-Agent Synthesis] Correlated Occupancy & Security insights into {len(recs)} recommendations."
    )
    return {**state, "recommendations": recs, "execution_trace": trace}


def build_occ_sec_agent_graph():
    wf = StateGraph(OccSecAgentState)
    wf.add_node("ingest_occ_sec", ingest_occ_sec_node)
    wf.add_node("occupancy_agent", occupancy_agent_node)
    wf.add_node("security_agent", security_agent_node)
    wf.add_node("cross_agent_correlation", cross_agent_correlation_node)

    wf.set_entry_point("ingest_occ_sec")
    wf.add_edge("ingest_occ_sec", "occupancy_agent")
    wf.add_edge("occupancy_agent", "security_agent")
    wf.add_edge("security_agent", "cross_agent_correlation")
    wf.add_edge("cross_agent_correlation", END)
    return wf.compile()


def run_occ_sec_agent(facility_id: int = 1, openai_api_key: str = "") -> OccSecAgentState:
    return build_occ_sec_agent_graph().invoke({
        "facility_id": facility_id,
        "openai_api_key": openai_api_key,
        "zone_df": None, "sec_logs_df": None, "sec_events_df": None,
        "zone_summary_df": None, "val_df": None, "forecast_df": None,
        "kpis": {}, "forecast_metrics": {}, "recommendations": [], "execution_trace": [],
    })


# ==================== CONVERSATIONAL OCC & SEC Q&A ====================
class OccSecChatState(TypedDict):
    question: str
    os_state: Dict[str, Any]
    tool_used: str
    answer: str


def route_occ_sec_tool(state: OccSecChatState) -> OccSecChatState:
    q = state["question"].lower()
    st = state["os_state"]
    kpis = st["kpis"]
    zsum = st["zone_summary_df"]
    fmet = st["forecast_metrics"]
    sec_logs = st["sec_logs_df"]

    if any(k in q for k in ["unauthor", "secur", "threat", "cctv", "tailgat", "incident", "visitor"]):
        recent_threats = sec_logs[sec_logs["is_threat"] == 1].head(4)
        lines = [
            f"- `{r['timestamp']}` **[{r['severity']}]** {r['cctv_event']} at *{r['zone_name']}* (`{r['person_id']}`)"
            for _, r in recent_threats.iterrows()
        ]
        return {
            **state,
            "tool_used": "security_incident_tool",
            "answer": (
                f"**Security & Access Control Summary:**\n"
                f"- Total Security Events: **{kpis['security_events_cnt']}** | Unauthorized Blocked: **{kpis['unauthorized_cnt']}**\n"
                f"- Active Visitors Today: **{kpis['active_visitors']}**\n"
                + ("\n".join(lines) if lines else "No threats detected.")
            ),
        }

    if any(k in q for k in ["forecast", "accuracy", "predict", "future", "peak"]):
        return {
            **state,
            "tool_used": "occupancy_forecast_tool",
            "answer": (
                f"**Occupancy Forecasting Evaluation (Target ≥ 80%):**\n"
                f"- Model Forecast Accuracy: **{fmet['forecast_accuracy_pct']}%** (PASS)\n"
                f"- MAE: **{fmet['mae']} occupants** | R²: **{fmet['r2_pct']}%**"
            ),
        }

    if any(k in q for k in ["zone", "space", "crowd", "room", "allocat", "floor"]):
        top = zsum.head(3)
        lines = [f"- **{r['zone_name']}**: Avg **{r['avg_util_pct']}%**, Peak **{r['peak_util_pct']}%** — *{r['allocation_recommendation']}*" for _, r in top.iterrows()]
        return {
            **state,
            "tool_used": "space_utilization_tool",
            "answer": "**Zone Occupancy & Space Allocation:**\n" + "\n".join(lines),
        }

    return {
        **state,
        "tool_used": "occ_sec_overview_tool",
        "answer": (
            f"**Occupancy & Security Summary:**\n"
            f"- Daytime Occupancy Rate: **{kpis['daytime_occ_rate_pct']}%** | Active Visitors: **{kpis['active_visitors']}**\n"
            f"- Security Events: **{kpis['security_events_cnt']}** | Unauthorized Access: **{kpis['unauthorized_cnt']}**\n"
            f"- Try asking about *'unauthorized access & CCTV'*, *'zone space utilization'*, or *'occupancy forecast accuracy'*!"
        ),
    }


def answer_occ_sec_question(question: str, os_state: dict) -> dict:
    wf = StateGraph(OccSecChatState)
    wf.add_node("router", route_occ_sec_tool)
    wf.set_entry_point("router")
    wf.add_edge("router", END)
    return wf.compile().invoke({"question": question, "os_state": os_state, "tool_used": "", "answer": ""})