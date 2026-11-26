import os
from typing import TypedDict, List, Dict, Any
import pandas as pd
from langgraph.graph import StateGraph, END

from database import load_merged_energy_data, load_floor_telemetry, save_agent_alerts
from analytics import (
    compute_kpis,
    detect_energy_anomalies,
    analyze_hvac_and_lighting,
    analyze_floor_efficiency,
    forecast_energy_demand,
)


class EnergyAgentState(TypedDict):
    facility_id: int
    contamination: float
    openai_api_key: str
    raw_df: Any
    floor_df: Any
    analyzed_df: Any
    floor_summary_df: Any
    forecast_df: Any
    kpis: Dict[str, Any]
    eval_metrics: Dict[str, Any]
    hvac_lighting_audit: Dict[str, Any]
    recommendations: List[Dict[str, str]]
    alerts_generated: List[Dict[str, str]]
    execution_trace: List[str]


def ingest_telemetry_node(state: EnergyAgentState) -> EnergyAgentState:
    df = load_merged_energy_data(facility_id=state["facility_id"])
    floor_df = load_floor_telemetry(facility_id=state["facility_id"])
    kpis = compute_kpis(df)
    floor_summary = analyze_floor_efficiency(floor_df)
    trace = list(state.get("execution_trace", []))
    trace.append(
        f"[Node 1: Telemetry Ingestion] Loaded {len(df)} building hours & {len(floor_df)} floor records | "
        f"Total: {kpis['total_mwh']} MWh | Current Load: {kpis['current_kw']} kW."
    )
    return {
        **state,
        "raw_df": df,
        "floor_df": floor_df,
        "floor_summary_df": floor_summary,
        "kpis": kpis,
        "execution_trace": trace,
    }


def anomaly_detection_node(state: EnergyAgentState) -> EnergyAgentState:
    analyzed_df, eval_metrics = detect_energy_anomalies(
        state["raw_df"], contamination=state.get("contamination", 0.06)
    )
    trace = list(state["execution_trace"])
    trace.append(
        f"[Node 2: Hybrid Anomaly Detection] Flagged {eval_metrics.get('detected_anomalies', 0)} events | "
        f"Accuracy: {eval_metrics.get('accuracy', 'N/A')}% | F1: {eval_metrics.get('f1_score', 'N/A')}%."
    )
    return {**state, "analyzed_df": analyzed_df, "eval_metrics": eval_metrics, "execution_trace": trace}


def hvac_lighting_audit_node(state: EnergyAgentState) -> EnergyAgentState:
    audit = analyze_hvac_and_lighting(state["analyzed_df"])
    trace = list(state["execution_trace"])
    trace.append(
        f"[Node 3: HVAC & Lighting Audit] Avg COP: {audit['avg_cop']} | Low-COP hours: {audit['low_cop_hours']} | "
        f"After-hours lighting waste: {audit['excess_lighting_kwh']} kWh."
    )
    return {**state, "hvac_lighting_audit": audit, "execution_trace": trace}


def demand_forecast_node(state: EnergyAgentState) -> EnergyAgentState:
    forecast_df = forecast_energy_demand(state["analyzed_df"], horizon_hours=48)
    trace = list(state["execution_trace"])
    trace.append(
        f"[Node 4: Demand Forecasting] 48h Peak Prediction: {forecast_df['predicted_kwh'].max():.1f} kWh."
    )
    return {**state, "forecast_df": forecast_df, "execution_trace": trace}


def recommendation_engine_node(state: EnergyAgentState) -> EnergyAgentState:
    kpis = state["kpis"]
    audit = state["hvac_lighting_audit"]
    analyzed_df = state["analyzed_df"]
    floor_summary = state["floor_summary_df"]
    forecast_df = state["forecast_df"]

    anomalies = analyzed_df[analyzed_df["is_anomaly_pred"] == 1]
    cause_counts = anomalies["predicted_cause"].value_counts().to_dict()

    recommendations = []
    alerts = []
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

    # Top consuming floor insight
    if floor_summary is not None and not floor_summary.empty:
        top_floor = floor_summary.iloc[0]
        recommendations.append({
            "category": f"Floor-Level Hotspot ({top_floor['floor_name']})",
            "priority": "High",
            "action": (
                f"{top_floor['floor_name']} ({top_floor['department']}) is the #1 consumer at "
                f"{top_floor['total_kwh']:,.0f} kWh (${top_floor['est_cost_usd']:,.2f}). "
                f"Inspect dampers & zone scheduling on this floor."
            ),
            "estimated_savings": "Up to 12% floor load reduction",
        })

    if audit["low_cop_hours"] > 0 or audit["avg_cop"] < 3.6:
        recommendations.append({
            "category": "HVAC Chiller Efficiency",
            "priority": "High",
            "action": (
                f"Service Chiller Plant AHU-02 (Floor 7 Zone): detected {audit['low_cop_hours']} hours with COP < 2.8 "
                f"and {audit['excess_hvac_kwh']} kWh of after-hours HVAC drift."
            ),
            "estimated_savings": f"${audit['hvac_savings_usd']:.2f} / period",
        })
        alerts.append({"alert_type": f"HVAC Efficiency Degradation ({audit['low_cop_hours']} hrs <2.8 COP)", "severity": "High", "created_at": now_str})

    if audit["excess_lighting_kwh"] > 50:
        recommendations.append({
            "category": "Lighting Schedule Optimization",
            "priority": "Medium",
            "action": (
                f"Enable occupancy-sensor auto-shutoff on Floors 1–10 after 19:00 and weekends to eliminate "
                f"{audit['excess_lighting_kwh']} kWh of after-hours lighting waste."
            ),
            "estimated_savings": f"${audit['lighting_savings_usd']:.2f} / period",
        })
        alerts.append({"alert_type": f"After-Hours Lighting Wastage ({audit['excess_lighting_kwh']} kWh)", "severity": "Medium", "created_at": now_str})

    water_spikes = cause_counts.get("Water Surge / Potential Leak", 0)
    if water_spikes > 0:
        recommendations.append({
            "category": "Water Leak Detection",
            "priority": "Critical",
            "action": f"Dispatch plumbing inspection: {water_spikes} abnormal water flow surge(s) detected on Main Booster Pump.",
            "estimated_savings": "Prevents water loss & equipment damage",
        })
        alerts.append({"alert_type": f"Water Surge / Leak Detected ({water_spikes} events)", "severity": "Critical", "created_at": now_str})

    peak_row = forecast_df.loc[forecast_df["predicted_kwh"].idxmax()]
    recommendations.append({
        "category": "Peak Demand Shaving",
        "priority": "Medium",
        "action": (
            f"Pre-cool building zones between 07:00–09:00 prior to forecasted peak of "
            f"{peak_row['predicted_kwh']} kWh at {peak_row['timestamp'].strftime('%Y-%m-%d %H:%M')}."
        ),
        "estimated_savings": "~10% peak demand charge savings",
    })

    api_key = (state.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")).strip()
    if api_key:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0.2)
            resp = llm.invoke(
                f"Summarize executive energy action for an office tower with {kpis['total_mwh']} MWh total, "
                f"efficiency={kpis['efficiency_score']}%, COP={kpis['avg_hvac_cop']}, anomalies={cause_counts} in 2 sentences."
            )
            recommendations.insert(0, {
                "category": "AI Executive Synthesis (LLM)",
                "priority": "Info",
                "action": resp.content.strip(),
                "estimated_savings": f"{kpis['total_carbon_tons']} tCO2e tracked",
            })
        except Exception:
            pass

    save_agent_alerts(state["facility_id"], alerts)
    trace = list(state["execution_trace"])
    trace.append(f"[Node 5: Recommendation & Alert Engine] Generated {len(recommendations)} insights & logged {len(alerts)} DB alerts.")

    return {
        **state,
        "recommendations": recommendations,
        "alerts_generated": alerts,
        "execution_trace": trace,
    }


def build_energy_agent_graph():
    wf = StateGraph(EnergyAgentState)
    wf.add_node("ingest_telemetry", ingest_telemetry_node)
    wf.add_node("detect_anomalies", anomaly_detection_node)
    wf.add_node("audit_hvac_lighting", hvac_lighting_audit_node)
    wf.add_node("forecast_demand", demand_forecast_node)
    wf.add_node("generate_recommendations", recommendation_engine_node)

    wf.set_entry_point("ingest_telemetry")
    wf.add_edge("ingest_telemetry", "detect_anomalies")
    wf.add_edge("detect_anomalies", "audit_hvac_lighting")
    wf.add_edge("audit_hvac_lighting", "forecast_demand")
    wf.add_edge("forecast_demand", "generate_recommendations")
    wf.add_edge("generate_recommendations", END)
    return wf.compile()


def run_energy_agent(facility_id: int = 1, contamination: float = 0.06, openai_api_key: str = "") -> EnergyAgentState:
    graph = build_energy_agent_graph()
    return graph.invoke({
        "facility_id": facility_id,
        "contamination": contamination,
        "openai_api_key": openai_api_key,
        "raw_df": None, "floor_df": None, "analyzed_df": None,
        "floor_summary_df": None, "forecast_df": None,
        "kpis": {}, "eval_metrics": {}, "hvac_lighting_audit": {},
        "recommendations": [], "alerts_generated": [], "execution_trace": [],
    })


# ==================== CONVERSATIONAL LANGGRAPH Q&A AGENT ====================
class ChatState(TypedDict):
    question: str
    agent_state: Dict[str, Any]
    openai_api_key: str
    tool_used: str
    answer: str


def route_and_execute_tool(state: ChatState) -> ChatState:
    q = state["question"].lower()
    st_data = state["agent_state"]
    kpis = st_data["kpis"]
    audit = st_data["hvac_lighting_audit"]
    eval_m = st_data["eval_metrics"]
    df = st_data["analyzed_df"]
    floor_sum = st_data["floor_summary_df"]
    forecast_df = st_data["forecast_df"]

    if any(k in q for k in ["floor", "zone", "department", "where"]):
        top3 = floor_sum.head(3)
        lines = [f"- **{r['floor_name']} ({r['department']})**: {r['total_kwh']:,.1f} kWh (${r['est_cost_usd']:,.2f})" for _, r in top3.iterrows()]
        return {**state, "tool_used": "floor_efficiency_tool", "answer": "**Top Energy-Consuming Office Floors:**\n" + "\n".join(lines)}

    if any(k in q for k in ["anomal", "wast", "spike", "leak", "accuracy"]):
        causes = df[df["is_anomaly_pred"] == 1]["predicted_cause"].value_counts().to_dict()
        return {
            **state,
            "tool_used": "anomaly_audit_tool",
            "answer": (
                f"**Anomaly Detection Summary:**\n"
                f"- Model Accuracy: **{eval_m.get('accuracy')}%** (Precision: {eval_m.get('precision')}%, Recall: {eval_m.get('recall')}%)\n"
                f"- Total Detected Events: **{eval_m.get('detected_anomalies')}**\n"
                f"- Breakdown by Root Cause: `{causes}`"
            ),
        }

    if any(k in q for k in ["hvac", "cop", "chiller", "cool", "temp"]):
        return {
            **state,
            "tool_used": "hvac_diagnostic_tool",
            "answer": (
                f"**HVAC Performance Diagnostics:**\n"
                f"- Building Avg COP: **{audit['avg_cop']}** (Target $\\ge$ 3.5)\n"
                f"- Low-COP Fault Hours (<2.8): **{audit['low_cop_hours']} hrs**\n"
                f"- After-Hours HVAC Drift: **{audit['excess_hvac_kwh']} kWh** (${audit['hvac_savings_usd']} recoverable)"
            ),
        }

    if any(k in q for k in ["forecast", "predict", "future", "peak", "tomorrow"]):
        peak_row = forecast_df.loc[forecast_df["predicted_kwh"].idxmax()]
        return {
            **state,
            "tool_used": "demand_forecast_tool",
            "answer": (
                f"**48-Hour Demand Forecast:**\n"
                f"- Forecasted Peak: **{peak_row['predicted_kwh']} kWh** at `{peak_row['timestamp']}`\n"
                f"- Average Forecasted Load: **{forecast_df['predicted_kwh'].mean():.1f} kWh**\n"
                f"- Recommendation: Pre-cool building zones 2 hours prior to peak."
            ),
        }

    # General KPI / LLM synthesis
    context = (
        f"Total Energy: {kpis['total_mwh']} MWh, Efficiency Score: {kpis['efficiency_score']}%, "
        f"Cost Savings: ${kpis['cost_savings_usd']}, Avg HVAC COP: {kpis['avg_hvac_cop']}, "
        f"Carbon: {kpis['total_carbon_tons']} tCO2e, Anomalies: {eval_m.get('detected_anomalies')}."
    )
    api_key = (state.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")).strip()
    if api_key:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0.2)
            resp = llm.invoke(f"Context: {context}\nUser question: {state['question']}\nAnswer concisely as the FacilityOps Energy Agent.")
            return {**state, "tool_used": "llm_synthesis_tool", "answer": resp.content.strip()}
        except Exception:
            pass

    return {
        **state,
        "tool_used": "kpi_summary_tool",
        "answer": (
            f"**Apex Corporate Tower Energy Summary:**\n"
            f"- Total Energy: **{kpis['total_mwh']} MWh** | Current Load: **{kpis['current_kw']} kW**\n"
            f"- Efficiency Score: **{kpis['efficiency_score']}%** | Cost Savings: **${kpis['cost_savings_usd']}**\n"
            f"- Try asking about *'top wasting floors'*, *'HVAC COP'*, *'anomalies & accuracy'*, or *'48h forecast'*!"
        ),
    }


def answer_user_question_with_langgraph(question: str, agent_state: dict, openai_api_key: str = "") -> dict:
    wf = StateGraph(ChatState)
    wf.add_node("tool_router", route_and_execute_tool)
    wf.set_entry_point("tool_router")
    wf.add_edge("tool_router", END)
    app = wf.compile()
    return app.invoke({
        "question": question,
        "agent_state": agent_state,
        "openai_api_key": openai_api_key,
        "tool_used": "",
        "answer": "",
    })