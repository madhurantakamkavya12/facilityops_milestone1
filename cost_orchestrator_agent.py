import os
from typing import TypedDict, List, Dict, Any
import pandas as pd
from langgraph.graph import StateGraph, END

from database import (
    load_opex_ledger,
    load_vendor_contracts,
    load_notification_log,
    fetch_table,
    log_notification_dispatch,
    save_agent_alerts,
)
from energy_agent import run_energy_agent
from maintenance_agent import run_maintenance_agent
from occupancy_security_agent import run_occ_sec_agent
from cost_intelligence_analytics import compute_cost_and_roi_kpis, compute_unified_facility_health


class MasterOrchestratorState(TypedDict):
    facility_id: int
    openai_api_key: str
    m1_state: Dict[str, Any]
    m2_state: Dict[str, Any]
    m3_state: Dict[str, Any]
    opex_df: Any
    vendor_df: Any
    cost_kpis: Dict[str, Any]
    intelligence_summary: Dict[str, Any]
    cross_agent_recommendations: List[Dict[str, str]]
    total_optimizations: int
    execution_trace: List[str]


def orchestrate_domain_agents_node(state: MasterOrchestratorState) -> MasterOrchestratorState:
    fid = state["facility_id"]
    key = state.get("openai_api_key", "")
    m1 = state.get("m1_state") or run_energy_agent(facility_id=fid, openai_api_key=key)
    m2 = state.get("m2_state") or run_maintenance_agent(facility_id=fid, openai_api_key=key)
    m3 = state.get("m3_state") or run_occ_sec_agent(facility_id=fid, openai_api_key=key)

    trace = list(state.get("execution_trace", []))
    trace.append(
        f"[Step 1–3: Domain Agents Synchronized] Energy ({m1['kpis']['total_mwh']} MWh) | "
        f"Maintenance ({m2['kpis']['open_tickets']} open tickets) | "
        f"Occupancy & Security ({m3['kpis']['daytime_occ_rate_pct']}% occ, {m3['kpis']['security_events_cnt']} events)."
    )
    return {**state, "m1_state": m1, "m2_state": m2, "m3_state": m3, "execution_trace": trace}


def cost_optimization_agent_node(state: MasterOrchestratorState) -> MasterOrchestratorState:
    opex_df = load_opex_ledger(state["facility_id"])
    vendor_df = load_vendor_contracts(state["facility_id"])
    cost_kpis = compute_cost_and_roi_kpis(opex_df, vendor_df)

    trace = list(state["execution_trace"])
    trace.append(
        f"[Step 4: Cost Optimization Agent] Cost Reduction Potential: {cost_kpis['cost_reduction_pct']}% | "
        f"3-Yr Net ROI: ${cost_kpis['three_yr_roi_usd']:,.0f} ({cost_kpis['roi_pct']}%) | "
        f"Vendor Savings: ${cost_kpis['vendor_savings_usd']:,.0f}/yr."
    )
    return {
        **state,
        "opex_df": opex_df,
        "vendor_df": vendor_df,
        "cost_kpis": cost_kpis,
        "execution_trace": trace,
    }


def facility_intelligence_engine_node(state: MasterOrchestratorState) -> MasterOrchestratorState:
    m1 = state["m1_state"]
    m2 = state["m2_state"]
    m3 = state["m3_state"]
    cost_kpis = state["cost_kpis"]
    vendor_df = state["vendor_df"]

    intel = compute_unified_facility_health(m1, m2, m3, cost_kpis)

    # Cross-Agent Correlated Opportunities
    cross_recs = [
        {
            "agents": "Energy + Occupancy + Cost",
            "priority": "High",
            "opportunity": (
                f"Low-utilization zones (<35% occupancy) + after-hours lighting waste ({m1['hvac_lighting_audit']['excess_lighting_kwh']} kWh) "
                f"enable floor consolidation & UrbanCare staffing alignment."
            ),
            "annual_impact": "$36,400 / yr",
        },
        {
            "agents": "Energy + Maintenance",
            "priority": "Critical",
            "opportunity": (
                f"Chiller Plant AHU-02 low-COP degradation ({m1['hvac_lighting_audit']['low_cop_hours']} hrs) directly matches "
                f"M2 Critical Health Alert. Servicing AHU-02 cuts both chiller kWh and emergency repair cost."
            ),
            "annual_impact": "$28,500 / yr",
        },
        {
            "agents": "Occupancy + Security + Vendor",
            "priority": "High",
            "opportunity": (
                "Replacing 2 low-utilization overnight lobby patrols with existing CCTV tailgating analytics "
                "optimizes ApexGuard security contract utilization (currently 63%)."
            ),
            "annual_impact": "$29,000 / yr",
        },
        {
            "agents": "Energy + Cost (Tariff Shifting)",
            "priority": "Medium",
            "opportunity": (
                "Pre-cooling office zones ahead of forecasted 48h peak lowers MetroGrid demand charges by ~12%."
            ),
            "annual_impact": "$64,000 / yr",
        },
    ]

    # Automated Escalation (Module 8): Check Critical alerts in ALERTS table
    alerts_df = fetch_table("ALERTS", limit=100)
    crit_alerts = alerts_df[alerts_df["severity"] == "Critical"] if not alerts_df.empty else pd.DataFrame()
    if len(crit_alerts) > 0:
        existing_logs = load_notification_log(state["facility_id"])
        esc_msg = f"Auto-Escalation: {len(crit_alerts)} Critical cross-agent alert(s) active across Energy/Maintenance/Security."
        if existing_logs.empty or esc_msg not in existing_logs["message"].values:
            log_notification_dispatch(
                state["facility_id"],
                channel="Automated Escalation (Email + Teams)",
                recipient="ops-exec-escalation@apextower.com",
                message=esc_msg,
                status="Escalated",
            )

    save_agent_alerts(state["facility_id"], [{
        "alert_type": f"Executive ROI Report Ready (Facility Health: {intel['facility_health_score']}/100)",
        "severity": "Info",
        "created_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    }])

    api_key = (state.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")).strip()
    if api_key:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0.2)
            resp = llm.invoke(
                f"Provide a 2-sentence CEO executive summary for an office building with Unified Health={intel['facility_health_score']}/100, "
                f"Annual Savings=${cost_kpis['annual_savings_usd']:,.0f}, 3-Yr ROI=${cost_kpis['three_yr_roi_usd']:,.0f}."
            )
            cross_recs.insert(0, {
                "agents": "Executive AI Advisor (LLM)",
                "priority": "Info",
                "opportunity": resp.content.strip(),
                "annual_impact": f"ROI {cost_kpis['roi_pct']}%",
            })
        except Exception:
            pass

    total_opts = (
        len(m1["recommendations"])
        + len(m2["recommendations"])
        + len(m3["recommendations"])
        + len(cross_recs)
        + len(vendor_df)
    )

    trace = list(state["execution_trace"])
    trace.append(
        f"[Step 5: Facility Intelligence Engine] Computed Facility Health: {intel['facility_health_score']}/100 | "
        f"Total Active Optimizations: {total_opts}."
    )

    return {
        **state,
        "intelligence_summary": intel,
        "cross_agent_recommendations": cross_recs,
        "total_optimizations": total_opts,
        "execution_trace": trace,
    }


def build_master_orchestrator_graph():
    wf = StateGraph(MasterOrchestratorState)
    wf.add_node("orchestrate_domain_agents", orchestrate_domain_agents_node)
    wf.add_node("cost_optimization_agent", cost_optimization_agent_node)
    wf.add_node("facility_intelligence_engine", facility_intelligence_engine_node)

    wf.set_entry_point("orchestrate_domain_agents")
    wf.add_edge("orchestrate_domain_agents", "cost_optimization_agent")
    wf.add_edge("cost_optimization_agent", "facility_intelligence_engine")
    wf.add_edge("facility_intelligence_engine", END)
    return wf.compile()


def run_master_orchestrator(
    facility_id: int = 1,
    openai_api_key: str = "",
    m1_state: dict | None = None,
    m2_state: dict | None = None,
    m3_state: dict | None = None,
) -> MasterOrchestratorState:
    return build_master_orchestrator_graph().invoke({
        "facility_id": facility_id,
        "openai_api_key": openai_api_key,
        "m1_state": m1_state,
        "m2_state": m2_state,
        "m3_state": m3_state,
        "opex_df": None, "vendor_df": None,
        "cost_kpis": {}, "intelligence_summary": {},
        "cross_agent_recommendations": [], "total_optimizations": 0, "execution_trace": [],
    })


def answer_executive_question(question: str, master_state: dict) -> str:
    q = question.lower()
    ck = master_state["cost_kpis"]
    intel = master_state["intelligence_summary"]
    vdf = master_state["vendor_df"]

    if any(k in q for k in ["roi", "payback", "save", "saving", "cost", "budget"]):
        return (
            f"**Executive Cost & ROI Summary:**\n"
            f"- Cost Reduction Potential: **{ck['cost_reduction_pct']}%**\n"
            f"- Annualized Savings: **${ck['annual_savings_usd']:,.2f} / yr**\n"
            f"- 3-Year Net ROI: **${ck['three_yr_roi_usd']:,.2f}** (**{ck['roi_pct']}%**, Payback in **{ck['payback_months']} months**)\n"
            f"- Budget Compliance: **{ck['budget_compliance_pct']}%**"
        )
    if any(k in q for k in ["vendor", "contract", "sla"]):
        top_v = vdf.head(3)
        lines = [f"- **{r['vendor_name']}** ({r['utilization_pct']}% util): Save **${r['potential_savings_usd']:,.0f}/yr** — *{r['recommendation']}*" for _, r in top_v.iterrows()]
        return "**Top Vendor Optimization Opportunities:**\n" + "\n".join(lines)
    if any(k in q for k in ["health", "score", "agent", "overall"]):
        return (
            f"**Unified Facility Health Score: {intel['facility_health_score']}/100**\n"
            f"- Energy: `{intel['energy_score']}` | Maintenance: `{intel['maint_score']}` | "
            f"Space: `{intel['space_score']}` | Security: `{intel['security_score']}` | Budget: `{intel['budget_score']}`"
        )
    return (
        f"**Executive Intelligence Summary:**\n"
        f"- Facility Health: **{intel['facility_health_score']}/100** | Cost Reduction: **{ck['cost_reduction_pct']}%**\n"
        f"- Annual Savings: **${ck['annual_savings_usd']:,.0f}** | Active Optimizations: **{master_state['total_optimizations']}**\n"
        f"- Ask about *'ROI & payback'*, *'vendor optimization'*, or *'unified facility health'*!"
    )