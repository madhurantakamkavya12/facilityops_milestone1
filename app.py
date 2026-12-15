import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from config import CONFIG
from data_generator import (
    ensure_data_ready,
    generate_office_dataset,
    seed_database_from_dfs,
    simulate_live_hour_tick,
    CSV_PATH,
)
from database import (
    fetch_table,
    run_readonly_sql,
    load_asset_telemetry,
    create_maintenance_ticket,
    update_maintenance_ticket_status,
    load_security_events,
    load_notification_log,
    log_notification_dispatch,
)
from analytics import simulate_optimization_what_if
from energy_agent import run_energy_agent, answer_user_question_with_langgraph
from maintenance_data_generator import (
    ensure_milestone2_data_ready,
    simulate_asset_sensor_tick,
    generate_asset_telemetry_dataset,
    seed_milestone2_db,
)
from maintenance_agent import run_maintenance_agent, answer_maintenance_question
from occupancy_security_data_generator import (
    ensure_milestone3_data_ready,
    simulate_m3_live_tick,
    generate_occupancy_and_security_datasets,
    seed_milestone3_db,
)
from occupancy_security_agent import run_occ_sec_agent, answer_occ_sec_question
from cost_intelligence_data_generator import (
    ensure_milestone4_data_ready,
    generate_cost_and_vendor_data,
    seed_milestone4_db,
)
from cost_orchestrator_agent import run_master_orchestrator, answer_executive_question

st.set_page_config(
    page_title="Agentic FacilityOps AI — 3D Space Command Center",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

pio.templates.default = "plotly_dark"


def style_space_fig(fig, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(6, 12, 28, 0.45)",
        plot_bgcolor="rgba(10, 18, 40, 0.55)",
        font=dict(color="#e2e8f0", family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=14, r=14, t=36, b=14),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.15)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.15)")
    return fig


def build_3d_tower_figure(floor_specs: list[dict], title: str = "3D Office Building Digital Twin") -> go.Figure:
    """Renders an interactive 360-rotatable 3D 10-floor office skyscraper using Plotly Mesh3d + Scatter3d."""
    fig = go.Figure()
    tri_i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    tri_j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    tri_k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]

    label_x, label_y, label_z, label_txt, label_hover, label_colors = [], [], [], [], [], []

    for idx, spec in enumerate(floor_specs):
        z0 = idx * 1.15
        z1 = z0 + 0.85
        inset = 0.35 if idx >= 8 else 0.0
        x0, x1 = 0.0 + inset, 10.0 - inset
        y0, y1 = 0.0 + inset, 8.0 - inset

        vx = [x0, x1, x1, x0, x0, x1, x1, x0]
        vy = [y0, y0, y1, y1, y0, y0, y1, y1]
        vz = [z0, z0, z0, z0, z1, z1, z1, z1]

        fig.add_trace(go.Mesh3d(
            x=vx, y=vy, z=vz,
            i=tri_i, j=tri_j, k=tri_k,
            color=spec["color"],
            opacity=0.80,
            flatshading=True,
            lighting=dict(ambient=0.65, diffuse=0.85, specular=0.7, roughness=0.35),
            hovertext=spec["hover_text"],
            hoverinfo="text",
            name=spec["floor_label"],
            showlegend=False,
        ))

        label_x.append(x1 + 0.5)
        label_y.append(y0)
        label_z.append((z0 + z1) / 2.0)
        label_txt.append(f"{spec['floor_label']} ({spec['value_label']})")
        label_hover.append(spec["hover_text"])
        label_colors.append(spec["color"])

    fig.add_trace(go.Scatter3d(
        x=label_x, y=label_y, z=label_z,
        mode="markers+text",
        text=label_txt,
        textposition="middle right",
        textfont=dict(size=10, color="#e2e8f0"),
        marker=dict(size=5, color=label_colors, line=dict(color="#ffffff", width=1)),
        hovertext=label_hover,
        hoverinfo="text",
        showlegend=False,
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#38bdf8")),
        height=470,
        paper_bgcolor="rgba(4, 9, 24, 0.65)",
        margin=dict(l=0, r=0, t=42, b=0),
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, range=[-1, 16]),
            yaxis=dict(visible=False, range=[-1, 10]),
            zaxis=dict(visible=False, range=[-0.5, 12.5]),
            camera=dict(eye=dict(x=1.55, y=1.65, z=1.05)),
            aspectmode="manual",
            aspectratio=dict(x=1.2, y=1.0, z=1.15),
        ),
    )
    return fig


st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background-color: #030712;
        background-image:
            radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.18) 0%, transparent 38%),
            radial-gradient(circle at 86% 14%, rgba(139, 92, 246, 0.22) 0%, transparent 42%),
            radial-gradient(circle at 75% 82%, rgba(16, 185, 129, 0.14) 0%, transparent 40%),
            radial-gradient(white, rgba(255,255,255,0.2) 1px, transparent 2px),
            radial-gradient(rgba(147,197,253,0.8), rgba(147,197,253,0.1) 1px, transparent 2px);
        background-size: 100% 100%, 100% 100%, 100% 100%, 190px 190px, 130px 130px;
        background-position: 0 0, 0 0, 0 0, 0 0, 45px 65px;
        background-attachment: fixed;
        color: #f8fafc;
    }

    [data-testid="stHeader"] {
        background: rgba(3, 7, 18, 0.35);
        backdrop-filter: blur(10px);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(6, 11, 25, 0.96) 0%, rgba(15, 23, 42, 0.94) 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.25);
        box-shadow: 4px 0 24px rgba(0, 0, 0, 0.45);
    }

    .main-header {
        background: linear-gradient(110deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 58, 138, 0.88) 55%, rgba(91, 33, 182, 0.85) 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 1.25rem 1.7rem;
        border-radius: 16px;
        color: #f8fafc;
        margin-bottom: 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 12px 35px rgba(2, 6, 23, 0.7), 0 0 25px rgba(56, 189, 248, 0.16);
        backdrop-filter: blur(12px);
    }

    .kpi-card {
        border-radius: 16px;
        padding: 1.05rem 1.2rem;
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.82), rgba(30, 41, 59, 0.58));
        backdrop-filter: blur(14px);
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 14px 28px rgba(0, 0, 0, 0.52), inset 0 1px 0 rgba(255, 255, 255, 0.12);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 18px 34px rgba(0, 0, 0, 0.65), 0 0 18px rgba(56, 189, 248, 0.22);
    }
    .kpi-green   { border-left: 5px solid #10b981; }
    .kpi-blue    { border-left: 5px solid #38bdf8; }
    .kpi-emerald { border-left: 5px solid #34d399; }
    .kpi-purple  { border-left: 5px solid #a855f7; }
    .kpi-red     { border-left: 5px solid #f43f5e; }

    .kpi-label { font-size: 0.84rem; color: #94a3b8; font-weight: 600; letter-spacing: 0.02em; }
    .kpi-value { font-size: 1.85rem; color: #f8fafc; font-weight: 800; margin-top: 0.15rem; text-shadow: 0 2px 10px rgba(56,189,248,0.2); }

    .badge-live {
        background: rgba(16, 185, 129, 0.18);
        color: #6ee7b7;
        border: 1px solid rgba(52, 211, 153, 0.5);
        padding: 0.38rem 0.95rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        box-shadow: 0 0 14px rgba(16, 185, 129, 0.35);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(15, 23, 42, 0.55);
        padding: 6px 8px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.16);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #cbd5e1;
        padding: 8px 14px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(29, 78, 216, 0.75), rgba(109, 40, 217, 0.75)) !important;
        color: #ffffff !important;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Initialize databases & datasets for all 4 Milestones
ensure_data_ready()
ensure_milestone2_data_ready()
ensure_milestone3_data_ready()
ensure_milestone4_data_ready()

with st.sidebar:
    st.markdown("## 🛸 FacilityOps AI")
    active_milestone = st.radio(
        "Select Command Module",
        [
            "🏛️ Milestone 4: Executive & Cost Intelligence",
            "⚡ Milestone 1: Energy Intelligence",
            "🔧 Milestone 2: Predictive Maintenance",
            "🛡️ Milestone 3: Occupancy & Security",
        ],
        index=0,
    )
    st.divider()

# ==============================================================================
# MILESTONE 4: EXECUTIVE COST & CROSS-AGENT INTELLIGENCE
# ==============================================================================
if active_milestone == "🏛️ Milestone 4: Executive & Cost Intelligence":
    with st.sidebar:
        st.caption("Milestone 4: Cost Optimization & Enterprise Deployment (Weeks 7–8)")
        st.info(f"**Building:** {CONFIG.facility_name}\n**Mode:** Cross-Agent Enterprise Orchestration")

        if st.button("🔄 Regenerate OpEx & Vendor Data", use_container_width=True, key="m4_regen"):
            odf, vdf = generate_cost_and_vendor_data(seed=404)
            seed_milestone4_db(odf, vdf, reset=True)
            st.session_state.pop("master_state", None)
            st.success("Regenerated 6-month OpEx & Vendor database!")

        openai_key_m4 = st.text_input("OpenAI API Key (Optional)", type="password", key="m4_oai")
        if st.button("🧠 Run Cross-Agent Orchestrator", type="primary", use_container_width=True, key="m4_run"):
            st.session_state.pop("master_state", None)

    if "master_state" not in st.session_state:
        with st.spinner("Orchestrating All 5 Agents + Facility Intelligence Engine..."):
            st.session_state["master_state"] = run_master_orchestrator(
                facility_id=1,
                openai_api_key=openai_key_m4,
                m1_state=st.session_state.get("agent_state"),
                m2_state=st.session_state.get("maint_state"),
                m3_state=st.session_state.get("occ_sec_state"),
            )

    mst = st.session_state["master_state"]
    ck = mst["cost_kpis"]
    intel = mst["intelligence_summary"]
    opex_df = mst["opex_df"]
    vendor_df = mst["vendor_df"]

    st.markdown(f"""
    <div class="main-header">
        <div>
            <h2 style="margin:0;">🏛️ Executive Cost & 3D Facility Intelligence Center</h2>
            <div style="font-size:0.9rem; opacity:0.88;">
                {CONFIG.facility_name} &bull; Payback: {ck['payback_months']} Months &bull; Budget Compliance: {ck['budget_compliance_pct']}%
            </div>
        </div>
        <div class="badge-live">● Executive Orbit (5 Agents Active)</div>
    </div>
    """, unsafe_allow_html=True)

    ek1, ek2, ek3, ek4 = st.columns(4)
    ek1.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-label">📉 Cost Reduction</div><div class="kpi-value">{ck["cost_reduction_pct"]}%</div></div>', unsafe_allow_html=True)
    ek2.markdown(f'<div class="kpi-card kpi-emerald"><div class="kpi-label">💰 3-Yr ROI Generated</div><div class="kpi-value">${ck["three_yr_roi_usd"]/1000:,.0f}K</div></div>', unsafe_allow_html=True)
    ek3.markdown(f'<div class="kpi-card kpi-green"><div class="kpi-label">🏥 Facility Health</div><div class="kpi-value">{intel["facility_health_score"]}/100</div></div>', unsafe_allow_html=True)
    ek4.markdown(f'<div class="kpi-card kpi-purple"><div class="kpi-label">💡 Optimizations</div><div class="kpi-value">{mst["total_optimizations"]}</div></div>', unsafe_allow_html=True)

    st.write("")
    m4_tabs = st.tabs([
        "🌐 3D Executive Overview & Cost",
        "💰 Cost Optimization, Vendors & ROI",
        "🧠 Cross-Agent Intelligence Engine",
        "🔔 Alert & Automation Module",
        "🤖 Executive AI Advisor & Report",
    ])

    with m4_tabs[0]:
        c_3d, c_cost = st.columns([1.15, 1])
        with c_3d:
            m1_fl = mst["m1_state"]["floor_summary_df"]
            specs = []
            for i in range(1, 11):
                fname = f"Floor {i:02d}"
                row_m = m1_fl[m1_fl["floor_name"] == fname] if not m1_fl.empty else pd.DataFrame()
                dept = row_m.iloc[0]["department"] if not row_m.empty else "Office Zone"
                kwh = float(row_m.iloc[0]["total_kwh"]) if not row_m.empty else 5000.0
                if i == 7:
                    clr, st_lbl = "#f43f5e", "Chiller AHU-02 Alert"
                elif i == 10:
                    clr, st_lbl = "#a855f7", "Restricted NOC / Server"
                elif i == 4:
                    clr, st_lbl = "#f59e0b", "After-Hours Opt."
                else:
                    clr, st_lbl = "#0ea5e9", "Optimal"
                specs.append({
                    "floor_label": fname,
                    "color": clr,
                    "value_label": st_lbl,
                    "hover_text": f"<b>{fname} — {dept}</b><br>Energy: {kwh:,.0f} kWh<br>Status: {st_lbl}",
                })
            st.plotly_chart(build_3d_tower_figure(specs, "3D Enterprise Building Health Model (Drag to Rotate)"), use_container_width=True)

        with c_cost:
            st.subheader("Cost Distribution")
            cd_df = pd.DataFrame({
                "Category": list(ck["cost_distribution"].keys()),
                "Share (%)": list(ck["cost_distribution"].values()),
            })
            fig_cd = px.bar(
                cd_df, x="Share (%)", y="Category", orientation="h", color="Category", text="Share (%)",
                color_discrete_sequence=["#38bdf8", "#10b981", "#a855f7", "#64748b"],
            )
            fig_cd.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_cd.update_layout(showlegend=False, xaxis=dict(range=[0, 55]), yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(style_space_fig(fig_cd, 230), use_container_width=True)

            st.subheader("5-Domain Health Radar")
            cats = ["Energy", "Maintenance", "Space", "Security", "Budget"]
            vals = [intel["energy_score"], intel["maint_score"], intel["space_score"], intel["security_score"], intel["budget_score"]]
            fig_rad = go.Figure(go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself", line_color="#38bdf8"))
            fig_rad.update_layout(polar=dict(bgcolor="rgba(15,23,42,0.5)", radialaxis=dict(visible=True, range=[0, 100])))
            st.plotly_chart(style_space_fig(fig_rad, 225), use_container_width=True)

        st.subheader("6-Month Operational Expenditure: Budget vs. Actual vs. Optimized Target")
        monthly = opex_df.groupby("month_label")[["budget_usd", "actual_usd", "optimized_target_usd"]].sum().reset_index()
        fig_op = go.Figure()
        fig_op.add_trace(go.Bar(x=monthly["month_label"], y=monthly["budget_usd"], name="Budget ($)", marker_color="#64748b"))
        fig_op.add_trace(go.Bar(x=monthly["month_label"], y=monthly["actual_usd"], name="Actual Spend ($)", marker_color="#38bdf8"))
        fig_op.add_trace(go.Scatter(x=monthly["month_label"], y=monthly["optimized_target_usd"], name="AI Optimized Target ($)", line=dict(color="#10b981", width=3)))
        fig_op.update_layout(barmode="group", yaxis_title="USD ($)")
        st.plotly_chart(style_space_fig(fig_op, 310), use_container_width=True)

    with m4_tabs[1]:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Annualized Savings", f"${ck['annual_savings_usd']:,.0f}/yr")
        r2.metric("3-Year Net ROI", f"${ck['three_yr_roi_usd']:,.0f}", f"{ck['roi_pct']}% ROI")
        r3.metric("CapEx Payback Period", f"{ck['payback_months']} Months")
        r4.metric("Vendor Contract Savings", f"${ck['vendor_savings_usd']:,.0f}/yr")

        st.subheader("Vendor Utilization & Contract Optimization (`VENDOR_CONTRACTS`)")
        fig_v = px.bar(
            vendor_df, x="utilization_pct", y="vendor_name", orientation="h",
            color="potential_savings_usd", color_continuous_scale="Teal",
            hover_data=["service_category", "sla_score", "recommendation"],
        )
        fig_v.update_layout(yaxis=dict(categoryorder="total ascending"), xaxis_title="Contract Utilization (%)")
        st.plotly_chart(style_space_fig(fig_v, 320), use_container_width=True)
        st.dataframe(vendor_df, use_container_width=True)

        st.subheader("Section 9 `COST_REPORTS` Table")
        st.dataframe(fetch_table("COST_REPORTS", limit=50), use_container_width=True)

    with m4_tabs[2]:
        st.subheader("Multi-Agent Orchestration Network (Section 7 Architecture)")
        nodes = [
            (0.0, 3.6, "IoT & Utility Meters", "#64748b", 22),
            (0.0, 2.5, "Asset Sensors", "#64748b", 22),
            (0.0, 1.4, "Occupancy & CCTV", "#64748b", 22),
            (0.0, 0.3, "OpEx & Vendors", "#64748b", 22),
            (2.4, 3.6, "⚡ Energy Agent", "#38bdf8", 30),
            (2.4, 2.75, "🔧 Maintenance Agent", "#10b981", 30),
            (2.4, 1.9, "👥 Occupancy Agent", "#34d399", 30),
            (2.4, 1.05, "🛡️ Security Agent", "#f43f5e", 30),
            (2.4, 0.2, "💰 Cost Agent", "#f59e0b", 30),
            (5.0, 1.9, "🧠 Facility Intelligence\nEngine", "#a855f7", 48),
            (7.5, 3.1, "🌐 3D Executive\nDashboard", "#38bdf8", 28),
            (7.5, 1.9, "🔔 Email / SMS /\nTeams Alerts", "#10b981", 28),
            (7.5, 0.7, "🎫 Automated\nWork Orders", "#f59e0b", 28),
        ]
        edges = [
            (0, 4), (1, 5), (2, 6), (2, 7), (3, 8),
            (4, 9), (5, 9), (6, 9), (7, 9), (8, 9),
            (9, 10), (9, 11), (9, 12),
        ]
        fig_arch = go.Figure()
        for s, e in edges:
            fig_arch.add_trace(go.Scatter(
                x=[nodes[s][0], nodes[e][0]], y=[nodes[s][1], nodes[e][1]],
                mode="lines", line=dict(color="rgba(56, 189, 248, 0.45)", width=2.2),
                hoverinfo="none", showlegend=False,
            ))
        fig_arch.add_trace(go.Scatter(
            x=[n[0] for n in nodes], y=[n[1] for n in nodes],
            mode="markers+text",
            text=[n[2] for n in nodes],
            textposition="top center",
            textfont=dict(size=11, color="#f8fafc"),
            marker=dict(
                size=[n[4] for n in nodes],
                color=[n[3] for n in nodes],
                line=dict(color="#ffffff", width=1.5),
            ),
            hoverinfo="text", showlegend=False,
        ))
        fig_arch.update_layout(
            height=390,
            paper_bgcolor="rgba(6, 12, 28, 0.65)",
            plot_bgcolor="rgba(6, 12, 28, 0.45)",
            xaxis=dict(visible=False, range=[-0.8, 8.4]),
            yaxis=dict(visible=False, range=[-0.4, 4.4]),
            margin=dict(l=10, r=10, t=15, b=10),
        )
        st.plotly_chart(fig_arch, use_container_width=True)

        st.subheader("Agent Performance Monitoring Matrix")
        st.dataframe(intel["agent_perf_df"], use_container_width=True, hide_index=True)

        st.subheader("Cross-Agent Correlated Opportunities")
        for rec in mst["cross_agent_recommendations"]:
            with st.container(border=True):
                a1, a2 = st.columns([3.5, 1.5])
                a1.markdown(f"**[{rec['priority']}] {rec['agents']}**")
                a1.write(rec["opportunity"])
                a2.metric("Annual Impact", rec["annual_impact"])

    with m4_tabs[3]:
        st.subheader("Module 8: Multi-Channel Alert & Escalation Dispatcher")
        d1, d2 = st.columns([1, 1.3])
        with d1:
            with st.form("dispatch_form"):
                ch = st.selectbox("Notification Channel", ["Email", "SMS", "Teams/Slack", "Maintenance Ticket Escalation"])
                recp = st.text_input("Recipient / Webhook / Channel", "facilities-team@apextower.com")
                msg = st.text_area("Alert Message", "Escalated: Chiller AHU-02 Critical Health & Floor 10 Security Audit Required.")
                if st.form_submit_button("🚀 Dispatch Notification", type="primary"):
                    log_notification_dispatch(1, ch, recp, msg, status="Delivered")
                    st.success(f"Dispatched via {ch} to {recp}!")
                    st.rerun()

        with d2:
            st.subheader("Live Notification Dispatch Log")
            st.dataframe(load_notification_log(1), use_container_width=True, height=300)

    with m4_tabs[4]:
        ex1, ex2 = st.columns([1, 1.2])
        with ex1:
            st.subheader("💬 Executive Cross-Agent AI Advisor")
            if "exec_chat" not in st.session_state:
                st.session_state["exec_chat"] = [
                    {"role": "assistant", "content": "Hello! Ask me about **ROI & payback**, **vendor optimization**, or **unified facility health** across all 5 agents."}
                ]
            for m in st.session_state["exec_chat"]:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])

            eq = st.chat_input("Ask Executive Advisor...", key="m4_chat_in")
            if eq:
                st.session_state["exec_chat"].append({"role": "user", "content": eq})
                ans = answer_executive_question(eq, mst)
                st.session_state["exec_chat"].append({"role": "assistant", "content": ans})
                st.rerun()

        with ex2:
            st.subheader("Orchestrator Execution Trace & Enterprise Report")
            for step in mst["execution_trace"]:
                st.success(step)

            ent_html = f"""
            <html><body style="font-family:Arial,sans-serif;padding:28px;">
            <h1>Agentic FacilityOps AI — Enterprise Executive Report (Milestones 1–4)</h1>
            <p><b>Facility:</b> {CONFIG.facility_name} | <b>Unified Health Score:</b> {intel['facility_health_score']}/100 |
            <b>Cost Reduction:</b> {ck['cost_reduction_pct']}% | <b>3-Yr Net ROI:</b> ${ck['three_yr_roi_usd']:,.2f}</p>
            <h2>Cross-Agent Recommendations</h2>
            <ul>{''.join(f"<li><b>[{r['priority']}] {r['agents']}:</b> {r['opportunity']} ({r['annual_impact']})</li>" for r in mst['cross_agent_recommendations'])}</ul>
            </body></html>
            """
            st.download_button("📄 Download Complete Enterprise Report (HTML)", data=ent_html, file_name="enterprise_facilityops_report.html", mime="text/html")

# ==============================================================================
# MILESTONE 1: ENERGY INTELLIGENCE & MONITORING
# ==============================================================================
elif active_milestone == "⚡ Milestone 1: Energy Intelligence":
    with st.sidebar:
        st.caption("Milestone 1: Energy Intelligence Agent (Weeks 1–2)")
        st.info(f"**Building:** {CONFIG.facility_name}\n**Area:** {CONFIG.gross_sqft:,} sq ft (10 Floors)")

        st.subheader("📡 Live Telemetry Stream")
        c_tick1, c_tick2 = st.columns(2)
        if c_tick1.button("➕ Normal Tick", use_container_width=True, key="m1_norm"):
            row = simulate_live_hour_tick(inject_anomaly=False)
            st.session_state.pop("agent_state", None)
            st.toast(f"Ingested {row['timestamp']}: {row['electricity_usage']} kWh")
        if c_tick2.button("⚠️ Fault Tick", use_container_width=True, key="m1_fault"):
            row = simulate_live_hour_tick(inject_anomaly=True)
            st.session_state.pop("agent_state", None)
            st.toast(f"Injected HVAC fault at {row['timestamp']}!")

        st.divider()
        days_sim = st.slider("Simulation Window (Days)", 14, 60, 30, key="m1_days")
        contamination = st.slider("Anomaly Sensitivity", 0.03, 0.12, 0.06, 0.01, key="m1_contam")
        if st.button("🔄 Regenerate Energy Dataset", use_container_width=True, key="m1_regen"):
            bdf, fdf = generate_office_dataset(days=days_sim, seed=42)
            seed_database_from_dfs(bdf, fdf, reset=True)
            st.session_state.pop("agent_state", None)
            st.success(f"Rebuilt energy DB with {len(bdf)} hourly & {len(fdf)} floor records.")

        uploaded_csv = st.file_uploader("Upload Custom Building CSV", type=["csv"], key="m1_csv")
        if uploaded_csv is not None:
            up_df = pd.read_csv(uploaded_csv)
            req = {
                "timestamp", "electricity_usage", "water_usage", "hvac_kw",
                "lighting_kw", "equipment_kw", "other_kw", "outdoor_temp_c",
                "indoor_temp_c", "hvac_cop", "occupancy_count",
            }
            if req.issubset(up_df.columns):
                up_df["timestamp"] = pd.to_datetime(up_df["timestamp"])
                seed_database_from_dfs(up_df, None, reset=True)
                st.session_state.pop("agent_state", None)
                st.success("Custom CSV loaded!")
            else:
                st.error(f"Missing columns: {req - set(up_df.columns)}")

        st.divider()
        openai_key = st.text_input("OpenAI API Key (Optional)", type="password", key="m1_oai")
        if st.button("🤖 Run LangGraph Audit", type="primary", use_container_width=True, key="m1_run"):
            st.session_state.pop("agent_state", None)

    if "agent_state" not in st.session_state or "current_water_lph" not in st.session_state["agent_state"].get("kpis", {}):
        with st.spinner("Running LangGraph Energy Intelligence Agent..."):
            st.session_state["agent_state"] = run_energy_agent(
                facility_id=1, contamination=contamination, openai_api_key=openai_key
            )

    state = st.session_state["agent_state"]
    df = state["analyzed_df"]
    floor_summary = state["floor_summary_df"]
    forecast_df = state["forecast_df"]
    kpis = state["kpis"]
    eval_metrics = state["eval_metrics"]

    st.markdown(f"""
    <div class="main-header">
        <div>
            <h2 style="margin:0;">⚡ Energy Intelligence Command Center</h2>
            <div style="font-size:0.9rem; opacity:0.88;">
                {CONFIG.facility_name} &bull; EUI: {kpis['eui_kwh_per_sqft']} kWh/sq ft &bull; Power Factor: {kpis['avg_power_factor']}
            </div>
        </div>
        <div class="badge-live">● Live Monitoring ({len(df)} hrs)</div>
    </div>
    """, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi-card kpi-green"><div class="kpi-label">⚡ Total Energy</div><div class="kpi-value">{kpis["total_mwh"]} MWh</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-label">💰 Cost Savings</div><div class="kpi-value">${kpis["cost_savings_usd"]:,.2f}</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card kpi-emerald"><div class="kpi-label">✅ Efficiency Score</div><div class="kpi-value">{kpis["efficiency_score"]}%</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card kpi-purple"><div class="kpi-label">🌿 Carbon Reduction</div><div class="kpi-value">{kpis["carbon_reduction_pct"]}%</div></div>', unsafe_allow_html=True)

    st.write("")
    tabs = st.tabs([
        "📡 Live Gauges & Overview",
        "🏢 3D Floor Digital Twin (1–10)",
        "🎛️ Lighting & HVAC Simulator",
        "🔥 Heatmaps & Water",
        "🎯 Anomaly Benchmark (≥85%) & Forecast",
        "🤖 LangGraph Agent & Chat",
        "🗄️ DB Tokens & SQL Console",
    ])

    with tabs[0]:
        curr_water = kpis.get("current_water_lph", round(float(df["water_usage"].iloc[-1]), 1))
        avg_water = kpis.get("avg_water_lph", round(float(df["water_usage"].mean()), 1))
        peak_water = kpis.get("peak_water_lph", round(float(df["water_usage"].max()), 1))

        g1, g2, g3, g4, g5 = st.columns(5)

        def make_gauge(title: str, value: float, max_val: float, suffix: str, color: str):
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=value,
                number={"suffix": suffix, "font": {"size": 21, "color": "#f8fafc"}},
                title={"text": title, "font": {"size": 13, "color": "#cbd5e1"}},
                gauge={
                    "axis": {"range": [0, max_val], "tickcolor": "#94a3b8"},
                    "bar": {"color": color},
                    "bgcolor": "rgba(30, 41, 59, 0.7)",
                },
            ))
            fig.update_layout(height=205, paper_bgcolor="rgba(6, 12, 28, 0.45)", margin=dict(l=32, r=32, t=45, b=15))
            return fig

        g1.plotly_chart(make_gauge("Current Power", kpis["current_kw"], 650, " kW", "#38bdf8"), use_container_width=True)
        g2.plotly_chart(make_gauge("Peak Demand", kpis["peak_kw"], 700, " kW", "#f43f5e"), use_container_width=True)
        g3.plotly_chart(make_gauge("Water Flow Rate", curr_water, max(4500, peak_water), " L/h", "#0ea5e9"), use_container_width=True)
        g4.plotly_chart(make_gauge("Efficiency Score", kpis["efficiency_score"], 100, "%", "#10b981"), use_container_width=True)
        g5.plotly_chart(make_gauge("Avg HVAC COP", kpis["avg_hvac_cop"], 5.0, "", "#a855f7"), use_container_width=True)

        w1, w2, w3, w4 = st.columns(4)
        w1.metric("💧 Total Water Consumed", f"{kpis['total_water_kl']:,.1f} kL", f"{kpis['total_water_kl']*1000:,.0f} Liters")
        w2.metric("💧 Current Water Flow", f"{curr_water:,.1f} L/hr")
        w3.metric("💧 Avg Water Flow", f"{avg_water:,.1f} L/hr")
        w4.metric("🚨 Peak Water Spike", f"{peak_water:,.1f} L/hr")

        c_ts, c_dist = st.columns([2, 1])
        with c_ts:
            st.subheader("Electricity & Water Meter Readings (Live Overlay)")
            fig_e = go.Figure()
            fig_e.add_trace(go.Scatter(x=df["timestamp"], y=df["electricity_usage"], mode="lines", name="Electricity (kWh)", line=dict(color="#38bdf8", width=2)))
            fig_e.add_trace(go.Scatter(x=df["timestamp"], y=df["water_usage"], mode="lines", name="Water (L/hr)", line=dict(color="#34d399", width=1.8), yaxis="y2"))
            anom = df[df["is_anomaly_pred"] == 1]
            fig_e.add_trace(go.Scatter(x=anom["timestamp"], y=anom["electricity_usage"], mode="markers", name="Detected Anomaly", marker=dict(color="#f43f5e", size=9, symbol="diamond"), text=anom["predicted_cause"]))
            fig_e.update_layout(
                yaxis=dict(title="Electricity (kWh)"),
                yaxis2=dict(title="Water (L/hr)", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(style_space_fig(fig_e, 360), use_container_width=True)

        with c_dist:
            st.subheader("Subsystem Energy Distribution")
            dist_df = pd.DataFrame({"System": list(kpis["distribution"].keys()), "Share (%)": list(kpis["distribution"].values())})
            fig_d = px.bar(dist_df, x="Share (%)", y="System", orientation="h", color="System", text="Share (%)", color_discrete_sequence=["#38bdf8", "#10b981", "#a855f7", "#64748b"])
            fig_d.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_d.update_layout(showlegend=False, xaxis=dict(range=[0, 62]), yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(style_space_fig(fig_d, 360), use_container_width=True)

        st.subheader("Latest Utility Meter Readings (Electricity, Water & HVAC)")
        latest_meters = df[[
            "timestamp", "electricity_usage", "water_usage", "hvac_kw",
            "lighting_kw", "equipment_kw", "hvac_cop", "occupancy_count", "predicted_cause"
        ]].tail(24).sort_values("timestamp", ascending=False)
        st.dataframe(latest_meters, use_container_width=True, height=250)

    with tabs[1]:
        st.subheader("3D Office Building Energy Digital Twin (Floors 1–10)")
        if not floor_summary.empty:
            fc_3d, fc_bar = st.columns([1.2, 1])
            with fc_3d:
                max_kwh = max(1.0, float(floor_summary["total_kwh"].max()))
                specs = []
                for i in range(1, 11):
                    fname = f"Floor {i:02d}"
                    r = floor_summary[floor_summary["floor_name"] == fname]
                    if not r.empty:
                        row = r.iloc[0]
                        ratio = float(row["total_kwh"]) / max_kwh
                        clr = "#f43f5e" if ratio > 0.85 else "#f59e0b" if ratio > 0.68 else "#38bdf8" if ratio > 0.5 else "#10b981"
                        specs.append({
                            "floor_label": fname,
                            "color": clr,
                            "value_label": f"{row['total_kwh']:,.0f} kWh",
                            "hover_text": f"<b>{fname} — {row['department']}</b><br>Total: {row['total_kwh']:,.0f} kWh<br>Cost: ${row['est_cost_usd']:,.2f}<br>Avg Temp: {row['avg_temp_c']}°C",
                        })
                st.plotly_chart(build_3d_tower_figure(specs, "3D Energy Load by Floor (Red = Highest Load)"), use_container_width=True)

            with fc_bar:
                fig_fbar = px.bar(floor_summary, y="floor_name", x=["hvac_kwh", "lighting_kwh", "equipment_kwh"], orientation="h", title="Subsystem Load by Floor (kWh)")
                fig_fbar.update_layout(yaxis=dict(categoryorder="total ascending"))
                st.plotly_chart(style_space_fig(fig_fbar, 470), use_container_width=True)

            st.dataframe(floor_summary, use_container_width=True)

    with tabs[2]:
        st.subheader("Interactive Lighting Schedule & HVAC Setpoint Optimizer")
        s1, s2, s3, s4 = st.columns(4)
        l_start = s1.slider("Lighting Start Hour", 6, 10, 8, key="m1_lstart")
        l_end = s2.slider("Lighting End Hour", 16, 21, 18, key="m1_lend")
        daylight_dim = s3.slider("Daylight Harvesting Dim (%)", 0, 45, 20, 5, key="m1_ddim")
        hvac_sp = s4.slider("Office HVAC Setpoint (°C)", 21.0, 25.5, 23.5, 0.5, key="m1_hsp")

        sim_res = simulate_optimization_what_if(df, l_start, l_end, daylight_dim, hvac_sp)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Period Energy Saved", f"{sim_res['saved_kwh']:,.1f} kWh", f"-{sim_res['pct_reduction']}%")
        m2.metric("Period Cost Saved", f"${sim_res['saved_usd']:,.2f}")
        m3.metric("Projected Annual Savings", f"${sim_res['annualized_usd']:,.2f} / yr")
        m4.metric("Carbon Avoided", f"{sim_res['saved_co2_kg']:,.1f} kg CO₂e")

        sim_tail = sim_res["sim_df"].tail(168)
        fig_sim = go.Figure()
        fig_sim.add_trace(go.Scatter(x=sim_tail["timestamp"], y=sim_tail["baseline_kwh"], name="Current Baseline (kWh)", line=dict(color="#94a3b8", width=2)))
        fig_sim.add_trace(go.Scatter(x=sim_tail["timestamp"], y=sim_tail["optimized_kwh"], name="Optimized Schedule (kWh)", line=dict(color="#10b981", width=2.5)))
        fig_sim.update_layout(yaxis_title="kWh (Last 7 Days)")
        st.plotly_chart(style_space_fig(fig_sim, 340), use_container_width=True)

    with tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Hourly Energy Heatmap (Day × Hour)")
            hm = df.copy()
            hm["Hour"] = hm["timestamp"].dt.hour
            hm["Day"] = hm["timestamp"].dt.day_name()
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            piv = hm.pivot_table(index="Day", columns="Hour", values="electricity_usage", aggfunc="mean").reindex(days)
            st.plotly_chart(style_space_fig(px.imshow(piv, aspect="auto", color_continuous_scale="Turbo"), 380), use_container_width=True)

        with c2:
            st.subheader("Water Consumption & Leak Detection")
            fig_w = go.Figure()
            fig_w.add_trace(go.Scatter(x=df["timestamp"], y=df["water_usage"], name="Water (L/hr)", line=dict(color="#38bdf8")))
            w_anom = df[df["predicted_cause"] == "Water Surge / Potential Leak"]
            fig_w.add_trace(go.Scatter(x=w_anom["timestamp"], y=w_anom["water_usage"], mode="markers", name="Leak/Surge", marker=dict(color="#f43f5e", size=10, symbol="x")))
            st.plotly_chart(style_space_fig(fig_w, 380), use_container_width=True)

    with tabs[4]:
        st.subheader("Milestone 1 Validation: Anomaly Detection Accuracy (Target ≥ 85%)")
        b1, b2, b3, b4, b5 = st.columns(5)
        acc = eval_metrics.get("accuracy", 0)
        b1.metric("Accuracy", f"{acc}%", "PASS (≥85%)" if acc >= 85 else "FAIL")
        b2.metric("Precision", f"{eval_metrics.get('precision', 0)}%")
        b3.metric("Recall", f"{eval_metrics.get('recall', 0)}%")
        b4.metric("F1 Score", f"{eval_metrics.get('f1_score', 0)}%")
        b5.metric("ROC-AUC", f"{eval_metrics.get('roc_auc', 0)}%")

        if "benchmark_df" in eval_metrics:
            st.markdown("**3-Model Performance Benchmark**")
            st.dataframe(eval_metrics["benchmark_df"], use_container_width=True, hide_index=True)

        c_cm, c_fc = st.columns([1, 2])
        with c_cm:
            cm = eval_metrics.get("confusion_matrix", [[0, 0], [0, 0]])
            fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", x=["Pred Normal", "Pred Anomaly"], y=["Actual Normal", "Actual Anomaly"], title="Confusion Matrix")
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_space_fig(fig_cm, 320), use_container_width=True)

        with c_fc:
            hist = df.tail(72)
            fig_f = go.Figure()
            fig_f.add_trace(go.Scatter(x=hist["timestamp"], y=hist["electricity_usage"], name="Historical (72h)", line=dict(color="#94a3b8")))
            fig_f.add_trace(go.Scatter(x=forecast_df["timestamp"], y=forecast_df["predicted_kwh"], name="48h Forecast", line=dict(color="#38bdf8", dash="dash")))
            fig_f.add_trace(go.Scatter(
                x=pd.concat([forecast_df["timestamp"], forecast_df["timestamp"][::-1]]),
                y=pd.concat([forecast_df["upper_bound"], forecast_df["lower_bound"][::-1]]),
                fill="toself", fillcolor="rgba(56,189,248,0.18)", line=dict(color="rgba(255,255,255,0)"), name="90% Confidence",
            ))
            fig_f.update_layout(title="48-Hour Future Demand Forecast (Gradient Boosting)")
            st.plotly_chart(style_space_fig(fig_f, 320), use_container_width=True)

    with tabs[5]:
        col_chat, col_rec = st.columns([1, 1.2])
        with col_chat:
            st.subheader("💬 Chat with LangGraph Energy Agent")
            if "chat_history" not in st.session_state:
                st.session_state["chat_history"] = [
                    {"role": "assistant", "content": "Hello! I am the FacilityOps Energy Agent. Ask me about **top wasting floors**, **HVAC COP**, **anomaly accuracy**, or **48h demand forecast**."}
                ]
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            user_q = st.chat_input("Ask the Energy Agent...", key="m1_chat_in")
            if user_q:
                st.session_state["chat_history"].append({"role": "user", "content": user_q})
                res = answer_user_question_with_langgraph(user_q, state, openai_key)
                st.session_state["chat_history"].append({"role": "assistant", "content": f"{res['answer']}\n\n_LangGraph Tool Invoked: `{res['tool_used']}`_"})
                st.rerun()

        with col_rec:
            st.subheader("Autonomous LangGraph Recommendations & Audit Trace")
            for step in state["execution_trace"]:
                st.success(step)
            for rec in state["recommendations"]:
                with st.container(border=True):
                    r1, r2 = st.columns([3.5, 1.5])
                    r1.markdown(f"**[{rec['priority']}] {rec['category']}**")
                    r1.write(rec["action"])
                    r2.metric("Impact", rec["estimated_savings"])

            html_report = f"""
            <html><body style="font-family:Arial,sans-serif;padding:24px;">
            <h1>Agentic FacilityOps AI — Milestone 1 Energy Audit Report</h1>
            <p><b>Facility:</b> {CONFIG.facility_name} | <b>Total Energy:</b> {kpis['total_mwh']} MWh |
            <b>Efficiency Score:</b> {kpis['efficiency_score']}% | <b>Anomaly Accuracy:</b> {eval_metrics.get('accuracy')}%</p>
            <h2>Recommendations</h2>
            <ul>{''.join(f"<li><b>[{r['priority']}] {r['category']}:</b> {r['action']} ({r['estimated_savings']})</li>" for r in state['recommendations'])}</ul>
            </body></html>
            """
            st.download_button("📄 Download Executive Audit Report (HTML)", data=html_report, file_name="energy_audit_report.html", mime="text/html")

    with tabs[6]:
        st.subheader("Database Configuration, Security Token & Schema Explorer")
        st.code(f"DB Backend: {CONFIG.db_url}\nActive DB Access Token: {CONFIG.db_access_token}", language="text")

        t1, t2 = st.columns([1, 1])
        with t1:
            tbl = st.selectbox("Inspect Section 9 Table", [
                "FACILITIES", "ASSETS", "ENERGY_USAGE", "IOT_HVAC_TELEMETRY",
                "FLOOR_TELEMETRY", "OCCUPANCY_RECORDS", "MAINTENANCE_RECORDS",
                "COST_REPORTS", "ALERTS", "SECURITY_EVENTS",
                "ASSET_IOT_TELEMETRY", "ASSET_LIFECYCLE",
                "ZONE_OCCUPANCY_TELEMETRY", "ACCESS_CONTROL_LOGS",
                "OPEX_LEDGER", "VENDOR_CONTRACTS", "NOTIFICATION_DISPATCH_LOG",
            ], key="m1_tbl")
            st.dataframe(fetch_table(tbl, limit=300), use_container_width=True, height=300)

        with t2:
            st.markdown("**Token-Authenticated Read-Only SQL Console**")
            token_in = st.text_input("Enter DB_ACCESS_TOKEN", value=CONFIG.db_access_token, type="password", key="m1_tok")
            sql_in = st.text_area("SELECT Query", value="SELECT alert_id, alert_type, severity, created_at FROM ALERTS ORDER BY alert_id DESC LIMIT 20;", key="m1_sql")
            if st.button("Execute SQL Query", key="m1_exec"):
                try:
                    st.dataframe(run_readonly_sql(sql_in, token_in), use_container_width=True, height=220)
                except Exception as e:
                    st.error(str(e))

        if CSV_PATH.exists():
            with open(CSV_PATH, "rb") as f:
                st.download_button("⬇️ Download Building Dataset CSV", data=f, file_name="office_energy_iot_dataset.csv", mime="text/csv")

# ==============================================================================
# MILESTONE 2: PREDICTIVE MAINTENANCE SYSTEM
# ==============================================================================
elif active_milestone == "🔧 Milestone 2: Predictive Maintenance":
    with st.sidebar:
        st.caption("Milestone 2: Predictive Maintenance System (Weeks 3–4)")
        st.info(f"**Building:** {CONFIG.facility_name}\n**Fleet:** 18 Critical Office Assets")

        st.subheader("📡 Asset Sensor Stream")
        sel_tick_asset = st.selectbox(
            "Target Asset for Live Tick",
            [
                (102, "Chiller AHU-02 (Floor 7)"),
                (107, "Booster Pump #2"),
                (108, "Cooling Tower Fan #1"),
                (101, "Chiller AHU-01"),
            ],
            format_func=lambda x: x[1],
            key="m2_tick_asset",
        )
        t1, t2 = st.columns(2)
        if t1.button("➕ Normal Tick", use_container_width=True, key="m2_norm"):
            simulate_asset_sensor_tick(sel_tick_asset[0], inject_fault=False)
            st.session_state.pop("maint_state", None)
            st.toast(f"Ingested normal sensor tick for Asset {sel_tick_asset[0]}")
        if t2.button("⚠️ Fault Tick", use_container_width=True, key="m2_fault"):
            simulate_asset_sensor_tick(sel_tick_asset[0], inject_fault=True)
            st.session_state.pop("maint_state", None)
            st.toast(f"Injected bearing/thermal fault on Asset {sel_tick_asset[0]}!")

        st.divider()
        if st.button("🔄 Regenerate Asset Dataset", use_container_width=True, key="m2_regen"):
            sdf = generate_asset_telemetry_dataset(days=30, seed=101)
            seed_milestone2_db(sdf, reset_assets=True)
            st.session_state.pop("maint_state", None)
            st.success("Regenerated 18-asset IoT telemetry & lifecycle DB!")

        openai_key_m2 = st.text_input("OpenAI API Key (Optional)", type="password", key="m2_oai")
        if st.button("🤖 Run Maintenance Agent", type="primary", use_container_width=True, key="m2_run"):
            st.session_state.pop("maint_state", None)

    if "maint_state" not in st.session_state:
        with st.spinner("Executing LangGraph Predictive Maintenance Agent..."):
            st.session_state["maint_state"] = run_maintenance_agent(facility_id=1, openai_api_key=openai_key_m2)

    ms = st.session_state["maint_state"]
    mkpis = ms["kpis"]
    scored_df = ms["scored_df"]
    tickets_df = ms["tickets_df"]
    ml_metrics = ms["ml_metrics"]

    st.markdown(f"""
    <div class="main-header">
        <div>
            <h2 style="margin:0;">🔧 Predictive Maintenance 3D Command Center</h2>
            <div style="font-size:0.9rem; opacity:0.88;">
                {CONFIG.facility_name} &bull; Avg Fleet Health: {mkpis['avg_health_score']}/100 &bull; ML Fault Accuracy: {ml_metrics['accuracy']}%
            </div>
        </div>
        <div class="badge-live">● Live Asset Monitoring ({mkpis['assets_monitored']} Assets)</div>
    </div>
    """, unsafe_allow_html=True)

    mk1, mk2, mk3, mk4 = st.columns(4)
    mk1.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-label">🏢 Assets Monitored</div><div class="kpi-value">{mkpis["assets_monitored"]}</div></div>', unsafe_allow_html=True)
    mk2.markdown(f'<div class="kpi-card kpi-emerald"><div class="kpi-label">🎫 Open Work Orders</div><div class="kpi-value">{mkpis["open_tickets"]} <span style="font-size:0.9rem;color:#94a3b8;">({mkpis["total_tickets"]} total)</span></div></div>', unsafe_allow_html=True)
    mk3.markdown(f'<div class="kpi-card kpi-purple"><div class="kpi-label">⚠️ Predicted Failures</div><div class="kpi-value">{mkpis["predicted_failures"]}</div></div>', unsafe_allow_html=True)
    mk4.markdown(f'<div class="kpi-card kpi-green"><div class="kpi-label">📉 Downtime Reduction</div><div class="kpi-value">{mkpis["downtime_reduction_pct"]}%</div></div>', unsafe_allow_html=True)

    st.write("")
    m_tabs = st.tabs([
        "🏥 Fleet Health & 3D Asset Map",
        "📈 Multi-Sensor Diagnostics & ML",
        "🔮 Failure Risk & Schedule Calendar",
        "🛠️ Work Orders & Lifecycle",
        "🤖 LangGraph Maintenance Agent",
    ])

    with m_tabs[0]:
        c_3d_m2, c_right_m2 = st.columns([1.05, 1.35])
        with c_3d_m2:
            specs = []
            for i in range(1, 11):
                fname = f"Floor {i:02d}"
                if i == 7:
                    r = scored_df[scored_df["asset_id"] == 102].iloc[0]
                elif i == 10:
                    r = scored_df[scored_df["asset_id"] == 105].iloc[0]
                elif i == 1:
                    r = scored_df[scored_df["asset_id"] == 107].iloc[0]
                elif i in [8, 9]:
                    r = scored_df[scored_df["asset_id"] == 117].iloc[0]
                else:
                    r = scored_df[scored_df["asset_id"] == 101].iloc[0]
                band = r["condition_band"]
                clr = "#f43f5e" if band == "Critical" else "#f59e0b" if band == "Warning" else "#10b981"
                specs.append({
                    "floor_label": fname,
                    "color": clr,
                    "value_label": f"Health {r['health_score']}",
                    "hover_text": f"<b>{fname}</b><br>Asset: {r['asset_name']}<br>Health: {r['health_score']}/100 ({band})<br>7d Risk: {r['failure_risk_7d_pct']}%",
                })
            st.plotly_chart(build_3d_tower_figure(specs, "3D Asset Health Map (Red = Critical Equipment)"), use_container_width=True)

        with c_right_m2:
            st.subheader("Equipment Health Distribution")
            h_dist = pd.DataFrame({"Condition": list(mkpis["health_distribution"].keys()), "Share (%)": list(mkpis["health_distribution"].values())})
            fig_hd = px.bar(
                h_dist, x="Share (%)", y="Condition", orientation="h", color="Condition", text="Share (%)",
                color_discrete_map={"Excellent": "#10b981", "Good": "#38bdf8", "Warning": "#f59e0b", "Critical": "#f43f5e"},
            )
            fig_hd.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_hd.update_layout(showlegend=False, xaxis=dict(range=[0, 100]))
            st.plotly_chart(style_space_fig(fig_hd, 210), use_container_width=True)

            st.subheader("Selected Asset Live Sensor Gauges")
            inspect_asset_name = st.selectbox("Inspect Office Asset", scored_df["asset_name"].tolist(), key="m2_inspect")
            arow = scored_df[scored_df["asset_name"] == inspect_asset_name].iloc[0]

            ag1, ag2, ag3, ag4 = st.columns(4)

            def asset_gauge(title, val, max_v, suffix, clr):
                fg = go.Figure(go.Indicator(
                    mode="gauge+number", value=val, number={"suffix": suffix, "font": {"size": 19, "color": "#f8fafc"}},
                    title={"text": title, "font": {"size": 12, "color": "#cbd5e1"}},
                    gauge={"axis": {"range": [0, max_v]}, "bar": {"color": clr}, "bgcolor": "rgba(30,41,59,0.7)"},
                ))
                fg.update_layout(height=180, paper_bgcolor="rgba(6,12,28,0.45)", margin=dict(l=30, r=30, t=38, b=10))
                return fg

            ag1.plotly_chart(asset_gauge("Health Score", arow["health_score"], 100, "", "#10b981" if arow["health_score"] >= 70 else "#f43f5e"), use_container_width=True)
            ag2.plotly_chart(asset_gauge("Vibration", arow["vibration_mm_s"], 10.0, " mm/s", "#f59e0b"), use_container_width=True)
            ag3.plotly_chart(asset_gauge("Motor Temp", arow["motor_temp_c"], 100.0, " °C", "#f43f5e"), use_container_width=True)
            ag4.plotly_chart(asset_gauge("7d Fail Risk", arow["failure_risk_7d_pct"], 100.0, "%", "#a855f7"), use_container_width=True)

        st.subheader("All Monitored Office Assets — Condition & Risk Matrix")
        st.dataframe(
            scored_df[[
                "asset_id", "asset_name", "asset_type", "location_floor", "criticality",
                "health_score", "condition_band", "failure_risk_7d_pct", "rul_days",
                "vibration_mm_s", "motor_temp_c", "pressure_psi", "recommended_service_date",
            ]],
            use_container_width=True, height=340,
        )

    with m_tabs[1]:
        st.subheader("IoT Sensor Trend & Abnormal Behavior Detection")
        sel_id = int(scored_df[scored_df["asset_name"] == inspect_asset_name].iloc[0]["asset_id"])
        hist_s = load_asset_telemetry(sel_id)

        sc1, sc2 = st.columns(2)
        with sc1:
            fig_v = go.Figure()
            fig_v.add_trace(go.Scatter(x=hist_s["timestamp"], y=hist_s["vibration_mm_s"], name="Vibration (mm/s)", line=dict(color="#f59e0b", width=2)))
            fig_v.add_hline(y=4.5, line_dash="dash", line_color="#f43f5e", annotation_text="ISO Fault Threshold (4.5 mm/s)")
            fig_v.update_layout(title=f"{inspect_asset_name} — Vibration Trend", yaxis_title="mm/s")
            st.plotly_chart(style_space_fig(fig_v, 320), use_container_width=True)

        with sc2:
            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(x=hist_s["timestamp"], y=hist_s["motor_temp_c"], name="Motor Temp (°C)", line=dict(color="#f43f5e", width=2)))
            fig_t.add_hline(y=70.0, line_dash="dash", line_color="#fb7185", annotation_text="Thermal Threshold (70°C)")
            fig_t.update_layout(title=f"{inspect_asset_name} — Motor Temperature Trend", yaxis_title="°C")
            st.plotly_chart(style_space_fig(fig_t, 320), use_container_width=True)

        st.subheader("RandomForest Fault Classification Evaluation")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Fault Detection Accuracy", f"{ml_metrics['accuracy']}%")
        e2.metric("Precision", f"{ml_metrics['precision']}%")
        e3.metric("Recall", f"{ml_metrics['recall']}%")
        e4.metric("F1 Score", f"{ml_metrics['f1_score']}%")

    with m_tabs[2]:
        p1, p2 = st.columns(2)
        with p1:
            st.subheader("7-Day Failure Risk Ranking (%)")
            fig_risk = px.bar(
                scored_df.head(10), x="failure_risk_7d_pct", y="asset_name", orientation="h", color="condition_band",
                color_discrete_map={"Excellent": "#10b981", "Good": "#38bdf8", "Warning": "#f59e0b", "Critical": "#f43f5e"},
            )
            fig_risk.update_layout(yaxis=dict(categoryorder="total ascending"), xaxis_title="7-Day Failure Probability (%)")
            st.plotly_chart(style_space_fig(fig_risk, 380), use_container_width=True)

        with p2:
            st.subheader("Remaining Useful Life (RUL Days)")
            fig_rul = px.bar(scored_df.head(10), x="rul_days", y="asset_name", orientation="h", color="rul_days", color_continuous_scale="RdYlGn")
            fig_rul.update_layout(yaxis=dict(categoryorder="total descending"), xaxis_title="Estimated Days Before Failure")
            st.plotly_chart(style_space_fig(fig_rul, 380), use_container_width=True)

        st.subheader("Predictive Maintenance Schedule Calendar")
        cal_df = scored_df[scored_df["condition_band"].isin(["Critical", "Warning", "Good"])].copy()
        if not cal_df.empty:
            cal_df["Start"] = pd.to_datetime(cal_df["recommended_service_date"])
            cal_df["Finish"] = cal_df["Start"] + pd.Timedelta(days=1)
            fig_cal = px.timeline(
                cal_df.head(12), x_start="Start", x_end="Finish", y="asset_name", color="condition_band",
                color_discrete_map={"Excellent": "#10b981", "Good": "#38bdf8", "Warning": "#f59e0b", "Critical": "#f43f5e"},
            )
            fig_cal.update_layout(yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(style_space_fig(fig_cal, 340), use_container_width=True)

    with m_tabs[3]:
        w_left, w_right = st.columns([1.4, 1])
        with w_left:
            st.subheader("Work Order Tracking (`MAINTENANCE_RECORDS`)")
            st.dataframe(tickets_df, use_container_width=True, height=300)

            if not tickets_df.empty:
                u1, u2, u3 = st.columns([1.5, 1.5, 1])
                sel_tid = u1.selectbox("Select Ticket ID", tickets_df["maintenance_id"].tolist(), key="m2_tid")
                new_st = u2.selectbox("Update Status", ["Scheduled", "In Progress", "Completed"], key="m2_nst")
                if u3.button("Save Status", use_container_width=True, key="m2_save_wo"):
                    update_maintenance_ticket_status(int(sel_tid), new_st)
                    st.session_state.pop("maint_state", None)
                    st.success(f"Ticket #{sel_tid} updated to {new_st}!")
                    st.rerun()

        with w_right:
            st.subheader("Create Manual Work Order")
            with st.form("new_wo_form"):
                wo_asset = st.selectbox("Asset", scored_df[["asset_id", "asset_name"]].values.tolist(), format_func=lambda x: f"{x[0]} - {x[1]}")
                wo_issue = st.text_input("Issue / Task Description", "Scheduled Bearing Lubrication & Calibration")
                wo_date = st.date_input("Target Service Date")
                if st.form_submit_button("Create Work Order", type="primary"):
                    create_maintenance_ticket(int(wo_asset[0]), wo_issue, str(wo_date), "Scheduled")
                    st.session_state.pop("maint_state", None)
                    st.success("Work order created in MAINTENANCE_RECORDS!")
                    st.rerun()

        st.subheader("Asset Lifecycle Analytics (Lifespan Used % vs Health Score)")
        fig_lc = px.scatter(
            scored_df, x="life_used_pct", y="health_score", size="replacement_cost_usd",
            color="condition_band", hover_name="asset_name",
            color_discrete_map={"Excellent": "#10b981", "Good": "#38bdf8", "Warning": "#f59e0b", "Critical": "#f43f5e"},
            labels={"life_used_pct": "Expected Lifespan Used (%)", "health_score": "Current Health Score"},
        )
        st.plotly_chart(style_space_fig(fig_lc, 330), use_container_width=True)

    with m_tabs[4]:
        mc1, mc2 = st.columns([1, 1.2])
        with mc1:
            st.subheader("💬 Chat with LangGraph Maintenance Agent")
            if "maint_chat" not in st.session_state:
                st.session_state["maint_chat"] = [
                    {"role": "assistant", "content": "Hello! I am the FacilityOps Maintenance Agent. Ask me about **critical assets & RUL**, **open work orders**, or **asset lifecycle**."}
                ]
            for m in st.session_state["maint_chat"]:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])

            mq = st.chat_input("Ask Maintenance Agent...", key="m2_chat_in")
            if mq:
                st.session_state["maint_chat"].append({"role": "user", "content": mq})
                mres = answer_maintenance_question(mq, ms)
                st.session_state["maint_chat"].append({"role": "assistant", "content": f"{mres['answer']}\n\n_LangGraph Tool: `{mres['tool_used']}`_"})
                st.rerun()

        with mc2:
            st.subheader("LangGraph 5-Node Execution Trace & Action Plan")
            for step in ms["execution_trace"]:
                st.success(step)
            for rec in ms["recommendations"]:
                with st.container(border=True):
                    r1, r2 = st.columns([3.5, 1.5])
                    r1.markdown(f"**[{rec['priority']}] {rec['asset']}**")
                    r1.write(rec["action"])
                    r2.metric("Impact", rec["impact"])

            maint_html = f"""
            <html><body style="font-family:Arial,sans-serif;padding:24px;">
            <h1>Agentic FacilityOps AI — Milestone 2 Predictive Maintenance Report</h1>
            <p><b>Facility:</b> {CONFIG.facility_name} | <b>Assets Monitored:</b> {mkpis['assets_monitored']} |
            <b>Avg Health:</b> {mkpis['avg_health_score']}/100 | <b>Open Work Orders:</b> {mkpis['open_tickets']}</p>
            <h2>Recommended Maintenance Actions</h2>
            <ul>{''.join(f"<li><b>[{r['priority']}] {r['asset']}:</b> {r['action']} ({r['impact']})</li>" for r in ms['recommendations'])}</ul>
            </body></html>
            """
            st.download_button("📄 Download Maintenance Report (HTML)", data=maint_html, file_name="predictive_maintenance_report.html", mime="text/html")

# ==============================================================================
# MILESTONE 3: OCCUPANCY & SECURITY INTELLIGENCE
# ==============================================================================
else:
    with st.sidebar:
        st.caption("Milestone 3: Occupancy & Security Intelligence (Weeks 5–6)")
        st.info(f"**Building:** {CONFIG.facility_name}\n**Monitored Zones:** 8 Zones (1,550 Capacity)")

        st.subheader("📡 Live Occupancy & Access Stream")
        m3_t1, m3_t2 = st.columns(2)
        if m3_t1.button("➕ Normal Tick", use_container_width=True, key="m3_norm"):
            ev = simulate_m3_live_tick(inject_threat=False)
            st.session_state.pop("occ_sec_state", None)
            st.toast(f"Logged entry: {ev['person_id']} at {ev['zone_name']}")
        if m3_t2.button("🚨 Threat Tick", use_container_width=True, key="m3_threat"):
            simulate_m3_live_tick(inject_threat=True)
            st.session_state.pop("occ_sec_state", None)
            st.toast("Injected live Server Room tailgating + overcrowding event!")

        st.divider()
        if st.button("🔄 Regenerate Occ & Sec Dataset", use_container_width=True, key="m3_regen"):
            odf, sdf = generate_occupancy_and_security_datasets(days=30, seed=303)
            seed_milestone3_db(odf, sdf, reset=True)
            st.session_state.pop("occ_sec_state", None)
            st.success("Regenerated 30-day Zone Occupancy & Access Control logs!")

        openai_key_m3 = st.text_input("OpenAI API Key (Optional)", type="password", key="m3_oai")
        if st.button("🤖 Run Occ & Sec Agents", type="primary", use_container_width=True, key="m3_run"):
            st.session_state.pop("occ_sec_state", None)

    if "occ_sec_state" not in st.session_state:
        with st.spinner("Executing LangGraph Occupancy & Security Agents..."):
            st.session_state["occ_sec_state"] = run_occ_sec_agent(facility_id=1, openai_api_key=openai_key_m3)

    os_st = st.session_state["occ_sec_state"]
    okpis = os_st["kpis"]
    zone_df = os_st["zone_df"]
    zone_sum = os_st["zone_summary_df"]
    sec_logs = os_st["sec_logs_df"]
    val_df = os_st["val_df"]
    f_occ_df = os_st["forecast_df"]
    f_met = os_st["forecast_metrics"]

    st.markdown(f"""
    <div class="main-header">
        <div>
            <h2 style="margin:0;">🛡️ Occupancy & Security 3D Intelligence Center</h2>
            <div style="font-size:0.9rem; opacity:0.88;">
                {CONFIG.facility_name} &bull; Live Occupancy: {okpis['live_occupancy_count']}/{okpis['total_capacity']} &bull;
                Forecast Accuracy: {f_met['forecast_accuracy_pct']}%
            </div>
        </div>
        <div class="badge-live">● Live Monitoring</div>
    </div>
    """, unsafe_allow_html=True)

    ok1, ok2, ok3, ok4 = st.columns(4)
    ok1.markdown(f'<div class="kpi-card kpi-emerald"><div class="kpi-label">👥 Occupancy Rate</div><div class="kpi-value">{okpis["daytime_occ_rate_pct"]}%</div></div>', unsafe_allow_html=True)
    ok2.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-label">🪪 Active Visitors</div><div class="kpi-value">{okpis["active_visitors"]}</div></div>', unsafe_allow_html=True)
    ok3.markdown(f'<div class="kpi-card kpi-purple"><div class="kpi-label">🛡️ Security Events</div><div class="kpi-value">{okpis["security_events_cnt"]}</div></div>', unsafe_allow_html=True)
    ok4.markdown(f'<div class="kpi-card kpi-red"><div class="kpi-label">🚫 Unauthorized Access</div><div class="kpi-value">{okpis["unauthorized_cnt"]}</div></div>', unsafe_allow_html=True)

    st.write("")
    m3_tabs = st.tabs([
        "🏢 3D Zone Occupancy & Utilization",
        "🔥 Heatmaps & Forecast (≥80%)",
        "🛡️ Security, Access & CCTV",
        "🤖 LangGraph Occupancy & Security Agents",
    ])

    with m3_tabs[0]:
        c_3d_m3, c_zstats = st.columns([1.05, 1.35])
        with c_3d_m3:
            specs = []
            for i in range(1, 11):
                fname = f"Floor {i:02d}"
                if i == 10:
                    clr, lbl = "#f43f5e", "Restricted NOC"
                elif i in [6, 7, 8]:
                    clr, lbl = "#38bdf8", "71% Eng Floors"
                elif i in [3, 4, 5]:
                    clr, lbl = "#10b981", "68% Ops/HR"
                elif i == 2:
                    clr, lbl = "#f59e0b", "Cafeteria Peak"
                elif i == 1:
                    clr, lbl = "#a855f7", "Lobby & Visitors"
                else:
                    clr, lbl = "#6366f1", "Exec Suites"
                specs.append({
                    "floor_label": fname,
                    "color": clr,
                    "value_label": lbl,
                    "hover_text": f"<b>{fname}</b><br>Status: {lbl}<br>Building Occupancy: {okpis['daytime_occ_rate_pct']}%",
                })
            st.plotly_chart(build_3d_tower_figure(specs, "3D Occupancy & Security Zone Map"), use_container_width=True)

        with c_zstats:
            st.subheader("Zone Occupancy Distribution")
            zcat_df = pd.DataFrame({"Zone Category": list(okpis["zone_category_dist"].keys()), "Occupancy (%)": list(okpis["zone_category_dist"].values())})
            fig_zcat = px.bar(
                zcat_df, x="Occupancy (%)", y="Zone Category", orientation="h", color="Zone Category", text="Occupancy (%)",
                color_discrete_sequence=["#38bdf8", "#10b981", "#a855f7", "#64748b"],
            )
            fig_zcat.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_zcat.update_layout(showlegend=False, xaxis=dict(range=[0, 105]), yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(style_space_fig(fig_zcat, 215), use_container_width=True)

            st.subheader("Room & Zone Utilization vs. Capacity")
            fig_zutil = px.bar(zone_sum, y="zone_name", x=["avg_util_pct", "peak_util_pct"], barmode="group", orientation="h", labels={"value": "Utilization (%)", "zone_name": "Zone"})
            fig_zutil.add_vline(x=90, line_dash="dash", line_color="#f43f5e", annotation_text="Overcrowding (90%)")
            fig_zutil.update_layout(yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(style_space_fig(fig_zutil, 240), use_container_width=True)

        st.subheader("Workspace Allocation & Overcrowding Analytics")
        st.dataframe(zone_sum, use_container_width=True)

        if not okpis["overcrowded_df"].empty:
            st.warning(f"Detected {okpis['overcrowding_count']} Overcrowding Event(s) (≥90% Capacity):")
            st.dataframe(okpis["overcrowded_df"].head(15), use_container_width=True, height=200)

    with m3_tabs[1]:
        st.subheader("Milestone 3 Evaluation: Occupancy Forecasting Accuracy (Target ≥ 80%)")
        fm1, fm2, fm3, fm4 = st.columns(4)
        f_acc = f_met["forecast_accuracy_pct"]
        fm1.metric("Forecast Accuracy", f"{f_acc}%", "PASS (≥80%)" if f_acc >= 80 else "BELOW TARGET")
        fm2.metric("Mean Absolute Error (MAE)", f"{f_met['mae']} people")
        fm3.metric("RMSE", f"{f_met['rmse']} people")
        fm4.metric("R² Score", f"{f_met['r2_pct']}%")

        h_col, f_col = st.columns(2)
        with h_col:
            st.subheader("Building Occupancy Heatmap (Day × Hour)")
            b_hm = zone_df.groupby("timestamp")["occupancy_count"].sum().reset_index()
            b_hm["Hour"] = b_hm["timestamp"].dt.hour
            b_hm["Day"] = b_hm["timestamp"].dt.day_name()
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            piv = b_hm.pivot_table(index="Day", columns="Hour", values="occupancy_count", aggfunc="mean").reindex(days)
            st.plotly_chart(style_space_fig(px.imshow(piv, aspect="auto", color_continuous_scale="Viridis"), 360), use_container_width=True)

        with f_col:
            st.subheader("48-Hour Facility Usage Forecast")
            fig_occ_fc = go.Figure()
            fig_occ_fc.add_trace(go.Scatter(x=val_df["timestamp"].tail(48), y=val_df["actual_occupancy"].tail(48), name="Actual Occupancy", line=dict(color="#94a3b8")))
            fig_occ_fc.add_trace(go.Scatter(x=f_occ_df["timestamp"], y=f_occ_df["predicted_occupancy"], name="48h Forecast", line=dict(color="#10b981", dash="dash", width=2.5)))
            fig_occ_fc.add_trace(go.Scatter(
                x=pd.concat([f_occ_df["timestamp"], f_occ_df["timestamp"][::-1]]),
                y=pd.concat([f_occ_df["upper_bound"], f_occ_df["lower_bound"][::-1]]),
                fill="toself", fillcolor="rgba(16,185,129,0.18)", line=dict(color="rgba(255,255,255,0)"), name="90% Confidence",
            ))
            fig_occ_fc.update_layout(yaxis_title="Occupants")
            st.plotly_chart(style_space_fig(fig_occ_fc, 360), use_container_width=True)

    with m3_tabs[2]:
        s_left, s_right = st.columns(2)
        threats_only = sec_logs[sec_logs["is_threat"] == 1]
        with s_left:
            st.subheader("Security Incidents by Severity")
            if not threats_only.empty:
                sev_df = threats_only["severity"].value_counts().reset_index()
                sev_df.columns = ["Severity", "Count"]
                fig_sev = px.pie(
                    sev_df, names="Severity", values="Count", hole=0.45, color="Severity",
                    color_discrete_map={"Critical": "#f43f5e", "High": "#f97316", "Medium": "#eab308"},
                )
                st.plotly_chart(style_space_fig(fig_sev, 320), use_container_width=True)

        with s_right:
            st.subheader("Access Logs by Person Type & Grant Status")
            acc_grp = sec_logs.groupby(["person_type", "access_granted"]).size().reset_index(name="Count")
            acc_grp["Status"] = acc_grp["access_granted"].map({1: "Granted", 0: "Denied / Unauthorized"})
            fig_acc = px.bar(acc_grp, x="person_type", y="Count", color="Status", barmode="group", color_discrete_map={"Granted": "#10b981", "Denied / Unauthorized": "#f43f5e"})
            st.plotly_chart(style_space_fig(fig_acc, 320), use_container_width=True)

        st.subheader("Incident Investigation & Visitor Movement Feed (`ACCESS_CONTROL_LOGS`)")
        f1, f2 = st.columns(2)
        show_only_threats = f1.checkbox("Show Unauthorized / Threat Events Only", value=True, key="m3_threats_only")
        sel_zone_filter = f2.selectbox("Filter by Zone", ["All Zones"] + sorted(sec_logs["zone_name"].unique().tolist()), key="m3_zone_flt")

        filtered_logs = threats_only if show_only_threats else sec_logs
        if sel_zone_filter != "All Zones":
            filtered_logs = filtered_logs[filtered_logs["zone_name"] == sel_zone_filter]
        st.dataframe(filtered_logs.head(100), use_container_width=True, height=280)

    with m3_tabs[3]:
        oc1, oc2 = st.columns([1, 1.2])
        with oc1:
            st.subheader("💬 Chat with Occupancy & Security Agents")
            if "occ_sec_chat" not in st.session_state:
                st.session_state["occ_sec_chat"] = [
                    {"role": "assistant", "content": "Hello! Ask me about **unauthorized access & CCTV**, **zone space utilization**, or **occupancy forecast accuracy**."}
                ]
            for m in st.session_state["occ_sec_chat"]:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])

            oq = st.chat_input("Ask Occupancy & Security Agents...", key="m3_chat_in")
            if oq:
                st.session_state["occ_sec_chat"].append({"role": "user", "content": oq})
                ores = answer_occ_sec_question(oq, os_st)
                st.session_state["occ_sec_chat"].append({"role": "assistant", "content": f"{ores['answer']}\n\n_LangGraph Tool: `{ores['tool_used']}`_"})
                st.rerun()

        with oc2:
            st.subheader("Cross-Agent LangGraph Execution Trace & Insights")
            for step in os_st["execution_trace"]:
                st.success(step)
            for rec in os_st["recommendations"]:
                with st.container(border=True):
                    r1, r2 = st.columns([3.5, 1.5])
                    r1.markdown(f"**[{rec['priority']}] {rec['agent']}**")
                    r1.write(rec["action"])
                    r2.metric("Impact", rec["impact"])

            st.subheader("Persisted Section 9 `SECURITY_EVENTS` Table")
            st.dataframe(load_security_events(1).head(25), use_container_width=True, height=210)