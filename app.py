import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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

st.set_page_config(
    page_title="Agentic FacilityOps AI Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(95deg, #0f172a 0%, #1d4ed8 100%);
        padding: 1.2rem 1.6rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .kpi-card {
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 6px rgba(15,23,42,0.04);
    }
    .kpi-green { background: #ecfdf5; border-left: 5px solid #10b981; }
    .kpi-blue { background: #eff6ff; border-left: 5px solid #3b82f6; }
    .kpi-emerald { background: #f0fdf4; border-left: 5px solid #16a34a; }
    .kpi-purple { background: #faf5ff; border-left: 5px solid #9333ea; }
    .kpi-label { font-size: 0.82rem; color: #475569; font-weight: 600; }
    .kpi-value { font-size: 1.75rem; color: #0f172a; font-weight: 800; }
    .badge-live {
        background: #dcfce7; color: #166534; padding: 0.35rem 0.85rem;
        border-radius: 999px; font-size: 0.82rem; font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# Initialize databases & datasets for both milestones
ensure_data_ready()
ensure_milestone2_data_ready()

with st.sidebar:
    st.title("⚡ FacilityOps AI")
    active_milestone = st.radio(
        "Select Platform Module",
        ["⚡ Milestone 1: Energy Intelligence", "🔧 Milestone 2: Predictive Maintenance"],
        index=1,
    )
    st.divider()

# ==============================================================================
# MILESTONE 1: ENERGY INTELLIGENCE & MONITORING
# ==============================================================================
if active_milestone == "⚡ Milestone 1: Energy Intelligence":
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
        "🏢 Floor Digital Twin (1–10)",
        "🎛️ Lighting & HVAC Simulator",
        "🔥 Heatmaps & Water",
        "🎯 Anomaly Benchmark (≥85%) & Forecast",
        "🤖 LangGraph Agent & Chat",
        "🗄️ DB Tokens & SQL Console",
    ])

    # -------------------- M1 TAB 1: LIVE GAUGES & OVERVIEW --------------------
    with tabs[0]:
        curr_water = kpis.get("current_water_lph", round(float(df["water_usage"].iloc[-1]), 1))
        avg_water = kpis.get("avg_water_lph", round(float(df["water_usage"].mean()), 1))
        peak_water = kpis.get("peak_water_lph", round(float(df["water_usage"].max()), 1))

        g1, g2, g3, g4, g5 = st.columns(5)

        def make_gauge(title: str, value: float, max_val: float, suffix: str, color: str):
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=value,
                number={"suffix": suffix, "font": {"size": 22}},
                title={"text": title, "font": {"size": 13}},
                gauge={
                    "axis": {"range": [0, max_val]},
                    "bar": {"color": color},
                    "bgcolor": "#f1f5f9",
                },
            ))
            fig.update_layout(height=210, margin=dict(l=30, r=30, t=45, b=15))
            return fig

        g1.plotly_chart(make_gauge("Current Power", kpis["current_kw"], 650, " kW", "#2563eb"), use_container_width=True)
        g2.plotly_chart(make_gauge("Peak Demand", kpis["peak_kw"], 700, " kW", "#dc2626"), use_container_width=True)
        g3.plotly_chart(make_gauge("Water Flow Rate", curr_water, max(4500, peak_water), " L/h", "#0284c7"), use_container_width=True)
        g4.plotly_chart(make_gauge("Efficiency Score", kpis["efficiency_score"], 100, "%", "#10b981"), use_container_width=True)
        g5.plotly_chart(make_gauge("Avg HVAC COP", kpis["avg_hvac_cop"], 5.0, "", "#7c3aed"), use_container_width=True)

        w1, w2, w3, w4 = st.columns(4)
        w1.metric("💧 Total Water Consumed", f"{kpis['total_water_kl']:,.1f} kL", f"{kpis['total_water_kl']*1000:,.0f} Liters")
        w2.metric("💧 Current Water Flow", f"{curr_water:,.1f} L/hr")
        w3.metric("💧 Avg Water Flow", f"{avg_water:,.1f} L/hr")
        w4.metric("🚨 Peak Water Spike", f"{peak_water:,.1f} L/hr")

        c_ts, c_dist = st.columns([2, 1])
        with c_ts:
            st.subheader("Electricity & Water Meter Readings (Live Overlay)")
            fig_e = go.Figure()
            fig_e.add_trace(go.Scatter(
                x=df["timestamp"], y=df["electricity_usage"],
                mode="lines", name="Electricity (kWh)", line=dict(color="#2563eb", width=2),
            ))
            fig_e.add_trace(go.Scatter(
                x=df["timestamp"], y=df["water_usage"],
                mode="lines", name="Water (L/hr)", line=dict(color="#0ea5e9", width=1.8),
                yaxis="y2",
            ))
            anom = df[df["is_anomaly_pred"] == 1]
            fig_e.add_trace(go.Scatter(
                x=anom["timestamp"], y=anom["electricity_usage"], mode="markers", name="Detected Anomaly",
                marker=dict(color="#ef4444", size=9, symbol="diamond"), text=anom["predicted_cause"],
            ))
            fig_e.update_layout(
                height=360,
                margin=dict(l=10, r=10, t=20, b=10),
                yaxis=dict(title="Electricity (kWh)"),
                yaxis2=dict(title="Water (L/hr)", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_e, use_container_width=True)

        with c_dist:
            st.subheader("Subsystem Energy Distribution")
            dist_df = pd.DataFrame({"System": list(kpis["distribution"].keys()), "Share (%)": list(kpis["distribution"].values())})
            fig_d = px.bar(
                dist_df, x="Share (%)", y="System", orientation="h", color="System", text="Share (%)",
                color_discrete_sequence=["#2563eb", "#10b981", "#8b5cf6", "#64748b"],
            )
            fig_d.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_d.update_layout(
                height=360, showlegend=False,
                xaxis=dict(range=[0, 60]), yaxis=dict(categoryorder="total ascending"),
                margin=dict(l=10, r=30, t=20, b=10),
            )
            st.plotly_chart(fig_d, use_container_width=True)

        st.subheader("Latest Utility Meter Readings (Electricity, Water & HVAC)")
        latest_meters = df[[
            "timestamp", "electricity_usage", "water_usage", "hvac_kw",
            "lighting_kw", "equipment_kw", "hvac_cop", "occupancy_count", "predicted_cause"
        ]].tail(24).sort_values("timestamp", ascending=False)
        st.dataframe(latest_meters, use_container_width=True, height=250)

    # -------------------- M1 TAB 2: FLOOR DIGITAL TWIN --------------------
    with tabs[1]:
        st.subheader("Office Building Floor-by-Floor Energy Digital Twin (Floors 1–10)")
        if not floor_summary.empty:
            fc1, fc2 = st.columns([1.3, 1])
            with fc1:
                fig_tree = px.treemap(
                    floor_summary,
                    path=["floor_name", "department"],
                    values="total_kwh",
                    color="kwh_per_occupant",
                    color_continuous_scale="RdYlGn_r",
                    title="Energy Consumption Treemap (Colored by kWh / Occupant)",
                )
                fig_tree.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_tree, use_container_width=True)

            with fc2:
                fig_fbar = px.bar(
                    floor_summary, y="floor_name", x=["hvac_kwh", "lighting_kwh", "equipment_kwh"],
                    orientation="h", title="Subsystem Load by Floor (kWh)",
                )
                fig_fbar.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(categoryorder="total ascending"))
                st.plotly_chart(fig_fbar, use_container_width=True)

            st.dataframe(floor_summary, use_container_width=True)

    # -------------------- M1 TAB 3: WHAT-IF SIMULATOR --------------------
    with tabs[2]:
        st.subheader("Interactive Lighting Schedule & HVAC Setpoint Optimizer")
        s1, s2, s3, s4 = st.columns(4)
        l_start = s1.slider("Lighting Start Hour", 6, 10, 8)
        l_end = s2.slider("Lighting End Hour", 16, 21, 18)
        daylight_dim = s3.slider("Daylight Harvesting Dim (%)", 0, 45, 20, 5)
        hvac_sp = s4.slider("Office HVAC Setpoint (°C)", 21.0, 25.5, 23.5, 0.5)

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
        fig_sim.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="kWh (Last 7 Days)")
        st.plotly_chart(fig_sim, use_container_width=True)

    # -------------------- M1 TAB 4: HEATMAPS & WATER --------------------
    with tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Hourly Energy Heatmap (Day × Hour)")
            hm = df.copy()
            hm["Hour"] = hm["timestamp"].dt.hour
            hm["Day"] = hm["timestamp"].dt.day_name()
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            piv = hm.pivot_table(index="Day", columns="Hour", values="electricity_usage", aggfunc="mean").reindex(days)
            st.plotly_chart(px.imshow(piv, aspect="auto", color_continuous_scale="YlOrRd"), use_container_width=True)

        with c2:
            st.subheader("Water Consumption & Leak Detection")
            fig_w = go.Figure()
            fig_w.add_trace(go.Scatter(x=df["timestamp"], y=df["water_usage"], name="Water (L/hr)", line=dict(color="#0284c7")))
            w_anom = df[df["predicted_cause"] == "Water Surge / Potential Leak"]
            fig_w.add_trace(go.Scatter(x=w_anom["timestamp"], y=w_anom["water_usage"], mode="markers", name="Leak/Surge", marker=dict(color="#dc2626", size=10, symbol="x")))
            fig_w.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_w, use_container_width=True)

    # -------------------- M1 TAB 5: ANOMALY BENCHMARK & FORECAST --------------------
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
            fig_cm = px.imshow(
                cm, text_auto=True, color_continuous_scale="Blues",
                x=["Pred Normal", "Pred Anomaly"], y=["Actual Normal", "Actual Anomaly"], title="Confusion Matrix",
            )
            fig_cm.update_layout(height=320, coloraxis_showscale=False)
            st.plotly_chart(fig_cm, use_container_width=True)

        with c_fc:
            hist = df.tail(72)
            fig_f = go.Figure()
            fig_f.add_trace(go.Scatter(x=hist["timestamp"], y=hist["electricity_usage"], name="Historical (72h)", line=dict(color="#475569")))
            fig_f.add_trace(go.Scatter(x=forecast_df["timestamp"], y=forecast_df["predicted_kwh"], name="48h Forecast", line=dict(color="#2563eb", dash="dash")))
            fig_f.add_trace(go.Scatter(
                x=pd.concat([forecast_df["timestamp"], forecast_df["timestamp"][::-1]]),
                y=pd.concat([forecast_df["upper_bound"], forecast_df["lower_bound"][::-1]]),
                fill="toself", fillcolor="rgba(37,99,235,0.15)", line=dict(color="rgba(255,255,255,0)"), name="90% Confidence",
            ))
            fig_f.update_layout(height=320, title="48-Hour Future Demand Forecast (Gradient Boosting)")
            st.plotly_chart(fig_f, use_container_width=True)

    # -------------------- M1 TAB 6: LANGGRAPH ENERGY AGENT --------------------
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

    # -------------------- M1 TAB 7: DB TOKENS & SQL CONSOLE --------------------
    with tabs[6]:
        st.subheader("Database Configuration, Security Token & Schema Explorer")
        st.code(f"DB Backend: {CONFIG.db_url}\nActive DB Access Token: {CONFIG.db_access_token}", language="text")

        t1, t2 = st.columns([1, 1])
        with t1:
            tbl = st.selectbox("Inspect Section 9 Table", [
                "FACILITIES", "ASSETS", "ENERGY_USAGE", "IOT_HVAC_TELEMETRY",
                "FLOOR_TELEMETRY", "OCCUPANCY_RECORDS", "MAINTENANCE_RECORDS",
                "COST_REPORTS", "ALERTS", "SECURITY_EVENTS",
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
else:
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
            <h2 style="margin:0;">🔧 Predictive Maintenance Command Center</h2>
            <div style="font-size:0.9rem; opacity:0.88;">
                {CONFIG.facility_name} &bull; Avg Fleet Health: {mkpis['avg_health_score']}/100 &bull; ML Fault Accuracy: {ml_metrics['accuracy']}%
            </div>
        </div>
        <div class="badge-live">● Live Asset Monitoring ({mkpis['assets_monitored']} Assets)</div>
    </div>
    """, unsafe_allow_html=True)

    mk1, mk2, mk3, mk4 = st.columns(4)
    mk1.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-label">🏢 Assets Monitored</div><div class="kpi-value">{mkpis["assets_monitored"]}</div></div>', unsafe_allow_html=True)
    mk2.markdown(f'<div class="kpi-card kpi-emerald"><div class="kpi-label">🎫 Open Work Orders</div><div class="kpi-value">{mkpis["open_tickets"]} <span style="font-size:0.9rem;color:#64748b;">({mkpis["total_tickets"]} total)</span></div></div>', unsafe_allow_html=True)
    mk3.markdown(f'<div class="kpi-card kpi-purple"><div class="kpi-label">⚠️ Predicted Failures</div><div class="kpi-value">{mkpis["predicted_failures"]}</div></div>', unsafe_allow_html=True)
    mk4.markdown(f'<div class="kpi-card kpi-green"><div class="kpi-label">📉 Downtime Reduction</div><div class="kpi-value">{mkpis["downtime_reduction_pct"]}%</div></div>', unsafe_allow_html=True)

    st.write("")
    m_tabs = st.tabs([
        "🏥 Fleet Health & Condition Scores",
        "📈 Multi-Sensor Diagnostics & ML",
        "🔮 Failure Risk & Schedule Calendar",
        "🛠️ Work Orders & Lifecycle",
        "🤖 LangGraph Maintenance Agent",
    ])

    # -------------------- M2 TAB 1: FLEET HEALTH & CONDITION SCORES --------------------
    with m_tabs[0]:
        c_dist, c_gauge = st.columns([1, 1.4])
        with c_dist:
            st.subheader("Equipment Health Distribution")
            h_dist = pd.DataFrame({
                "Condition": list(mkpis["health_distribution"].keys()),
                "Share (%)": list(mkpis["health_distribution"].values()),
            })
            fig_hd = px.bar(
                h_dist, x="Share (%)", y="Condition", orientation="h", color="Condition", text="Share (%)",
                color_discrete_map={"Excellent": "#10b981", "Good": "#3b82f6", "Warning": "#f59e0b", "Critical": "#ef4444"},
            )
            fig_hd.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_hd.update_layout(height=300, showlegend=False, xaxis=dict(range=[0, 100]), margin=dict(l=10, r=30, t=10, b=10))
            st.plotly_chart(fig_hd, use_container_width=True)

        with c_gauge:
            st.subheader("Selected Asset Live Sensor Gauges")
            inspect_asset_name = st.selectbox("Inspect Office Asset", scored_df["asset_name"].tolist(), key="m2_inspect")
            arow = scored_df[scored_df["asset_name"] == inspect_asset_name].iloc[0]

            ag1, ag2, ag3, ag4 = st.columns(4)

            def asset_gauge(title, val, max_v, suffix, clr):
                fg = go.Figure(go.Indicator(
                    mode="gauge+number", value=val, number={"suffix": suffix, "font": {"size": 20}},
                    title={"text": title, "font": {"size": 12}},
                    gauge={"axis": {"range": [0, max_v]}, "bar": {"color": clr}},
                ))
                fg.update_layout(height=195, margin=dict(l=25, r=25, t=40, b=10))
                return fg

            ag1.plotly_chart(asset_gauge("Health Score", arow["health_score"], 100, "", "#10b981" if arow["health_score"] >= 70 else "#ef4444"), use_container_width=True)
            ag2.plotly_chart(asset_gauge("Vibration", arow["vibration_mm_s"], 10.0, " mm/s", "#f59e0b"), use_container_width=True)
            ag3.plotly_chart(asset_gauge("Motor Temp", arow["motor_temp_c"], 100.0, " °C", "#dc2626"), use_container_width=True)
            ag4.plotly_chart(asset_gauge("7d Fail Risk", arow["failure_risk_7d_pct"], 100.0, "%", "#7c3aed"), use_container_width=True)

        st.subheader("All Monitored Office Assets — Condition & Risk Matrix")
        st.dataframe(
            scored_df[[
                "asset_id", "asset_name", "asset_type", "location_floor", "criticality",
                "health_score", "condition_band", "failure_risk_7d_pct", "rul_days",
                "vibration_mm_s", "motor_temp_c", "pressure_psi", "recommended_service_date",
            ]],
            use_container_width=True, height=340,
        )

    # -------------------- M2 TAB 2: MULTI-SENSOR DIAGNOSTICS & ML --------------------
    with m_tabs[1]:
        st.subheader("IoT Sensor Trend & Abnormal Behavior Detection")
        sel_id = int(scored_df[scored_df["asset_name"] == inspect_asset_name].iloc[0]["asset_id"])
        hist_s = load_asset_telemetry(sel_id)

        sc1, sc2 = st.columns(2)
        with sc1:
            fig_v = go.Figure()
            fig_v.add_trace(go.Scatter(x=hist_s["timestamp"], y=hist_s["vibration_mm_s"], name="Vibration (mm/s)", line=dict(color="#f59e0b", width=2)))
            fig_v.add_hline(y=4.5, line_dash="dash", line_color="red", annotation_text="ISO Fault Threshold (4.5 mm/s)")
            fig_v.update_layout(height=320, title=f"{inspect_asset_name} — Vibration Trend", yaxis_title="mm/s")
            st.plotly_chart(fig_v, use_container_width=True)

        with sc2:
            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(x=hist_s["timestamp"], y=hist_s["motor_temp_c"], name="Motor Temp (°C)", line=dict(color="#dc2626", width=2)))
            fig_t.add_hline(y=70.0, line_dash="dash", line_color="red", annotation_text="Thermal Threshold (70°C)")
            fig_t.update_layout(height=320, title=f"{inspect_asset_name} — Motor Temperature Trend", yaxis_title="°C")
            st.plotly_chart(fig_t, use_container_width=True)

        st.subheader("RandomForest Fault Classification Evaluation")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Fault Detection Accuracy", f"{ml_metrics['accuracy']}%")
        e2.metric("Precision", f"{ml_metrics['precision']}%")
        e3.metric("Recall", f"{ml_metrics['recall']}%")
        e4.metric("F1 Score", f"{ml_metrics['f1_score']}%")

    # -------------------- M2 TAB 3: FAILURE PREDICTIONS & CALENDAR --------------------
    with m_tabs[2]:
        p1, p2 = st.columns(2)
        with p1:
            st.subheader("7-Day Failure Risk Ranking (%)")
            fig_risk = px.bar(
                scored_df.head(10), x="failure_risk_7d_pct", y="asset_name", orientation="h",
                color="condition_band",
                color_discrete_map={"Excellent": "#10b981", "Good": "#3b82f6", "Warning": "#f59e0b", "Critical": "#ef4444"},
            )
            fig_risk.update_layout(height=380, yaxis=dict(categoryorder="total ascending"), xaxis_title="7-Day Failure Probability (%)")
            st.plotly_chart(fig_risk, use_container_width=True)

        with p2:
            st.subheader("Remaining Useful Life (RUL Days)")
            fig_rul = px.bar(
                scored_df.head(10), x="rul_days", y="asset_name", orientation="h",
                color="rul_days", color_continuous_scale="RdYlGn",
            )
            fig_rul.update_layout(height=380, yaxis=dict(categoryorder="total descending"), xaxis_title="Estimated Days Before Failure")
            st.plotly_chart(fig_rul, use_container_width=True)

        st.subheader("Predictive Maintenance Schedule Calendar")
        cal_df = scored_df[scored_df["condition_band"].isin(["Critical", "Warning", "Good"])].copy()
        if not cal_df.empty:
            cal_df["Start"] = pd.to_datetime(cal_df["recommended_service_date"])
            cal_df["Finish"] = cal_df["Start"] + pd.Timedelta(days=1)
            fig_cal = px.timeline(
                cal_df.head(12), x_start="Start", x_end="Finish", y="asset_name", color="condition_band",
                color_discrete_map={"Excellent": "#10b981", "Good": "#3b82f6", "Warning": "#f59e0b", "Critical": "#ef4444"},
            )
            fig_cal.update_layout(height=340, yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(fig_cal, use_container_width=True)

    # -------------------- M2 TAB 4: WORK ORDERS & LIFECYCLE --------------------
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
                wo_asset = st.selectbox(
                    "Asset",
                    scored_df[["asset_id", "asset_name"]].values.tolist(),
                    format_func=lambda x: f"{x[0]} - {x[1]}",
                )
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
            color_discrete_map={"Excellent": "#10b981", "Good": "#3b82f6", "Warning": "#f59e0b", "Critical": "#ef4444"},
            labels={"life_used_pct": "Expected Lifespan Used (%)", "health_score": "Current Health Score"},
        )
        fig_lc.update_layout(height=330)
        st.plotly_chart(fig_lc, use_container_width=True)

    # -------------------- M2 TAB 5: LANGGRAPH MAINTENANCE AGENT --------------------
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