import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# Optional: Gemini API for Tab 3 (AI Outreach & Executive Brief)
try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# ---------------------------------------------------------
# 1. PAGE CONFIG & DATA LOADING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Preventive Screening & Star Ratings Forecaster",
    page_icon="🏥",
    layout="wide",
)

@st.cache_data
def load_data():
    df = pd.read_csv("clean_ny_primary_care_star_forecaster.csv", dtype={"NPI": str, "Rndrng_Prvdr_Zip5": str})
    benchmarks = pd.read_csv("measure_allowed_benchmarks.csv")
    # Build readable display label for provider dropdown
    df["Provider_Label"] = (
        df["Rndrng_Prvdr_Last_Org_Name"].fillna("").astype(str)
        + ", "
        + df["Rndrng_Prvdr_First_Name"].fillna("").astype(str)
        + " ("
        + df["Rndrng_Prvdr_City"].fillna("").astype(str)
        + " | NPI: "
        + df["NPI"]
        + ")"
    )
    return df, benchmarks

df, benchmarks = load_data()

# Dynamically detect which preventive measure rate columns exist
rate_cols = [c for c in df.columns if c.endswith("_Rate_Proxy")]
measure_options = {c.replace("_Rate_Proxy", ""): c for c in rate_cols}
measure_names = list(measure_options.keys())

# Helper to get median Medicare allowed amount for a measure
def get_allowed_amt(measure_key):
    if measure_key == "AWV_Total":
        sub = benchmarks[benchmarks["Measure_Group"].isin(["AWV_Initial", "AWV_Subsequent"])]
        if not sub.empty:
            return float(sub["Median_Allowed_Amt"].mean())
        return 135.0
    sub = benchmarks[benchmarks["Measure_Group"] == measure_key]
    if not sub.empty:
        return float(sub["Median_Allowed_Amt"].iloc[0])
    return 100.0

# ---------------------------------------------------------
# 2. SIDEBAR FILTERS & HEADER
# ---------------------------------------------------------
st.title("🏥 Preventive Screening & Star Ratings Opportunity Forecaster")
st.caption(
    "Data Source: Real 2024 CMS Medicare Physician & Other Practitioners PUFs + PY 2024 MIPS Performance Scores (New York State Primary Care)"
)

with st.sidebar:
    st.header("Global Filters")
    selected_measure = st.selectbox(
        "Preventive Measure",
        options=measure_names,
        index=measure_names.index("AWV_Total") if "AWV_Total" in measure_names else 0,
    )
    selected_specialties = st.multiselect(
        "Primary Care Specialty",
        options=sorted(df["Rndrng_Prvdr_Type"].dropna().unique()),
        default=sorted(df["Rndrng_Prvdr_Type"].dropna().unique()),
    )
    min_panel = st.slider("Minimum Medicare Panel Size (Benes)", 11, 500, 50, step=10)

    st.divider()
    st.subheader("AI Assistant Settings")
    gemini_api_key = st.text_input(
        "Gemini API Key (optional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Add a Google AI Studio key to generate live AI memos in Tab 3.",
    )

# Apply global filters
filtered_df = df[
    (df["Rndrng_Prvdr_Type"].isin(selected_specialties))
    & (df["Total_Panel_Benes"] >= min_panel)
].copy()

rate_col = measure_options[selected_measure]
count_col = selected_measure if selected_measure in filtered_df.columns else None

# Providers with non-null reported preventive counts (unsuppressed by CMS)
# Exclude 0s (which represent CMS-suppressed <11 benes or uncaptured codes in the subset CSV)
active_df = filtered_df[filtered_df[rate_col] > 0].copy()
peer_median_rate = active_df[rate_col].median() if not active_df.empty else 0.0
peer_p75_rate = active_df[rate_col].quantile(0.75) if not active_df.empty else 0.0
allowed_amt = get_allowed_amt(selected_measure)

# ---------------------------------------------------------
# 3. THREE-TAB LAYOUT
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Tab 1: Executive Dashboard",
    "🎯 Tab 2: Gap-Closure & Revenue Simulator",
    "🤖 Tab 3: AI Outreach & Executive Brief",
])

# === TAB 1: ANALYTICAL DASHBOARD (PART III) ===
with tab1:
    st.subheader(f"Analytical Evidence: {selected_measure.replace('_', ' ')} Performance")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Primary Care NPIs", f"{len(filtered_df):,}")
    k2.metric("Medicare Beneficiaries", f"{int(filtered_df['Total_Panel_Benes'].sum()):,}")
    k3.metric(
        "Reporting NPIs (Unsuppressed)",
        f"{len(active_df):,}",
        help="CMS suppresses counts < 11 beneficiaries for privacy.",
    )
    k4.metric("Median Screening Rate Proxy", f"{peer_median_rate * 100:.1f}%")

    c1, c2 = st.columns(2)

    with c1:
        if not active_df.empty:
            fig_hist = px.box(
                active_df,
                x="Rndrng_Prvdr_Type",
                y=rate_col,
                color="Rndrng_Prvdr_Type",
                title=f"{selected_measure.replace('_', ' ')} Rate Proxy by Specialty",
                labels={rate_col: "Screening Rate Proxy", "Rndrng_Prvdr_Type": "Specialty"},
            )
            fig_hist.update_layout(showlegend=False, yaxis_tickformat=".0%")
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No unsuppressed records for this filter combination.")

    with c2:
        scatter_df = active_df.dropna(subset=["final_mips_score"]).copy()
        if not scatter_df.empty:
            fig_scat = px.scatter(
                scatter_df,
                x=rate_col,
                y="final_mips_score",
                color="Rndrng_Prvdr_Type",
                size="Total_Panel_Benes",
                hover_data=["Rndrng_Prvdr_Last_Org_Name", "Rndrng_Prvdr_City", "quality_category_score"],
                title="Screening Rate Proxy vs. Final MIPS Quality Score",
                labels={rate_col: "Screening Rate Proxy", "final_mips_score": "Final MIPS Score"},
                opacity=0.65,
            )
            fig_scat.update_layout(xaxis_tickformat=".0%")
            st.plotly_chart(fig_scat, use_container_width=True)
        else:
            st.info("No matched MIPS scores available for the currently filtered providers.")

    # Top Cities with Opportunity
    if not active_df.empty:
        city_summary = (
            active_df.groupby("Rndrng_Prvdr_City", as_index=False)
            .agg(
                Providers=("NPI", "count"),
                Total_Benes=("Total_Panel_Benes", "sum"),
                Avg_Rate=(rate_col, "mean"),
            )
            .sort_values("Total_Benes", ascending=False)
            .head(15)
        )
        fig_city = px.bar(
            city_summary,
            x="Rndrng_Prvdr_City",
            y="Avg_Rate",
            color="Total_Benes",
            title="Top 15 NY Cities by Medicare Volume — Average Screening Rate Proxy",
            labels={"Rndrng_Prvdr_City": "City", "Avg_Rate": "Avg Rate Proxy", "Total_Benes": "Total Benes"},
        )
        fig_city.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig_city, use_container_width=True)

# === TAB 2: FUNCTIONAL PILOT SIMULATOR (PART IV) ===
with tab2:
    st.subheader("Interactive Gap-Closure & Revenue Opportunity Simulator")
    st.write(
        "Select a real NY primary care provider below to benchmark their screening performance against peers "
        "and model the revenue upside of closing preventive care gaps."
    )

    if active_df.empty:
        st.warning(
            f"No providers have reported (unsuppressed) data for **{selected_measure.replace('_', ' ')}** "
            "matching your current sidebar filters. Try lowering the Minimum Medicare Panel Size or selecting another measure."
        )
        st.stop()

    sim_pool = active_df
    if sim_pool.empty:
        st.warning("No providers match your current sidebar filters. Please loosen the filters.")
        st.stop()

    sel_label = st.selectbox("Select a Provider / Practice", options=sim_pool["Provider_Label"].sort_values().unique())
    prov_row = sim_pool[sim_pool["Provider_Label"] == sel_label].iloc[0]

    panel_size = int(prov_row["Total_Panel_Benes"])
    current_rate = float(prov_row[rate_col]) if pd.notna(prov_row[rate_col]) else 0.0
    current_count = int(prov_row[count_col]) if (count_col and pd.notna(prov_row[count_col])) else 0
    mips_score = prov_row["final_mips_score"] if pd.notna(prov_row.get("final_mips_score")) else None

    sc1, sc2 = st.columns(2)
    with sc1:
        target_rate_pct = st.slider(
            "Target Screening Rate (%)",
            min_value=int(current_rate * 100),
            max_value=100,
            value=min(100, max(int(current_rate * 100), int(peer_p75_rate * 100))),
            help="Defaults to the NY peer 75th percentile (or current rate if already above).",
        )
    with sc2:
        bonus_per_closure = st.number_input(
            "Estimated Quality Bonus / Shared Savings per Closed Gap ($)",
            min_value=0.0,
            max_value=500.0,
            value=50.0,
            step=10.0,
            help="Optional MA Star Ratings / VBC incentive multiplier per additional completed screening.",
        )

    target_rate = target_rate_pct / 100.0
    target_count = int(np.ceil(target_rate * panel_size))
    gap_benes = max(0, target_count - current_count)

    ffs_upside = gap_benes * allowed_amt
    bonus_upside = gap_benes * bonus_per_closure
    total_upside = ffs_upside + bonus_upside

    # Display Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Rate", f"{current_rate * 100:.1f}%", f"{current_count:,} / {panel_size:,} benes")
    m2.metric("Additional Patients to Reach Target", f"{gap_benes:,}")
    m3.metric("Direct FFS Billing Upside", f"${ffs_upside:,.0f}", f"@ ${allowed_amt:,.2f} median allowed")
    m4.metric("Total Revenue + Quality Upside", f"${total_upside:,.0f}", f"Incl. ${bonus_upside:,.0f} bonus")

    # Gauge Comparison Chart
    fig_bar = go.Figure(
        data=[
            go.Bar(name="Current", x=[selected_measure.replace("_", " ")], y=[current_rate * 100], marker_color="#636EFA"),
            go.Bar(name="Peer Median", x=[selected_measure.replace("_", " ")], y=[peer_median_rate * 100], marker_color="#FFA15A"),
            go.Bar(name="Target", x=[selected_measure.replace("_", " ")], y=[target_rate_pct], marker_color="#00CC96"),
        ]
    )
    fig_bar.update_layout(
        barmode="group",
        title="Current vs. Peer Median vs. Target Screening Rate (%)",
        yaxis_title="Rate Proxy (%)",
        yaxis_range=[0, 100],
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Downloadable Scenario Summary
    export_df = pd.DataFrame([{
        "NPI": prov_row["NPI"],
        "Provider": prov_row["Provider_Label"],
        "Specialty": prov_row["Rndrng_Prvdr_Type"],
        "Measure": selected_measure,
        "Panel_Size": panel_size,
        "Current_Count": current_count,
        "Current_Rate_Pct": round(current_rate * 100, 1),
        "Peer_Median_Rate_Pct": round(peer_median_rate * 100, 1),
        "Target_Rate_Pct": target_rate_pct,
        "Gap_Patients_Needed": gap_benes,
        "Median_Allowed_Amt": round(allowed_amt, 2),
        "Direct_FFS_Upside": round(ffs_upside, 2),
        "Estimated_Bonus_Upside": round(bonus_upside, 2),
        "Total_Projected_Upside": round(total_upside, 2),
        "MIPS_Final_Score": round(mips_score, 1) if mips_score is not None else "N/A",
    }])

    st.download_button(
        label="📥 Download Scenario Outreach Summary (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"outreach_scenario_{prov_row['NPI']}_{selected_measure}.csv",
        mime="text/csv",
    )

# === TAB 3: AI OUTREACH & EXECUTIVE BRIEF ===
with tab3:
    st.subheader("AI-Grounded Executive Brief & Patient Outreach Script")
    st.caption("Uses the exact scenario numbers calculated in Tab 2—no fabricated figures.")

    prompt_context = (
        f"Provider: {prov_row['Provider_Label']} ({prov_row['Rndrng_Prvdr_Type']})\n"
        f"Measure: {selected_measure.replace('_', ' ')}\n"
        f"Medicare Panel Size: {panel_size:,} beneficiaries\n"
        f"Current Screening Rate: {current_rate*100:.1f}% ({current_count:,} patients)\n"
        f"NY Peer Median Rate: {peer_median_rate*100:.1f}%\n"
        f"Target Rate: {target_rate_pct}% ({gap_benes:,} additional patients needed)\n"
        f"Estimated Direct FFS Upside: ${ffs_upside:,.0f}\n"
        f"Estimated Quality Bonus Upside: ${bonus_upside:,.0f}\n"
        f"Total Projected Upside: ${total_upside:,.0f}\n"
        f"PY 2024 Final MIPS Score: {f'{mips_score:.1f}' if mips_score is not None else 'Not Available'}"
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("📝 Generate Executive Brief"):
            if gemini_api_key and HAS_GENAI:
                genai.configure(api_key=gemini_api_key)
                model = genai.GenerativeModel("gemini-2.5-flash")
                resp = model.generate_content(
                    f"Write a concise, executive-ready 1-paragraph briefing memo for a clinic medical director "
                    f"based strictly on these real CMS scenario numbers:\n\n{prompt_context}"
                )
                st.success(resp.text)
            else:
                st.info(
                    f"**Executive Brief ({prov_row['Rndrng_Prvdr_Last_Org_Name']}):** "
                    f"Closing {gap_benes:,} {selected_measure.replace('_', ' ')} care gaps would lift the practice from "
                    f"{current_rate*100:.1f}% to {target_rate_pct}% (vs. the NY peer median of {peer_median_rate*100:.1f}%). "
                    f"At CMS median allowed reimbursement (${allowed_amt:,.2f}), this represents **${ffs_upside:,.0f}** in direct "
                    f"Fee-for-Service revenue plus **${bonus_upside:,.0f}** in modeled quality bonus upside (**${total_upside:,.0f} total**)."
                )

    with col_b:
        if st.button("💬 Draft Patient Outreach Script"):
            if gemini_api_key and HAS_GENAI:
                genai.configure(api_key=gemini_api_key)
                model = genai.GenerativeModel("gemini-2.5-flash")
                resp = model.generate_content(
                    f"Draft a friendly, plain-language phone call script and SMS text message (under 160 chars) "
                    f"for a primary care office inviting an eligible Medicare patient to schedule their "
                    f"{selected_measure.replace('_', ' ')}. Keep it warm and clear."
                )
                st.success(resp.text)
            else:
                st.info(
                    f"**SMS Template:** \"Hi! Dr. {prov_row['Rndrng_Prvdr_Last_Org_Name']}'s office noticed you may be due for "
                    f"your {selected_measure.replace('_', ' ')}—often covered at $0 under Medicare. Reply YES to schedule!\"\n\n"
                    f"**Tip:** Add your Gemini API key in the sidebar to generate live tailored scripts."
                )
