"""
Recyclable Waste Trading and Rewards System - Anomaly Detection and Waste Volume Forecasting
Interactive Decision Support Dashboard (PROTOTYPE) - Bunawan, Agusan del Sur
Run:  streamlit run app.py
NOTE: Uses SYNTHETIC sample data (waste_transactions_synthetic.csv). It contains no real Bunawan records.
"""
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis import (audit_priority, build_report_html, capacity_plan, detect_anomalies, evaluate_detection,
                      forecast, load_data, monthly_series)

st.set_page_config(page_title="Bunawan Waste Trading Dashboard", layout="wide")
st.title("Recyclable Waste Trading and Rewards Dashboard")
st.caption("Bunawan, Agusan del Sur | Fraud Prevention (Anomaly Detection) and Waste Volume Forecasting")
st.warning("PROTOTYPE: this dashboard uses SYNTHETIC sample data, not real Bunawan records. "
           "Results are shown only to demonstrate the system design, not as findings.")

ACTION_COLORS = {"Priority audit of flagged transactions": "#d62728", "Spot-check flagged transactions": "#ff9f1c", "Routine monitoring": "#1f77b4"}

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "waste_transactions_synthetic.csv")


def show_df(data, where=st, **kw):
    try: where.dataframe(data, width="stretch", **kw)
    except Exception: where.dataframe(data, use_container_width=True, **kw)


def show_plot(fig, where=st):
    try: where.plotly_chart(fig, width="stretch")
    except Exception: where.plotly_chart(fig, use_container_width=True)


@st.cache_data
def get_data(path): return load_data(path)


@st.cache_data
def get_scored(data, cont): return detect_anomalies(data, cont)


df_all = get_data(DATA)
with st.sidebar.expander("Optional: use your own CSV"):
    up = st.file_uploader("CSV with the same columns", type="csv")
if up is not None:
    try: df_all = load_data(up)
    except Exception as e: st.sidebar.error(str(e))

st.sidebar.header("Filters")
dmin, dmax = df_all["date"].min().date(), df_all["date"].max().date()
rng = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
brg = st.sidebar.multiselect("Barangay", sorted(df_all["barangay"].unique()), default=sorted(df_all["barangay"].unique()))
wt = st.sidebar.multiselect("Waste type", sorted(df_all["waste_type"].unique()), default=sorted(df_all["waste_type"].unique()))
cont = st.sidebar.slider("Expected share of unusual transactions", 0.01, 0.15, 0.05, 0.01,
                         help="Sensitivity of the anomaly detector. Higher = more transactions flagged for review.")
start, end = (rng if isinstance(rng, tuple) and len(rng) == 2 else (dmin, dmax))
df = df_all[(df_all["date"].dt.date >= start) & (df_all["date"].dt.date <= end) & df_all["barangay"].isin(brg) & df_all["waste_type"].isin(wt)]
if df.empty:
    st.error("No records match the filters."); st.stop()

scored_all = get_scored(df_all, cont)
scored = scored_all.loc[df.index]
metrics = evaluate_detection(scored)
scores = audit_priority(scored)

tabs = st.tabs(["1. Data Exploration", "2. Data Mining Analysis", "3. Interactive Visualization",
                "4. Interpretation & Insights", "5. Decision Support", "6. Reporting"])

# ---------- 1 ----------
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Transactions", f"{len(df):,}"); c[1].metric("Total weight (kg)", f"{df.weight_kg.sum():,.0f}")
    c[2].metric("Active members", df.member_id.nunique()); c[3].metric("Points awarded", f"{df.points_awarded.sum():,.0f}")
    st.subheader("Summary statistics"); show_df(df[["weight_kg", "points_awarded", "hour"]].describe().round(2))
    a, b = st.columns(2)
    m = df.groupby("month")["weight_kg"].sum().reset_index()
    a.plotly_chart(px.line(m, x="month", y="weight_kg", markers=True, title="Total weight per month (kg)").update_yaxes(rangemode="tozero"), use_container_width=True)
    b.plotly_chart(px.histogram(df, x="weight_kg", nbins=40, title="Distribution of weight per transaction (kg)"), use_container_width=True)
    st.subheader("Missing values"); show_df(df_all.isna().sum().rename("missing").to_frame())

# ---------- 2 ----------
with tabs[1]:
    st.subheader("Anomaly detection: Isolation Forest")
    st.write("Each transaction is scored from 0 to 1 using weight, points-to-weight ratio, weight compared with the same waste type, same-day repeats, multi-site use, and off-hours activity.")
    c = st.columns(3); c[0].metric("Flagged transactions", int(scored.is_flagged.sum())); c[1].metric("Flag rate", f"{scored.is_flagged.mean():.1%}")
    if metrics:
        c[2].metric("F1 vs synthetic labels", f"{metrics['f1']:.2f}")
        st.caption(f"Precision {metrics['precision']:.2f} | Recall {metrics['recall']:.2f} | TP {metrics['tp']} FP {metrics['fp']} FN {metrics['fn']}. "
                   "These labels exist only in the synthetic data. With real data, flagged items are reviewed by staff; there are no ground-truth labels.")
    st.plotly_chart(px.histogram(scored, x="anomaly_score", color="is_flagged", nbins=40, color_discrete_map={False: "#1f77b4", True: "#d62728"}, title="Anomaly score distribution"), use_container_width=True)
    st.subheader("Waste volume forecasting")
    ftype = st.selectbox("Waste type to forecast", ["All"] + sorted(df_all.waste_type.unique()))
    hz = st.slider("Months ahead", 3, 12, 6)
    ser = monthly_series(df_all, ftype); fc, fm = forecast(ser, hz)
    fig = go.Figure(); fig.add_scatter(x=ser.index, y=ser.values, name="Actual (synthetic)")
    fig.add_scatter(x=fc.index, y=fc.forecast, name="Forecast", line=dict(dash="dash"))
    fig.add_scatter(x=fc.index, y=fc.upper, line=dict(width=0), showlegend=False)
    fig.add_scatter(x=fc.index, y=fc.lower, fill="tonexty", line=dict(width=0), name="80% range")
    fig.update_layout(title=f"Monthly weight and forecast: {ftype} (kg)").update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True)
    if fm:
        st.caption(f"Holdout test on the last {fm['holdout_months']} months: model MAE {fm['model_mae']:.1f} kg (MAPE {fm['model_mape']:.1f}%) "
                   f"vs seasonal-naive baseline MAE {fm['naive_mae']:.1f} kg (MAPE {fm['naive_mape']:.1f}%).")

# ---------- 3 ----------
with tabs[2]:
    a, b = st.columns(2)
    a.plotly_chart(px.bar(df.groupby("waste_type")["weight_kg"].sum().reset_index(), x="waste_type", y="weight_kg", title="Weight by waste type (kg)").update_yaxes(rangemode="tozero"), use_container_width=True)
    b.plotly_chart(px.bar(df.groupby("barangay")["weight_kg"].sum().sort_values().reset_index(), x="weight_kg", y="barangay", orientation="h", title="Weight by barangay (kg)"), use_container_width=True)
    hm = df.pivot_table(index="barangay", columns="waste_type", values="weight_kg", aggfunc="sum", fill_value=0)
    st.plotly_chart(px.imshow(hm, text_auto=".0f", aspect="auto", title="Barangay by waste type (kg)"), use_container_width=True)
    st.subheader("Drill-down"); pick = st.selectbox("Barangay", sorted(df.barangay.unique()))
    sub = df[df.barangay == pick]; show_df(sub.sort_values("date", ascending=False).head(50))

# ---------- 4 ----------
with tabs[3]:
    st.subheader("What the results mean")
    fl = scored[scored.is_flagged]
    if len(fl):
        rs = fl["reason"].str.split("; ").explode().value_counts().reset_index(); rs.columns = ["reason", "count"]
        st.plotly_chart(px.bar(rs, x="count", y="reason", orientation="h", title="Why transactions were flagged"), use_container_width=True)
        top = fl.groupby("member_id").size().sort_values(ascending=False).head(5)
        st.write(f"Top flagged members (anonymized codes): {', '.join(f'{k} ({v})' for k, v in top.items())}.")
    peak = fc.forecast.idxmax()
    st.write(f"Forecast volume is highest in **{peak:%B %Y}** ({fc.forecast.max():,.0f} kg for {ftype}). Seasonal highs in the data usually fall in December.")
    st.info("A flag means a transaction looks unusual. It is not proof of fraud. Staff must review it before any action.")

# ---------- 5 ----------
with tabs[4]:
    st.subheader("Audit priority by barangay")
    st.caption("Score = 50% flag rate + 30% share of flagged points + 20% share of members flagged 2+ times. Above 0.65: priority audit. 0.35 to 0.65: spot-check. 0.35 or less: routine monitoring.")
    show_df(scores.round(2))
    st.plotly_chart(px.bar(scores, x="barangay", y="audit_score", color="action", color_discrete_map=ACTION_COLORS, title="Audit score by barangay").update_yaxes(rangemode="tozero"), use_container_width=True)
    st.subheader("Collection and storage planning")
    plan = capacity_plan(fc)
    st.write("Months marked as peak are more than 10% above the forecast average.")
    show_df(plan.round(1))
    pk = plan[plan.peak]
    st.success(f"Suggested action: add collection trips or storage space in {', '.join(f'{d:%b %Y}' for d in pk.index)}." if len(pk) else "No peak months in the forecast window.")

# ---------- 6 ----------
with tabs[5]:
    st.subheader("Summary report (shown here; downloads are optional)")
    st.markdown(f"**Data:** {len(df):,} transactions, {df.weight_kg.sum():,.1f} kg total weight, {df.member_id.nunique()} member codes, "
                f"{df['date'].min():%b %d, %Y} to {df['date'].max():%b %d, %Y}.")
    st.markdown(f"**Anomaly detection:** {int(scored.is_flagged.sum())} transactions flagged ({scored.is_flagged.mean():.1%}).")
    if metrics:
        st.markdown(f"Against the synthetic labels: precision {metrics['precision']:.2f}, recall {metrics['recall']:.2f}, F1 {metrics['f1']:.2f}.")
    st.markdown("**Audit priority by barangay**")
    show_df(scores.round(2))
    st.markdown(f"**Forecast of waste volume, {ftype} (kg)**")
    show_df(plan.round(1))
    if fm:
        st.markdown(f"Holdout test ({fm['holdout_months']} months): model MAPE {fm['model_mape']:.1f}% vs seasonal-naive {fm['naive_mape']:.1f}%.")
    st.markdown("**Flagged transactions for staff review (first 20)**")
    show_df(scored[scored.is_flagged].sort_values("anomaly_score", ascending=False)
            [["transaction_id", "date", "barangay", "member_id", "waste_type", "weight_kg", "points_awarded", "anomaly_score", "reason"]].head(20).round(2))
    st.caption("Flagged transactions are for review by staff, not proof of fraud.")
    st.subheader("Downloads (optional)")
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Flagged transactions (CSV)", scored[scored.is_flagged].drop(columns=["month"]).to_csv(index=False).encode(), "flagged_transactions.csv", "text/csv")
    c2.download_button("Audit priority (CSV)", scores.to_csv(index=False).encode(), "audit_priority.csv", "text/csv")
    c3.download_button("Forecast (CSV)", fc.to_csv().encode(), "forecast.csv", "text/csv")
    c4.download_button("Summary report (HTML)", build_report_html(df, scored, metrics, scores, fc, fm).encode(), "summary_report.html", "text/html")
