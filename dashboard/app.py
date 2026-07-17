"""
Railway Delay Risk Dashboard
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Railway Delay Risk Explorer", layout="wide")

# Paths relative to this file's location, not hardcoded to any one machine --
# this file lives in <repo_root>/dashboard/, so repo root is one level up.
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "processed" / "features.csv"
MODEL_PATH = REPO_ROOT / "models" / "rf_final.joblib"
FEATURES_PATH = REPO_ROOT / "models" / "feature_cols.joblib"

CATEGORY_COLORS = {
    "on_time": "#2a9d5c",
    "slight_delay": "#e9c46a",
    "significant_delay": "#e07b39",
    "cancelled": "#a83232",
}
CATEGORY_ORDER = ["on_time", "slight_delay", "significant_delay", "cancelled"]


@st.cache_resource
def load_everything():
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATURES_PATH)
    # dtype=str is essential here: Train_Number (e.g. "12507") has no leading
    # zeros, so a plain pd.read_csv() infers it as int64. That's fine for
    # grouping/filtering, but string concatenation later (building the
    # dropdown label) fails with a numpy type error against an int column.
    df = pd.read_csv(DATA_PATH, dtype={"Train_Number": str})
    return model, feature_cols, df


model, feature_cols, df = load_everything()

st.title("Railway Delay Risk Explorer")
st.caption(
    "Model: Random Forest (class-balanced), trained on real per-station delay statistics "
    "for 42 Indian Railways express trains, Mar 2023-Mar 2024. "
    "Predicts the *typical* delay category at each point in a route, not individual trip outcomes."
)

tab1, tab2 = st.tabs(["Route Explorer", "Network Risk Overview"])

# ---------- Tab 1: Route Explorer ----------
with tab1:
    train_options = df[["Train_Number", "Train_Name"]].drop_duplicates()
    train_options["label"] = train_options["Train_Number"] + " — " + train_options["Train_Name"]
    selected_label = st.selectbox("Select a train", train_options["label"].sort_values())
    selected_train = selected_label.split(" — ")[0]

    route = df[df["Train_Number"] == selected_train].sort_values("station_order")
    probs = model.predict_proba(route[feature_cols])
    prob_df = pd.DataFrame(probs, columns=model.classes_, index=route["Station"])

    st.subheader(f"{selected_label} — predicted delay-risk build-up")

    fig = go.Figure()
    for cat in CATEGORY_ORDER:
        if cat in prob_df.columns:
            fig.add_trace(go.Scatter(
                x=route["Station"], y=prob_df[cat], mode="lines",
                name=cat.replace("_", " ").title(), stackgroup="one",
                line=dict(color=CATEGORY_COLORS[cat]),
            ))
    fig.update_layout(
        xaxis_title="Station (in route order)", yaxis_title="Predicted probability",
        hovermode="x unified", height=450, legend_title="Delay category",
    )
    st.plotly_chart(fig, use_container_width=True)

    predicted_labels = model.predict(route[feature_cols])
    route_display = route[["Station", "Station_Name", "avg_delay_min"]].copy()
    route_display["predicted_category"] = predicted_labels
    st.dataframe(route_display, use_container_width=True, hide_index=True)

# ---------- Tab 2: Network Risk Overview ----------
with tab2:
    st.subheader("Which trains carry the most predicted delay risk?")
    all_probs = model.predict_proba(df[feature_cols])
    all_prob_df = pd.DataFrame(all_probs, columns=model.classes_)
    df_with_risk = df.copy()
    for cat in CATEGORY_ORDER:
        if cat in all_prob_df.columns:
            df_with_risk[f"risk_{cat}"] = all_prob_df[cat].values

    train_risk = df_with_risk.groupby(["Train_Number", "Train_Name", "Type"])[
        ["risk_significant_delay", "risk_cancelled"]
    ].mean().reset_index()
    train_risk["combined_risk"] = train_risk["risk_significant_delay"] + train_risk["risk_cancelled"]
    train_risk = train_risk.sort_values("combined_risk", ascending=False).head(15)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        y=train_risk["Train_Name"], x=train_risk["risk_significant_delay"],
        name="Avg. significant-delay risk", orientation="h", marker_color="#e07b39",
    ))
    fig2.add_trace(go.Bar(
        y=train_risk["Train_Name"], x=train_risk["risk_cancelled"],
        name="Avg. cancellation risk", orientation="h", marker_color="#a83232",
    ))
    fig2.update_layout(
        barmode="stack", xaxis_title="Average predicted risk (across route)",
        height=500, title="Top 15 highest-risk trains (network-wide)",
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Risk by train type")
    type_risk = df_with_risk.groupby("Type")[["risk_significant_delay", "risk_cancelled"]].mean()
    st.dataframe(type_risk.style.format("{:.1%}"), use_container_width=True)

st.caption(
    "Model limitation: only 1,479 station-records across 42 trains, with as few as 51 "
    "'cancelled' examples total. Macro F1 ~0.37 — treat category probabilities as "
    "directional signals for planning discussion, not precise individual-trip forecasts."
)