import streamlit as st
import requests
import pandas as pd
from datetime import datetime

API_BASE = "http://127.0.0.1:8000"
PREDICT_URL = f"{API_BASE}/predict"
META_URL = f"{API_BASE}/metadata"
EXPLAIN_URL = f"{API_BASE}/explain"

st.set_page_config(
    page_title="Logistics Early Warning System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Sidebar: model info ----------
with st.sidebar:
    st.markdown("### Model card")
    try:
        meta = requests.get(META_URL, timeout=3).json()
        st.markdown(f"**Model:** {meta['model_name']}")
        st.markdown(f"**Test AUC:** `{meta['test_auc']:.4f}`")
        st.markdown(f"**Decision threshold:** `{round(meta['decision_threshold'], 2)}`")
        st.markdown(
            f"**Cost matrix:** FN = {meta['cost_matrix']['cost_FN']}, "
            f"FP = {meta['cost_matrix']['cost_FP']}"
        )
        st.markdown(
            f"**Training rows:** {meta['training_rows']:,}  "
            f"| **Test rows:** {meta['test_rows']:,}"
        )
        st.caption(
            "Threshold chosen by minimizing expected business cost "
            "on the held-out test set. FN is penalized 5x more than FP."
        )
    except Exception:
        meta = None
        st.error("API unreachable. Start it with:\n\n`uvicorn app.main:app --port 8000`")

    st.divider()
    st.markdown("### About")
    st.caption(
        "This model predicts the probability that a cold-chain shipment "
        "will be delivered late, so hub staff can proactively reroute or "
        "notify customers before an SLA breach."
    )

# ---------- Header ----------
st.markdown(
    """
    <div style="padding: 1.2rem 0 0.4rem 0;">
        <h1 style="margin: 0; color: #1f4e79;">Logistics Early Warning System</h1>
        <p style="margin: 0.3rem 0 0 0; color: #555;">
            Late-delivery risk scoring for cold-chain shipments · Delhi network
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ---------- Input form ----------
st.subheader("Shipment details")
st.caption("Fill in the shipment features below and click Predict to receive a risk score.")

with st.form("shipment_form", clear_on_submit=False):
    left, right = st.columns(2)

    with left:
        distance_km = st.number_input(
            "Distance (km)",
            min_value=0.0, max_value=2000.0, value=450.0, step=10.0,
            help="Road distance from origin hub to destination.",
        )
        hour_of_day = st.slider(
            "Dispatch hour (0-23)", 0, 23, 19,
            help="Hour of the day the shipment leaves the warehouse.",
        )

    with right:
        day_of_week = st.selectbox(
            "Day of week",
            options=list(range(7)),
            format_func=lambda x: [
                "Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"
            ][x],
            index=3,
        )
        processing_time_mins = st.number_input(
            "Warehouse processing time (mins)",
            min_value=0.0, max_value=600.0, value=50.0, step=5.0,
            help="Minutes between warehouse scan and dispatch.",
        )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        hub_encoded = st.number_input("Hub ID (encoded)", 0, 100, 3)
    with col_b:
        route_encoded = st.number_input("Route ID (encoded)", 0, 200, 41)
    with col_c:
        st.write("")
        st.write("")
        submitted = st.form_submit_button("Predict risk", use_container_width=True)

# ---------- Result ----------
if submitted:
    payload = {
        "distance_km": distance_km,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "processing_time_mins": processing_time_mins,
        "hub_encoded": hub_encoded,
        "route_encoded": route_encoded,
    }
    try:
        resp = requests.post(PREDICT_URL, json=payload, timeout=5)
        resp.raise_for_status()
        result = resp.json()

        st.divider()
        st.subheader("Prediction")

        m1, m2, m3 = st.columns(3)
        m1.metric("Late probability", f"{result['late_probability']*100:.1f}%")
        m2.metric("Threshold", f"{round(result['threshold'], 2)}")
        m3.metric(
            "Prediction",
            result["prediction"],
            delta="High risk" if result["prediction"] == "Late" else "Low risk",
            delta_color="inverse" if result["prediction"] == "Late" else "normal",
        )

        # Probability gauge (native streamlit, no extra deps)
        st.progress(min(result["late_probability"], 1.0))
        st.caption(
            f"Probability bar capped at 100%. Current value: "
            f"{result['late_probability']*100:.1f}% "
            f"(threshold {result['threshold']*100:.0f}%)."
        )

        if result["prediction"] == "Late":
            st.error(f"**Action:** {result['action']}")
        else:
            st.success(f"**Action:** {result['action']}")

        # Per-shipment SHAP explanation
        try:
            ex = requests.post(EXPLAIN_URL, json=payload, timeout=5)
            ex.raise_for_status()
            contribs = ex.json()["contributions"]
            df = (
                pd.DataFrame({"feature": list(contribs), "impact": list(contribs.values())})
                .sort_values("impact", key=abs, ascending=False)
                .set_index("feature")
            )
            st.subheader("Why this score? (SHAP drivers)")
            st.caption(
                "Positive values push the shipment toward Late, negative toward On time "
                "(log-odds units)."
            )
            st.bar_chart(df["impact"])
            top = df.index[0]
            direction = "raises" if df.loc[top, "impact"] > 0 else "lowers"
            st.info(f"Biggest driver: **{top}** {direction} the late risk for this shipment.")
        except Exception:
            st.caption("Explanation unavailable.")

        with st.expander("Raw API response"):
            st.json(result)

    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API. Make sure uvicorn is running on port 8000.")
    except requests.exceptions.HTTPError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text}")
    except Exception as e:
        st.error(f"Unexpected error: {e}")

st.divider()
st.caption(
    f"Model served by FastAPI at {API_BASE}. "
    f"UI last loaded at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}."
)