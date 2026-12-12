import math
import os
from datetime import datetime

import requests
import streamlit as st

API_BASE = st.secrets.get(
    "API_BASE",
    os.environ.get("API_BASE", "http://127.0.0.1:8000")
).rstrip("/")
META_URL = f"{API_BASE}/metadata"
PREDICT_URL = f"{API_BASE}/predict"
EXPLAIN_URL = f"{API_BASE}/explain"

# LabelEncoder in training sorted names alphabetically (Hub_1, Hub_10, Hub_11, Hub_12, Hub_2, ...)
HUBS = sorted(f"Hub_{i}" for i in range(1, 13))
ROUTES = sorted(f"Route_{i}" for i in range(1, 50))
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

LABELS = {
    "distance_km": "Distance",
    "hour_of_day": "Dispatch time",
    "day_of_week": "Day of week",
    "processing_time_mins": "Warehouse processing",
    "hub_encoded": "Origin hub",
    "route_encoded": "Route",
}

SCENARIOS = {
    "Custom": None,
    "Evening rush, long haul": dict(distance=450.0, hour=19, dow=3, proc=50.0, hub="Hub_12", route="Route_41"),
    "Weekend, medium distance": dict(distance=250.0, hour=14, dow=6, proc=20.0, hub="Hub_3", route="Route_2"),
    "Short morning run": dict(distance=30.0, hour=10, dow=0, proc=5.0, hub="Hub_5", route="Route_5"),
}

st.set_page_config(page_title="Logistics Early Warning System", page_icon="🚚",
                   layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
:root{--navy:#0B2545;--blue:#1F6FEB;--ink:#0F2A43;--muted:#5B6B7D;--line:#E3EAF3;
--red:#D92D20;--red-bg:#FEF3F2;--green:#12B76A;--green-bg:#ECFDF3;--amber:#F79009;}
html,body,[class*="css"]{font-family:Inter,"Segoe UI",system-ui,-apple-system,sans-serif;}
#MainMenu,footer,header[data-testid="stHeader"]{visibility:hidden;height:0;}
.block-container{padding-top:1.4rem;padding-bottom:2rem;max-width:1250px;}
.hero{background:linear-gradient(120deg,#0B2545 0%,#13498F 60%,#1F6FEB 100%);color:#fff;
border-radius:18px;padding:28px 34px;margin-bottom:22px;box-shadow:0 10px 30px rgba(11,37,69,.25);}
.hero h1{margin:0;font-size:2rem;font-weight:800;letter-spacing:-.5px;color:#fff;}
.hero p{margin:6px 0 16px 0;color:#CFE0F7;font-size:1rem;}
.pill{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);
color:#fff;border-radius:999px;padding:4px 13px;font-size:.8rem;margin-right:8px;font-weight:600;}
.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:22px 24px;
box-shadow:0 2px 8px rgba(15,42,67,.05);margin-bottom:16px;}
.card h3{margin:0 0 4px 0;font-size:1.05rem;color:var(--ink);}
.sub{color:var(--muted);font-size:.85rem;margin-bottom:10px;}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:6px;}
.kpi{background:#F7FAFF;border:1px solid var(--line);border-radius:12px;padding:12px 14px;}
.kpi .l{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;font-weight:600;}
.kpi .v{font-size:1.35rem;font-weight:800;color:var(--ink);}
.badge{display:inline-block;border-radius:999px;padding:6px 16px;font-weight:800;font-size:.95rem;}
.badge.late{background:var(--red-bg);color:var(--red);border:1px solid #FDA29B;}
.badge.ok{background:var(--green-bg);color:#067647;border:1px solid #75E0A7;}
.action{border-radius:12px;padding:12px 16px;margin-top:12px;font-weight:600;font-size:.92rem;}
.action.late{background:var(--red-bg);color:#B42318;border-left:5px solid var(--red);}
.action.ok{background:var(--green-bg);color:#05603A;border-left:5px solid var(--green);}
.drv{display:grid;grid-template-columns:170px 1fr 70px;align-items:center;gap:10px;margin:9px 0;font-size:.85rem;}
.drv .n{color:var(--ink);font-weight:600;line-height:1.15;}
.drv .n small{display:block;color:var(--muted);font-weight:500;}
.track{position:relative;height:16px;background:#EEF3F9;border-radius:8px;}
.track:after{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:2px;background:#9AA9BA;}
.bar{position:absolute;top:0;height:16px;}
.bar.pos{left:50%;background:linear-gradient(90deg,#F97066,#D92D20);border-radius:0 8px 8px 0;}
.bar.neg{right:50%;background:linear-gradient(270deg,#47CD89,#12B76A);border-radius:8px 0 0 8px;}
.drv .val{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums;}
.legend{display:flex;gap:18px;font-size:.78rem;color:var(--muted);margin-top:6px;}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;}
.empty{text-align:center;padding:60px 20px;color:var(--muted);}
.empty .ic{font-size:3rem;}
.stButton>button,.stFormSubmitButton>button{background:linear-gradient(120deg,#13498F,#1F6FEB);color:#fff;
border:0;border-radius:10px;font-weight:700;padding:.65rem 1rem;}
.stFormSubmitButton>button:hover{filter:brightness(1.1);color:#fff;}
section[data-testid="stSidebar"]{background:#0B2545;}
section[data-testid="stSidebar"] *{color:#E6EEF9;}
.side-kpi{background:rgba(255,255,255,.07);border-radius:10px;padding:10px 12px;margin-bottom:8px;}
.side-kpi .l{font-size:.7rem;color:#9DB7D9;text-transform:uppercase;letter-spacing:.6px;}
.side-kpi .v{font-size:1.05rem;font-weight:700;color:#fff;}
.foot{color:var(--muted);font-size:.78rem;text-align:center;margin-top:18px;}
</style>
"""


def html(s: str):
    """Render HTML without markdown treating indented lines as code blocks."""
    st.markdown("\n".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def gauge_svg(prob: float, thr: float) -> str:
    """Semicircular risk gauge with a threshold tick."""
    color = "#D92D20" if prob >= thr else "#12B76A"
    cx, cy, r = 120, 120, 96
    tx, ty = cx - r * math.cos(thr * math.pi), cy - r * math.sin(thr * math.pi)
    ix, iy = cx - (r - 14) * math.cos(thr * math.pi), cy - (r - 14) * math.sin(thr * math.pi)
    ox, oy = cx - (r + 12) * math.cos(thr * math.pi), cy - (r + 12) * math.sin(thr * math.pi)
    arc = f"M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r} {cy}"
    return f"""
    <svg viewBox="0 0 240 150" width="100%" style="max-width:340px;display:block;margin:auto">
    <path d="{arc}" fill="none" stroke="#EAF0F7" stroke-width="18" stroke-linecap="round" pathLength="100"/>
    <path d="{arc}" fill="none" stroke="{color}" stroke-width="18" stroke-linecap="round"
          pathLength="100" stroke-dasharray="{max(prob,0.004)*100:.2f} 100"/>
    <line x1="{ix:.1f}" y1="{iy:.1f}" x2="{ox:.1f}" y2="{oy:.1f}" stroke="#0B2545" stroke-width="3"/>
    <text x="{cx}" y="{cy-18}" text-anchor="middle" font-size="34" font-weight="800" fill="#0F2A43">{prob*100:.1f}%</text>
    <text x="{cx}" y="{cy+4}" text-anchor="middle" font-size="11" fill="#5B6B7D">late probability</text>
    <text x="{cx-r}" y="{cy+20}" text-anchor="middle" font-size="9" fill="#9AA9BA">0%</text>
    <text x="{cx+r}" y="{cy+20}" text-anchor="middle" font-size="9" fill="#9AA9BA">100%</text>
    <text x="{ox:.1f}" y="{oy-4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#0B2545">cut-off {thr*100:.0f}%</text>
    </svg>"""


def pretty_value(key: str, p: dict) -> str:
    return {
        "distance_km": f"{p['distance_km']:.0f} km",
        "hour_of_day": f"{p['hour_of_day']:02d}:00",
        "day_of_week": DAYS[p["day_of_week"]],
        "processing_time_mins": f"{p['processing_time_mins']:.0f} min",
        "hub_encoded": HUBS[p["hub_encoded"]],
        "route_encoded": ROUTES[p["route_encoded"]],
    }[key]


def drivers_html(contribs: dict, payload: dict) -> str:
    items = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)
    mx = max(abs(v) for _, v in items) or 1.0
    rows = []
    for k, v in items:
        w = abs(v) / mx * 50
        cls = "pos" if v > 0 else "neg"
        rows.append(
            f'<div class="drv"><div class="n">{LABELS[k]}<small>{pretty_value(k, payload)}</small></div>'
            f'<div class="track"><div class="bar {cls}" style="width:{w:.1f}%"></div></div>'
            f'<div class="val">{v:+.2f}</div></div>'
        )
    legend = ('<div class="legend"><span><span class="dot" style="background:#D92D20"></span>pushes toward Late</span>'
              '<span><span class="dot" style="background:#12B76A"></span>pushes toward On time</span></div>')
    return "".join(rows) + legend


def apply_scenario():
    sc = SCENARIOS.get(st.session_state.scenario)
    if sc:
        st.session_state.update(distance=sc["distance"], hour=sc["hour"], dow=sc["dow"],
                                proc=sc["proc"], hub=sc["hub"], route=sc["route"])


for k, v in dict(distance=450.0, hour=19, dow=3, proc=50.0, hub="Hub_12", route="Route_41").items():
    st.session_state.setdefault(k, v)

st.markdown(CSS, unsafe_allow_html=True)

# ---------- metadata ----------
try:
    meta = requests.get(META_URL, timeout=3).json()
except Exception:
    meta = None

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("## 🚚 Model card")
    if meta:
        thr_txt = f"{meta['decision_threshold']:.2f}"
        for label, val in [
            ("Model", meta["model_name"]),
            ("Test AUC", f"{meta['test_auc']:.3f}"),
            ("Recall on late shipments", f"{meta['test_recall_at_threshold']*100:.1f}%"),
            ("Precision on late shipments", f"{meta['test_precision_at_threshold']*100:.1f}%"),
            ("Decision threshold", thr_txt),
            ("Cost of a miss vs false alarm", f"{meta['cost_matrix']['cost_FN']} : {meta['cost_matrix']['cost_FP']}"),
        ]:
            html(f'<div class="side-kpi"><div class="l">{label}</div><div class="v">{val}</div></div>')
        st.caption(f"Trained on {meta['training_rows']:,} shipments, tested on {meta['test_rows']:,} "
                   "(time-based split, synthetic data).")
    else:
        st.error("API unreachable. Start it with `uvicorn app.main:app --port 8000`.")
    st.markdown("---")
    st.markdown("### How to read it")
    st.caption("A shipment is flagged **Late** when its probability crosses the cut-off. The cut-off is set "
               "low on purpose: missing a late shipment costs five times more than a false alarm.")

# ---------- hero ----------
pills = ""
if meta:
    pills = (f'<span class="pill">{meta["model_name"]}</span>'
             f'<span class="pill">AUC {meta["test_auc"]:.2f}</span>'
             f'<span class="pill">Catches {meta["test_recall_at_threshold"]*100:.0f}% of late shipments</span>')
html(f"""
<div class="hero">
<h1>Logistics Early Warning System</h1>
<p>Late-delivery risk scoring for cold-chain shipments · Delhi network</p>
{pills}
</div>""")

left, right = st.columns([5, 6], gap="large")

# ---------- input ----------
with left:
    html('<div class="card"><h3>Shipment details</h3><div class="sub">Pick an example or enter your own values.</div></div>')
    st.selectbox("Quick scenario", list(SCENARIOS), key="scenario", on_change=apply_scenario)
    with st.form("shipment_form"):
        c1, c2 = st.columns(2)
        distance_km = c1.number_input("Distance (km)", 0.0, 2000.0, step=10.0, key="distance",
                                      help="Road distance from origin hub to destination.")
        proc = c2.number_input("Warehouse processing (min)", 0.0, 600.0, step=5.0, key="proc",
                               help="Minutes between warehouse scan and dispatch.")
        hour = st.slider("Dispatch hour", 0, 23, key="hour", format="%d:00",
                         help="Hour of day the shipment leaves the warehouse.")
        dow = st.selectbox("Day of week", range(7), format_func=lambda i: DAYS[i], key="dow")
        c3, c4 = st.columns(2)
        hub = c3.selectbox("Origin hub", HUBS, key="hub")
        route = c4.selectbox("Route", ROUTES, key="route")
        submitted = st.form_submit_button("Assess delivery risk", use_container_width=True)

payload = {
    "distance_km": distance_km, "hour_of_day": hour, "day_of_week": dow,
    "processing_time_mins": proc, "hub_encoded": HUBS.index(hub), "route_encoded": ROUTES.index(route),
}

if submitted:
    try:
        r = requests.post(PREDICT_URL, json=payload, timeout=5)
        r.raise_for_status()
        e = requests.post(EXPLAIN_URL, json=payload, timeout=5)
        e.raise_for_status()
        st.session_state.result = dict(pred=r.json(), contribs=e.json()["contributions"], payload=payload)
        st.session_state.error = None
    except requests.exceptions.ConnectionError:
        st.session_state.error = "Cannot reach the API. Make sure uvicorn is running on port 8000."
    except requests.exceptions.HTTPError as ex:
        st.session_state.error = f"API error {ex.response.status_code}: {ex.response.text}"
    except Exception as ex:
        st.session_state.error = f"Unexpected error: {ex}"

# ---------- results ----------
with right:
    if st.session_state.get("error"):
        st.error(st.session_state.error)
    res = st.session_state.get("result")
    if not res:
        html("""<div class="card empty"><div class="ic">📦</div>
        <h3>No assessment yet</h3>
        <div class="sub">Fill in the shipment on the left and press <b>Assess delivery risk</b>.</div></div>""")
    else:
        pred, thr = res["pred"], res["pred"]["threshold"]
        prob, late = pred["late_probability"], pred["prediction"] == "Late"
        cls = "late" if late else "ok"
        verdict = "⚠ HIGH RISK · Late" if late else "✓ LOW RISK · On time"
        margin = (prob - thr) * 100
        html(f"""
        <div class="card">
        <h3>Risk assessment</h3>
        {gauge_svg(prob, thr)}
        <div style="text-align:center;margin-top:4px"><span class="badge {cls}">{verdict}</span></div>
        <div class="action {cls}">Recommended action: {pred['action']}</div>
        <div class="kpis">
        <div class="kpi"><div class="l">Late probability</div><div class="v">{prob*100:.1f}%</div></div>
        <div class="kpi"><div class="l">Cut-off</div><div class="v">{thr*100:.0f}%</div></div>
        <div class="kpi"><div class="l">{'Above' if margin>=0 else 'Below'} cut-off</div><div class="v">{abs(margin):.1f} pts</div></div>
        </div></div>""")
        top = max(res["contribs"].items(), key=lambda kv: abs(kv[1]))
        verb = "raises" if top[1] > 0 else "lowers"
        html(f"""
        <div class="card">
        <h3>Why this score?</h3>
        <div class="sub">SHAP drivers in log-odds. Biggest factor: <b>{LABELS[top[0]]}</b>
        ({pretty_value(top[0], res['payload'])}) {verb} the risk.</div>
        {drivers_html(res['contribs'], res['payload'])}
        </div>""")
        with st.expander("Raw API response"):
            st.json(pred)

html(f'<div class="foot">Model served by FastAPI at {API_BASE} · Interface loaded {datetime.now():%Y-%m-%d %H:%M:%S}</div>')
