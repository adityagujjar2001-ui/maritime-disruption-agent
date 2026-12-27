import pandas as pd
import streamlit as st

from config.settings import chokepoint_names
from src.services import bundle_store
from src.forecasting.predictor import forecast_7_days
from src.services.pipeline import anomaly_watch, build_bundle, traffic_context
from src.ui.components import sidebar, traffic_banner

st.title("Eight chokepoints at a glance")
sidebar()
ports = chokepoint_names()
context = traffic_context()
meta = context["meta"]
issue_date = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
progress = st.progress(0.0, text="Preparing forecasts")
items = {}
for i, p in enumerate(ports):
    progress.progress(i / len(ports), text=f"Forecasting {p}")
    if b := bundle_store.load(p, meta["latest_observation"]):
        items[p] = (b, True)
        continue
    key = f"overview_forecast_{p}_{meta['latest_observation']}_{meta['fetched_at']}_{issue_date.date()}"
    if key not in st.session_state:
        st.session_state[key] = {"forecast": forecast_7_days(context["traffic"], p, issue_date)}
    items[p] = (st.session_state[key], False)
progress.empty()
traffic_banner(next(iter(items.values()))[0]["forecast"])

rows = []
for p, (b, fetched) in items.items():
    fc, r = b["forecast"], b.get("risk", {})
    rows.append({"Chokepoint": p, "Last 120 days": [h["value"] for h in fc["history"]], "Risk index": r["index"] if fetched else None, "Band": r["band"] if fetched else None,
                 "Evidence": r["completeness"] * 100 if fetched else None, "Forecast per day": fc["week_mean_predicted"], "Normal per day": fc["week_mean_normal"],
                 "Change": round(fc["deviation_pct"]) + 0, "Against peak year": round(fc["structural_gap_pct"]) + 0})
df = pd.DataFrame(rows).sort_values(["Risk index", "Change"], ascending=[False, True], na_position="last")
if not any(f for _, f in items.values()):                  # nothing fetched yet: leave out three empty columns
    df = df.drop(columns=["Risk index", "Band", "Evidence"])
st.dataframe(df, hide_index=True, width="stretch", height=38 + 35 * len(df), column_config={
    "Risk index": st.column_config.NumberColumn(format="%.0f", help="0 to 100, highest day of the coming week. Not a probability."),
    "Band": st.column_config.TextColumn(width=120),
    "Evidence": st.column_config.NumberColumn(format="%.0f%%", help="Share of the scored evidence that was available."),
    "Forecast per day": st.column_config.NumberColumn(format="%.1f", help="Container vessels, average of the seven forecast days."),
    "Normal per day": st.column_config.NumberColumn(format="%.1f", help="Median of the past year, adjusted for weekday."),
    "Change": st.column_config.NumberColumn(format="%+d%%", help="Forecast against normal."),
    "Against peak year": st.column_config.NumberColumn(format="%+d%%", help="Forecast against the highest yearly level since 2019. Shows long-lasting losses that 'normal' has absorbed."),
    "Last 120 days": st.column_config.LineChartColumn(y_min=0, width="small", help="Container vessels per day"),
})

if not any(f for _, f in items.values()):
    st.caption("Risk scores appear once outside evidence has been fetched.")
if st.button("Fetch evidence for all eight", icon=":material/travel_explore:", help="Takes about a minute: GDELT allows one request every five seconds."):
    bar = st.progress(0.0, "Starting")
    for i, p in enumerate(chokepoint_names()):
        bar.progress(i / 8, p)
        bundle_store.save(build_bundle(p, force=True))
        st.session_state.pop(f"report_{p}", None)
    st.rerun()

st.subheader("Traffic anomalies on the last observed day")
alert_key = f"overview_anomalies_{meta['latest_observation']}_{meta['fetched_at']}"
if st.button("Calculate traffic anomaly watch"):
    with st.spinner("Comparing traffic with expected patterns"):
        st.session_state[alert_key] = anomaly_watch()
if alert_key not in st.session_state:
    st.caption("Anomaly analysis is available on demand; it can take a few minutes on first use.")
else:
    alerts = {p: w for p, w in st.session_state[alert_key].items() if w["state"] != "Normal"}
    if not alerts:
        st.write("None. Every chokepoint is inside its usual range.")
    for p, w in alerts.items():
        s = w["channels"]["system"]
        fleets = ", ".join(f.replace("_", " ") for f in w["alerting_fleets"]) or "none"
        st.markdown(f"**{p}**, {w['date']}: {w['state'].lower()}. Total traffic is {s['direction']} (score {s['score']:.2f}, threshold {s['threshold']:.2f}). "
                    f"Fleets alerting: {fleets}.")
    st.caption("These are the notebook's warning tiers. They react to surges as well as drops, and are not part of the risk index.")
