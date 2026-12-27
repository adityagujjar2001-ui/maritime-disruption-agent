import pandas as pd
import streamlit as st

from config.settings import TARGET_LABELS
from src.ui.components import MODEL_LABELS, current_bundle, forecast_chart, show, sidebar, signed_pct, traffic_banner

port = sidebar()
bundle, _ = current_bundle(port)
fc = bundle["forecast"]
st.title(port)
st.caption(bundle["chokepoint"]["route"])
traffic_banner(fc)

a, b, c, d = st.columns(4)
a.metric("Forecast, container vessels a day", f"{fc['week_mean_predicted']:.1f}", help=f"Average of {fc['days'][0]['date']} to {fc['days'][-1]['date']}")
b.metric("Normal", f"{fc['week_mean_normal']:.1f}", help="Median of the past year, adjusted for weekday")
c.metric("Forecast against normal", signed_pct(fc["deviation_pct"]))
d.metric("Against its peak year", signed_pct(fc["structural_gap_pct"]), help=f"Highest yearly level since 2019: {fc['structural_reference']:g} a day")

st.subheader("Container vessels per day")
show(forecast_chart(fc))
tbl = pd.DataFrame(fc["days"])
tbl["model_used"] = tbl["model_used"].map(MODEL_LABELS)
st.dataframe(tbl[["date", "predicted", "low80", "high80", "normal", "model_used"]], hide_index=True, width="stretch", column_config={
    "date": "Date", "predicted": st.column_config.NumberColumn("Predicted", format="%.1f"), "low80": st.column_config.NumberColumn("80% band, low", format="%.1f"),
    "high80": st.column_config.NumberColumn("80% band, high", format="%.1f"), "normal": st.column_config.NumberColumn("Normal", format="%.1f"),
    "model_used": st.column_config.TextColumn("Model", help="Chosen per chokepoint on 2022-2024 data")})

st.subheader("Supporting measures")
for col, (t, s) in zip(st.columns(2), bundle["support_forecasts"].items()):
    label = TARGET_LABELS[t]
    unit = "" if t == "n_total" else " t"
    col.metric(label[0].upper() + label[1:] + ", a day", f"{s['week_mean_predicted']:,.0f}{unit}", f"{signed_pct(s['deviation_pct'])} against normal", delta_color="off", delta_arrow="off")
st.caption("`n_container` counts container ships, not boxes or TEU. `capacity_container` is the cargo those ships are estimated to carry, not their capacity.")
