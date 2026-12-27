import json

import pandas as pd
import streamlit as st

from config.settings import REPORTS
from src.forecasting.predictor import metadata
from src.services.pipeline import traffic_context
from src.ui.components import STATUS_TEXT, current_bundle, horizon_chart, not_fetched_note, show, sidebar

port = sidebar()
bundle, fetched = current_bundle(port)
m, meta = metadata(), traffic_context()["meta"]
met = m["metrics"]["n_container"]
overall = pd.DataFrame(met["overall_h1_7"]).set_index("model")
st.title("Model and data health")

a, b, c, d = st.columns(4)
a.metric("Latest traffic day", meta["latest_observation"])
b.metric("Model trained to", m["training_cutoff"])
c.metric("Error, seven-day forecast", f"{overall.loc['production', 'WAPE']:.1f}%", help="WAPE on the holdout, 2025 onward")
d.metric("80% band holds", f"{100 * met['band_coverage_overall_h1_7']:.0f}% of days")
if (pd.Timestamp(meta["latest_observation"]) - pd.Timestamp(m["training_cutoff"])).days > 90:
    st.info("The model is more than 90 days older than the traffic data. Run `python -m models.train_traffic_model`.", icon=":material/model_training:")

st.subheader(f"Sources, {port}")
not_fetched_note(fetched)
h = pd.DataFrame(bundle["source_health"])
h["status"] = h["status"].map(STATUS_TEXT)
st.dataframe(h[["source", "status", "records", "detail", "last_success"]], hide_index=True, width="stretch",
             column_config={"source": "Source", "status": "Status", "records": "Records", "detail": "Detail", "last_success": "Last success"})
st.caption("Open-Meteo data is CC BY 4.0. Traffic: IMF PortWatch. Hazards: GDACS. Headlines: GDELT.")

st.subheader("Forecast error by horizon")
show(horizon_chart(met["by_horizon"]))
st.caption("PortWatch publishes weekly, so the next seven days usually sit 3 to 15 days after the last observation.")

left, right = st.columns(2)
with left:
    st.subheader("Against other models")
    names = {"production": "Production (blend)", "xgb_direct_anchored": "XGBoost alone", "sarimax": "SARIMAX", "ma28": "28-day mean", "seasonal_naive": "Same weekday last week"}
    t = overall.rename(index=names)[["WAPE", "MAE", "RMSE", "R2", "bias"]].reset_index()
    st.dataframe(t, hide_index=True, width="stretch", column_config={"model": "Model", "WAPE": st.column_config.NumberColumn("WAPE %", format="%.2f"),
                 "MAE": st.column_config.NumberColumn(format="%.2f"), "RMSE": st.column_config.NumberColumn(format="%.2f"),
                 "R2": st.column_config.NumberColumn("R²", format="%.3f"), "bias": st.column_config.NumberColumn("Bias", format="%+.2f")})
with right:
    st.subheader("By chokepoint")
    p = pd.DataFrame(met["by_port_h1_7"]).pivot(index="portname", columns="model", values="WAPE").reset_index()
    p["coverage"] = p["portname"].map(met["band_coverage_by_port_h1_7"]) * 100
    st.dataframe(p, hide_index=True, width="stretch", column_config={"portname": "Chokepoint", "production": st.column_config.NumberColumn("WAPE %", format="%.1f"),
                 "seasonal_naive": st.column_config.NumberColumn("Last week %", format="%.1f", help="Error when simply repeating the same weekday of last week"), "coverage": st.column_config.NumberColumn("Band holds", format="%.0f%%")})

st.subheader("Does traffic warn before a disruption?")
bt = json.loads((REPORTS / "risk_backtest_summary.json").read_text())
rows = [{"Signal": n, "Warned before onset": f"{bt[k]['warned_before_onset_data_time']} of {bt[k]['events']}",
         "Same, once published": f"{bt[k]['warned_before_onset_visible']} of {bt[k]['events']}",
         "Flagged within a week after": f"{bt[k]['flagged_within_7_days_after_onset']} of {bt[k]['events']}",
         "False-alert days": f"{100 * bt[k]['false_alert_day_rate']:.1f}%", "Normal weeks alerting": f"{100 * bt[k]['chance_a_normal_week_has_an_alert']:.0f}%"}
        for k, n in (("index_causal_threshold", "Traffic part of the index"), ("notebook_system_warning", "Notebook system warning"))]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.markdown("Rarely. Ten events are too few to separate these results from luck, and PortWatch's two-to-eight-day publication delay removes most of the lead time. "
            "Earlier warning has to come from notices, security and weather, which have no archive to test against.")
