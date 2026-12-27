import pandas as pd
import streamlit as st

from src.agent.template import NAMES
from src.services.pipeline import anomaly_watch
from src.ui.components import STATUS_TEXT, band_badge, contribution_chart, current_bundle, daily_index_chart, not_fetched_note, show, sidebar

port = sidebar()
bundle, fetched = current_bundle(port)
r, w = bundle["risk"], bundle["risk_window"]
st.title(f"{port}: risk and evidence")
not_fetched_note(fetched)

a, b, c = st.columns(3)
a.metric("Risk index, highest day", "n/a" if r["index"] is None else f"{r['index']:.0f} / 100", help="An index, not a probability.")
with a:
    band_badge(r["band"])
b.metric("Highest on", r["peak_date"] or "n/a")
b.caption(f"Seven-day average: {'n/a' if r['seven_day_average'] is None else r['seven_day_average']}")
c.metric("Evidence available", f"{100 * r['completeness']:.0f}%")
if r["missing_factors"]:
    c.caption("Missing: " + ", ".join(NAMES[f].lower() for f in r["missing_factors"]))
if r["evidence_level"] != "full" and fetched:
    st.warning("Some evidence is missing or old. A low number here is not a sign of safety.", icon=":material/help:")

if r["index"] is not None:
    left, right = st.columns(2)
    with left:
        st.subheader("Index by day")
        show(daily_index_chart(r))
    with right:
        st.subheader("Points from each factor")
        show(contribution_chart(r))
st.caption(f"{w['start']} to {w['end']}. Bands: Moderate from 30, High from 60, Critical from 80. {r['calibration_status']}")

st.subheader("Factors")
tabs = st.tabs([NAMES[k] for k in r["factors"]])
for tab, (k, f) in zip(tabs, r["factors"].items()):
    with tab:
        st.markdown(f"**{STATUS_TEXT[f['status']]}**" + (f". {f['note']}" if f["note"] else ""))
        if k == "traffic":
            ch = anomaly_watch()[port]
            st.markdown(f"Anomaly tier on {ch['date']}: **{ch['state']}** (shown for context, not part of the index)")
        if f["drivers"]:
            d = pd.DataFrame(f["drivers"]).drop(columns=["evidence_id"], errors="ignore").dropna(axis=1, how="all")
            st.dataframe(d.rename(columns={"label": "Driver", "value": "Value", "subscore": "Subscore", "date": "Date"}).astype({"Value": str} if "value" in d else {}),
                         hide_index=True, width="stretch")
        elif f["status"] == "ok":
            st.write("The sources answered and reported nothing for this route.")

st.subheader("Evidence")
ev = pd.DataFrame(bundle["evidence"])
if ev.empty:
    st.write("No evidence records." if fetched else "Nothing fetched yet.")
else:
    ev["factor"] = ev["factor"].map(NAMES)
    ev["published_at"], ev["event_start"] = ev["published_at"].str.slice(0, 10), ev["event_start"].str.slice(0, 10)
    pick = st.segmented_control("Show", sorted(ev["factor"].unique()), selection_mode="multi", label_visibility="collapsed")
    view = ev[ev["factor"].isin(pick)] if pick else ev
    st.dataframe(view[["factor", "title", "summary", "source_name", "event_start", "published_at", "distance_km", "verification_status", "url", "retrieved_at"]],
                 hide_index=True, width="stretch", column_config={
                     "factor": "Factor", "title": st.column_config.TextColumn("Item", width="large"), "summary": "Summary", "source_name": "Source",
                     "event_start": "Event date", "published_at": "Published", "distance_km": st.column_config.NumberColumn("Distance (km)", format="%.0f"),
                     "verification_status": "Status", "url": st.column_config.LinkColumn("Link", display_text="Open"), "retrieved_at": "Retrieved"})
    st.caption("Headlines are leads, not confirmed events. Distances run from a single reference point.")
