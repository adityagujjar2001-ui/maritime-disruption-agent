"""Shared pieces of the dashboard: colours, charts, banners, the sidebar."""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import chokepoint_names
from src.agent.template import NAMES
from src.services import bundle_store
from src.services.pipeline import build_bundle, refresh_traffic, traffic_context

BANDS = {"Low": ("green", ":material/check_circle:"), "Moderate": ("yellow", ":material/info:"), "High": ("orange", ":material/warning:"),
         "Critical": ("red", ":material/error:"), "Insufficient data": ("gray", ":material/help:")}
STATUS_TEXT = {"ok": "Working", "stale": "Old or partial", "unavailable": "Unavailable", "not_configured": "Not set up", "not_fetched": "Not fetched", "context_only": "Context only"}
WEATHER = {"wave_height_m": "Highest wave (m)", "swell_height_m": "Highest swell (m)", "wind_gust_kmh": "Strongest gust (km/h)",
           "precipitation_mm": "Rain (mm)", "visibility_min_m": "Lowest visibility (m)"}


def tokens() -> dict[str, str]:
    """Validated palette slots, chosen per theme."""
    dark = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
    return ({"actual": "#338ced", "forecast": "#e76624", "band": "rgba(231,102,36,.22)", "muted": "#9c9c9c", "grid": "#383838", "ink": "#efefef"} if dark else
            {"actual": "#257de0", "forecast": "#f47230", "band": "rgba(244,114,48,.20)", "muted": "#666666", "grid": "#e4e4e4", "ink": "#191919"})


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    t = tokens()
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=t["ink"], size=13), hoverlabel=dict(font_size=13), bargap=.35, **kw)
    fig.update_xaxes(showgrid=False, linecolor=t["grid"], tickfont_color=t["muted"], automargin=True)
    fig.update_yaxes(gridcolor=t["grid"], zeroline=False, tickfont_color=t["muted"], rangemode="tozero", automargin=True)
    return fig


def forecast_chart(fc: dict[str, Any], days_back: int = 56) -> go.Figure:
    t = tokens()
    hist = pd.DataFrame(fc["history"]).tail(days_back)
    wk = pd.DataFrame(fc["days"])
    fig = go.Figure()
    fig.add_scatter(x=wk["date"], y=wk["high80"], mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=wk["date"], y=wk["low80"], mode="lines", line_width=0, fill="tonexty", fillcolor=t["band"], name="80% band", hoverinfo="skip")
    recent = pd.DataFrame(fc["recent_actual"])[["date", "normal"]]
    normal = pd.concat([recent, wk[["date", "normal"]]])
    fig.add_scatter(x=normal["date"], y=normal["normal"], mode="lines", name="Normal", line=dict(color=t["muted"], width=2, dash="dot"),
                    hovertemplate="%{y:.1f}")
    fig.add_scatter(x=hist["date"], y=hist["value"], mode="lines", name="Observed", line=dict(color=t["actual"], width=2), hovertemplate="%{y:.0f}")
    if fc["bridge_days"] and fc["window_mode"] == "live":
        joins = [{"date": hist["date"].iloc[-1], "predicted": hist["value"].iloc[-1]}], [{"date": wk["date"][0], "predicted": wk["predicted"][0]}]
        br = pd.DataFrame(joins[0] + fc["bridge_days"] + joins[1])
        fig.add_scatter(x=br["date"], y=br["predicted"], mode="lines", name="Estimate, not yet published",
                        line=dict(color=t["forecast"], width=2, dash="dash"), hovertemplate="%{y:.1f}")
    fig.add_scatter(x=wk["date"], y=wk["predicted"], mode="lines+markers", name="Forecast", line=dict(color=t["forecast"], width=2),
                    marker_size=8, customdata=wk[["low80", "high80"]], hovertemplate="%{y:.1f} (80%: %{customdata[0]:.1f} to %{customdata[1]:.1f})")
    _layout(fig, 380, hovermode="x unified", legend=dict(orientation="h", y=1.1, x=0))
    return fig


def contribution_chart(risk: dict[str, Any]) -> go.Figure | None:
    rows = [(NAMES[k], f["contribution"], f["peak_subscore"]) for k, f in risk["factors"].items() if f["contribution"] is not None]
    if not rows:
        return None
    rows.sort(key=lambda r: r[1])
    t = tokens()
    fig = go.Figure(go.Bar(x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h", marker=dict(color=t["actual"], cornerradius=4),
                           text=[f"{r[1]:g}" for r in rows], textposition="outside", textfont_color=t["ink"], cliponaxis=False,
                           customdata=[r[2] for r in rows], hovertemplate="%{y}: %{x:.1f} points<br>Subscore %{customdata:.0f} of 100<extra></extra>"))
    _layout(fig, 60 + 38 * len(rows))
    fig.update_xaxes(visible=False, range=[0, max(5, max(r[1] for r in rows)) * 1.15])
    return fig


def daily_index_chart(risk: dict[str, Any]) -> go.Figure:
    t, d = tokens(), pd.DataFrame(risk["daily"])
    fig = go.Figure(go.Bar(x=pd.to_datetime(d["date"]).dt.strftime("%a %d"), y=d["index"], marker=dict(color=t["actual"], cornerradius=4),
                           text=d["index"].round().astype(int), textposition="outside", textfont_color=t["ink"], cliponaxis=False,
                           hovertemplate="%{x}: %{y:.1f}<extra></extra>"))
    _layout(fig, 250)
    fig.update_xaxes(tickangle=0)
    fig.update_yaxes(range=[0, 108], tickvals=[0, 30, 60, 80, 100])
    return fig


def horizon_chart(rows: list[dict]) -> go.Figure:
    t, d = tokens(), pd.DataFrame(rows)
    fig = go.Figure()
    for model, name, colour in (("seasonal_naive", "Same weekday last week", t["muted"]), ("production", "Production model", t["actual"])):
        g = d[d["model"] == model]
        fig.add_scatter(x=g["horizon"], y=g["WAPE"], mode="lines+markers", name=name, line=dict(color=colour, width=2), marker_size=8, hovertemplate="%{y:.1f}%")
    _layout(fig, 300, hovermode="x unified", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(title="Days after the last observation", dtick=1)
    fig.update_yaxes(ticksuffix="%")
    return fig


def signed_pct(v: float) -> str:
    """No '-0%'."""
    return f"{round(v) + 0:+.0f}%" if round(v) else "0%"


MODEL_LABELS = {"blend": "XGBoost + SARIMAX", "ma28": "28-day mean", "sarimax": "SARIMAX", "xgb_direct_anchored": "XGBoost"}


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, theme=None)


def band_badge(band: str) -> None:
    colour, icon = BANDS[band]
    st.badge(band, icon=icon, color=colour)


def traffic_banner(fc: dict[str, Any]) -> None:
    if fc["window_mode"] == "historical":
        st.warning(f"**Traffic data is {fc['data_age_days']} days old.** It ends on {fc['last_observation']}, so the forecast below covers days that have "
                   "already passed. Use **Refresh traffic** in the sidebar.", icon=":material/history:")


def sidebar() -> str:
    """Chokepoint picker and the two refresh actions. Returns the selected chokepoint."""
    meta = traffic_context()["meta"]
    names = chokepoint_names()
    with st.sidebar:
        st.session_state.setdefault("port", names[0])
        port = st.selectbox("Chokepoint", names, index=names.index(st.session_state["port"]))
        st.session_state["port"] = port
        st.caption(f"Traffic observed to **{meta['latest_observation']}**")
        if st.button("Refresh traffic", icon=":material/sync:", width="stretch", help="Downloads new PortWatch data. It is published once a week."):
            with st.spinner("Reading PortWatch"):
                h = refresh_traffic()
            st.session_state["traffic_message"] = (h.status, h.detail)
            st.rerun()
        if st.button("Fetch evidence", icon=":material/travel_explore:", width="stretch", type="primary",
                     help="Weather, hazards, notices and headlines for this chokepoint."):
            with st.spinner("Asking each source"):
                bundle_store.save(build_bundle(port, force=True))
            st.session_state.pop(f"report_{port}", None)
            st.rerun()
        if msg := st.session_state.pop("traffic_message", None):
            (st.success if msg[0] == "ok" else st.error)(msg[1])
        st.caption("Experimental decision support. Not a navigation or safety advisory.")
    return port


def current_bundle(port: str) -> tuple[dict[str, Any], bool]:
    """(bundle, fetched). Without a fetch today, a traffic-only bundle that says so."""
    latest = traffic_context()["meta"]["latest_observation"]
    if b := bundle_store.load(port, latest):
        return b, True
    key = f"offline_{port}_{latest}_{pd.Timestamp.now('UTC').date()}"
    if key not in st.session_state:
        st.session_state[key] = build_bundle(port, fetch_external=False)
    return st.session_state[key], False


def not_fetched_note(fetched: bool) -> None:
    if not fetched:
        st.info("No outside evidence has been fetched today. Select **Fetch evidence** in the sidebar.", icon=":material/travel_explore:")
