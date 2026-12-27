"""IMF PortWatch traffic refresh with two independent routes.

Route 1  ArcGIS query service: small, incremental. Reported degraded since 2026-10-27: slow queries return HTTP 200
         with {"error": ...}. `_reject_error_body` turns that into a failure instead of an empty result.
Route 2  ArcGIS Hub CSV export of the same layer: the full table, about 9 MB, served from cache.

The last 35 days are always re-read, because PortWatch revises recent days.
"""
from __future__ import annotations

import io

import pandas as pd

from config.settings import chokepoints
from src.data_sources.http import SourceUnavailable, fetch
from src.data_sources.traffic_store import NUMERIC, REQUIRED, SchemaError, load_traffic, normalise, save_traffic

QUERY_URL = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Chokepoints_Data/FeatureServer/0/query"
HUB_CSV_URL = "https://hub.arcgis.com/api/download/v1/items/3da2b9ca97684916b75c4013f95d18ab/csv"
PAGE, OVERLAP_DAYS = 2000, 35


def _reject_error_body(body: dict) -> None:
    if not isinstance(body, dict) or "error" in body:
        raise ValueError(f"ArcGIS error body: {str(body)[:120]}")
    if "features" not in body:
        raise ValueError("ArcGIS response has no features")


def _where(since: pd.Timestamp) -> str:
    ids = ",".join(f"'{c['portid']}'" for c in chokepoints())
    # Integer year/month columns, so the filter does not depend on how the server parses dates.
    return f"portid IN ({ids}) AND (year > {since.year} OR (year = {since.year} AND month >= {since.month}))"


def fetch_query(since: pd.Timestamp, **kw) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        params = {"where": _where(since), "outFields": ",".join(REQUIRED), "orderByFields": "portid,date",
                  "resultOffset": offset, "resultRecordCount": PAGE, "returnGeometry": "false", "f": "json"}
        body = fetch(QUERY_URL, params, ttl_s=0, max_stale_s=0, timeout=40, check=_reject_error_body, **kw).body
        page = [f["attributes"] for f in body["features"]]
        rows += page
        if not page or not (body.get("exceededTransferLimit") or len(page) == PAGE):
            break
        offset += len(page)
    if not rows:
        raise SourceUnavailable("PortWatch query returned no rows")
    return normalise(pd.DataFrame(rows))


def _reject_non_csv(text: str) -> None:
    if not set(REQUIRED) <= {c.strip('"\ufeff ') for c in text.split("\n", 1)[0].split(",")}:
        raise ValueError("Hub export is not the expected CSV")


def fetch_hub_csv(**kw) -> pd.DataFrame:
    text = fetch(HUB_CSV_URL, kind="text", ttl_s=0, max_stale_s=0, timeout=120, check=_reject_non_csv, **kw).body
    df = pd.read_csv(io.StringIO(text.lstrip("\ufeff")))
    return normalise(df[df["portid"].isin([c["portid"] for c in chokepoints()])])


def merge_refresh(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """New rows win where both exist. Refuses a refresh that would move history backwards or leave a gap."""
    ids = [c["portid"] for c in chokepoints()]
    old, new = old[old["portid"].isin(ids)], new[new["portid"].isin(ids)]
    for c in chokepoints():
        a, b = old.loc[old["portid"] == c["portid"], "date"], new.loc[new["portid"] == c["portid"], "date"]
        if b.empty:
            raise SchemaError(f"{c['portname']}: missing from the refresh")
        if b.max() < a.max():
            raise SchemaError(f"{c['portname']}: refresh ends {b.max().date()}, older than the stored {a.max().date()}")
        if b.min() > a.max() + pd.Timedelta(days=1):
            raise SchemaError(f"{c['portname']}: gap between {a.max().date()} and {b.min().date()}")
    both = old.merge(new, on=["portid", "date"], suffixes=("", "_new"))
    revised = int((both["n_total"] != both["n_total_new"]).sum())
    merged = pd.concat([old, new]).drop_duplicates(["portid", "date"], keep="last").sort_values(["portname", "date"])
    return merged.reset_index(drop=True), {"rows_added": len(merged) - len(old), "rows_revised": revised}


def refresh(**kw) -> dict:
    """Update the local store. Raises SourceUnavailable with both reasons when neither route works."""
    old, meta = load_traffic()
    since = old["date"].max() - pd.Timedelta(days=OVERLAP_DAYS)
    reasons = []
    for name, url, get in (("arcgis_query", QUERY_URL, lambda: fetch_query(since, **kw)),
                           ("hub_csv", HUB_CSV_URL, lambda: fetch_hub_csv(**kw))):
        try:
            merged, stats = merge_refresh(old, get())
            return save_traffic(merged, name, url, stats | {"routes_failed": reasons})
        except (SourceUnavailable, SchemaError, ValueError, KeyError) as exc:
            reasons.append(f"{name}: {exc}")
    raise SourceUnavailable(" | ".join(reasons))


__all__ = ["refresh", "fetch_query", "fetch_hub_csv", "merge_refresh", "NUMERIC"]
