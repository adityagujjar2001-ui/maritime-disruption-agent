"""SYNTHETIC payloads in the shape each provider documents. Invented values, never shown in the app.

They were written from API docs and public examples, not recorded from live calls.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

NOW = datetime(2026, 7, 14, 9, 0, tzinfo=timezone.utc)          # two days after the bundled CSV ends


def hours(days=8, start=NOW):
    d0 = start.replace(hour=0, minute=0)
    return [(d0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(24 * days)]


def weather_body(gust=40.0, wave=1.0):
    t = hours()
    n = len(t)
    return {"latitude": 1.0, "longitude": 1.0, "hourly": {
        "time": t, "wind_speed_10m": [gust / 2] * n, "wind_gusts_10m": [gust] * n, "precipitation": [0.0] * n, "visibility": [20000.0] * n,
        "wave_height": [wave] * n, "swell_wave_height": [wave / 2] * n}}


def gdacs_feature(lat, lon, level="Orange", kind="TC", eventid=1, current="true", name="SYNTHETIC cyclone"):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": {
        "eventtype": kind, "eventid": eventid, "episodeid": 1, "name": name, "alertlevel": level, "episodealertlevel": level,
        "iscurrent": current, "fromdate": "2026-07-12T00:00:00", "todate": "2026-07-16T00:00:00", "datemodified": "2026-07-14T06:00:00",
        "severitydata": {"severitytext": "Synthetic severity"}, "url": {"report": "https://www.gdacs.org/report.aspx?eventid=1&eventtype=TC"}}}


def article(title, domain="example.com", seen="20260714T060000Z", path="a"):
    return {"url": f"https://{domain}/{path}", "url_mobile": "", "title": title, "seendate": seen, "socialimage": "", "domain": domain,
            "language": "English", "sourcecountry": "United States"}


def nga_warning(text, number=1):
    return {"msgYear": 2026, "msgNumber": number, "navArea": "P", "subregion": "62", "text": text, "status": "A", "issueDate": "130500Z JUL 2026"}


MARAD_HTML = ('<ul><li><a href="/msci/2026-004-strait-hormuz-synthetic">2026-004-Strait of Hormuz-Synthetic advisory</a></li>'
              '<li><a href="/msci/2026-005-elsewhere">2026-005-Elsewhere-Other</a></li></ul>')
WORLD_BANK = [{"page": 1}, [{"country": {"id": "IR", "value": "Iran"}, "countryiso3code": "IRN", "date": "2025", "value": 12.34}]]


class Response:
    def __init__(self, body, status=200, text=None):
        self._b, self.status_code, self.text = body, status, text if text is not None else ""

    def json(self):
        if isinstance(self._b, Exception):
            raise self._b
        return self._b


def router(overrides=None):
    """A stand-in for requests.get. Override any route with a Response or an exception."""
    routes = {
        "marine-api.open-meteo.com": Response(weather_body()), "api.open-meteo.com": Response(weather_body()),
        "gdacs.org": Response({"type": "FeatureCollection", "features": []}), "gdeltproject.org": Response({"articles": []}),
        "msi.nga.mil": Response({"broadcast-warn": []}), "maritime.dot.gov": Response(None, text=MARAD_HTML),
        "worldbank.org": Response(WORLD_BANK)} | (overrides or {})

    def get(url, params=None, **kw):
        for host, r in routes.items():
            if host in url:
                r = r(url, params) if callable(r) else r
                if isinstance(r, Exception):
                    raise r
                return r
        raise AssertionError(f"unexpected URL {url}")
    return get
