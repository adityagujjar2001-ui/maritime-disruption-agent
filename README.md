# Maritime chokepoint early warning

A Streamlit app for eight shipping chokepoints. It forecasts container-vessel counts for the next seven days, gathers weather, hazard,
news and official-notice evidence, combines them into a 0–100 risk index, and writes a situation report with sources.

It is an experimental decision aid. It is not a navigation or safety advisory, and the index is not a probability.

## Start

Needs Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # optional: pick a language model
python -m streamlit run app.py
```

Then, in the sidebar:

1. **Refresh traffic.** The bundled data ends on 12 July 2026. Until you refresh, the app says so and does not score traffic.
2. **Fetch evidence** for a chokepoint.
3. Open **Situation report** and build it.

After the first refresh, retrain once, because the saved models end in July: `python -m models.train_traffic_model` (about 5 minutes).

## What the tests showed

Full tables: [reports/BACKTEST.md](reports/BACKTEST.md). Holdout: 1 January 2025 to 12 July 2026.

| D+1 to D+7, all chokepoints | WAPE |
|---|---:|
| Production (mean of XGBoost and SARIMAX) | 14.6% |
| SARIMAX alone | 14.8% |
| XGBoost alone | 14.8% |
| 28-day mean | 15.0% |
| Same weekday last week | 20.1% |

- **The forecast gives the level, not the day.** Inside six of the eight chokepoints R² is below 0.10. Daily counts scatter around a slow-moving level.
- **XGBoost does not win alone at seven days.** It ties with SARIMAX. Averaging the two is slightly better than XGBoost alone.
- **The 80% bands hold** on 79% of holdout days.
- **Traffic rarely warns in advance.** The notebook's system warning fired before 4 of 10 catalogued events. Counting only data PortWatch had already published, it is 1 of 10.
- **A sudden closure is not foreseeable from traffic.** On 27 February 2026 the model expected about 16 container vessels a day through Hormuz. Within three days there were almost none.

## How it works

```
PortWatch ─► checks ─► forecast (16 horizons) ─┐
Open-Meteo, GDACS, GDELT, notices, ACLED ──────┴─► risk index ─► evidence bundle ─► report (LLM or template) ─► checks ─► app
```

**Forecast.** One XGBoost model per horizon, pooled over the eight chokepoints, averaged with a SARIMAX per chokepoint. Suez uses a 28-day mean, which did better there.
PortWatch publishes weekly, so its newest day is two to eight days old. The models therefore reach 16 days past the last observation, and the app shows the next seven *calendar* days.

**Normal.** The median of the past 365 days, adjusted for weekday. A loss that lasts for years becomes the new normal, so the app also shows the gap to the peak year (Suez: −58%).

**Risk index.** `100 × (1 − Π(1 − cap × subscore / 100))`. Each factor has a cap on what it can reach alone. A weighted average would have rated a fully closed strait in calm weather as Low or Moderate.
All weights, curves and caps are in [config/risk_weights.yaml](config/risk_weights.yaml).

**Missing data.** A failed source lowers completeness and is named. When too little is left, a low score is replaced by "Insufficient data".

**Report.** Python fixes every number first. The model gets read-only tools and returns structured claims. Each claim is checked: evidence IDs must exist, and numbers and dates must be in the data.
A failed draft goes back once. If it fails again, a fixed template is used. The check catches untraceable figures and sources; it cannot catch a wrong interpretation written without numbers.

## Before you rely on it

- **The live connectors have not been run against the real services.** They were built in a workspace that blocks those sites, from API documentation, and tested with made-up responses in the documented shape. Check the source table under **Model and data health** on your first run. The NGA and MARAD readers are the likeliest to need a fix.
- **No live language model has been used either.** The agent was tested with a scripted stand-in.
- **Only the traffic factor has been backtested.** Nobody archives past headlines, notices and weather forecasts in a form that could be tested here. Start saving the bundles in `data/cache/bundles` if you want to calibrate later.
- **Canal authorities have no free API.** Enter their notices in [config/manual_notices.yaml](config/manual_notices.yaml). It is the most dependable operational input.
- **Each chokepoint is one point and a radius**, taken from PortWatch. Polygons are not drawn yet.

## Differences from the plan

| Plan | Built | Why |
|---|---|---|
| Horizons D+1 to D+7 | D+1 to D+16, showing seven | Publication delay would leave part of the week in the past |
| XGBoost as the main model | XGBoost and SARIMAX averaged | Better on 2022–2024, confirmed on the holdout |
| Event catalogue missing | Ten rows recovered | They are printed in the notebook output. Eight names are cut off; severity and sources are lost |
| `capacity_container` as capacity | Labelled trade volume in tons | PortWatch defines it as cargo carried |
| PortWatch query service | Plus the Hub CSV export as a second route | The query service has been reported as degraded since 27 October 2026 |
| NOAA/NWS | Left out | It covers US waters only |
| Disruption classifier | Not trained | Ten events are too few |

The notebook's anomaly layer is kept in `src/forecasting/anomaly.py` and shown beside the index, not inside it, because it also reacts to surges.

## Commands

| Command | Does |
|---|---|
| `python -m pytest` | Runs the tests (about a minute) |
| `python -m models.evaluate_forecasts select` | Compares models on 2022–2024 (about 8 minutes) |
| `python -m models.evaluate_forecasts holdout` | Scores the frozen choice on the holdout |
| `python -m models.train_traffic_model` | Retrains on the newest traffic data |
| `python -m src.risk.backtest` | Tests the traffic signals against the event list |
| `python -m models.write_backtest_report` | Rebuilds `reports/BACKTEST.md` |

## Data and terms

| Source | Terms |
|---|---|
| IMF PortWatch | Check the terms on portwatch.imf.org before public use |
| Open-Meteo | Free tier is for non-commercial use; data is CC BY 4.0 and needs attribution |
| GDACS | Free; acknowledge GDACS |
| GDELT | Free and open; one request every five seconds. Headlines belong to their publishers |
| ACLED | Needs an account; its terms limit some uses |
| World Bank | Open data; used as background only, never scored |

A hosted Streamlit app cannot reach Ollama on your laptop. Use Groq or Gemini there, with keys in Streamlit secrets.
