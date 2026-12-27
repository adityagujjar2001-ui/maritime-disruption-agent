"""The disruption catalogue, recovered from the notebook's saved output.

The original portwatch_disruption_events.csv was not in the archive. Its ten verified rows are printed in the
notebook, so dates, ports and classes are exact; eight event names were cut off by the notebook's display width.
Fields the notebook did not print (severity, cause_category, sources) are not recoverable.
"""
from __future__ import annotations

import pandas as pd

from config.settings import EVENT_CATALOGUE


def load_events() -> pd.DataFrame:
    return pd.read_csv(EVENT_CATALOGUE, parse_dates=["onset_date", "end_date"])
