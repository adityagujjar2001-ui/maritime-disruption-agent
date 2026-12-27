"""Distances and the distance rule."""
from __future__ import annotations

import math


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def distance_multiplier(km: float, radius_km: float, edge: float) -> float:
    """1 at the reference point, falling linearly to `edge` at the radius, 0 beyond it."""
    return 0.0 if km > radius_km else 1 - (1 - edge) * km / radius_km
