"""Label a prediction using the closest entry in Natural Earth populated places."""

import json
from functools import lru_cache
from math import asin, cos, radians, sin, sqrt
from pathlib import Path


@lru_cache(maxsize=1)
def places():
    return json.loads(Path(__file__).with_name("places.json").read_text(encoding="utf-8"))


def distance(lat, lon, other_lat, other_lon):
    dy = radians(lat - other_lat)
    dx = radians(lon - other_lon)
    h = sin(dy / 2) ** 2 + cos(radians(lat)) * cos(radians(other_lat)) * sin(dx / 2) ** 2
    return 12742 * asin(sqrt(min(1.0, h)))


def candidate(lat, lon):
    km, name, country = min(
        (distance(lat, lon, y, x), name, country) for y, x, name, country in places()
    )
    return {
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "nearby_place": name,
        "place_country": country,
        "distance_to_place_km": round(km, 1),
    }
