"""
Weather Tool
Uses Open-Meteo geocoding + forecast APIs. No API key is required.

Flow:
city -> geocoding -> coordinates -> current weather -> formatted result + source
"""

from __future__ import annotations

from typing import Any
import requests


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


WEATHER_CODES = {
    0: "晴",
    1: "大致晴",
    2: "局部多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "中毛毛雨",
    55: "大毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "小阵雨",
    81: "中阵雨",
    82: "强阵雨",
    95: "雷暴",
    96: "雷暴伴小冰雹",
    99: "雷暴伴大冰雹",
}


def _geocode(city: str) -> dict[str, Any]:
    response = requests.get(
        GEOCODING_URL,
        params={"name": city, "count": 1, "language": "zh", "format": "json"},
        timeout=10,
    )
    response.raise_for_status()
    results = response.json().get("results") or []
    if not results:
        raise ValueError(f"找不到城市：{city}")
    return results[0]


def get_weather(city: str) -> dict[str, Any]:
    """Return current weather for a city."""
    city = city.strip()
    if not city:
        raise ValueError("city 不能为空")

    place = _geocode(city)
    lat, lon = place["latitude"], place["longitude"]

    response = requests.get(
        WEATHER_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,weather_code,wind_speed_10m"
            ),
            "timezone": "auto",
        },
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    current = data["current"]

    code = int(current["weather_code"])
    weather = WEATHER_CODES.get(code, f"天气代码 {code}")

    return {
        "used": True,
        "city": place.get("name", city),
        "country": place.get("country", ""),
        "temperature_c": current["temperature_2m"],
        "feels_like_c": current["apparent_temperature"],
        "humidity_pct": current["relative_humidity_2m"],
        "precipitation_mm": current["precipitation"],
        "wind_kmh": current["wind_speed_10m"],
        "weather": weather,
        "observed_at": current["time"],
        "source": "Open-Meteo",
        "source_url": "https://open-meteo.com/",
    }
