"""Weather tool powered by the Open-Meteo API."""

from __future__ import annotations

import httpx
from langchain_core.tools import tool

from locomind.config import load_settings

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


def fetch_weather(
    city: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 10.0,
) -> str:
    """Fetch current weather for a city using Open-Meteo."""
    cleaned = city.strip()
    if not cleaned:
        return "Error: city name cannot be empty."

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        geo_resp = http.get(
            _GEOCODE_URL,
            params={"name": cleaned, "count": 1, "language": "en", "format": "json"},
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        results = geo_data.get("results") or []
        if not results:
            return f"Unknown city: '{cleaned}'."

        place = results[0]
        lat = place["latitude"]
        lon = place["longitude"]
        name = place.get("name", cleaned)
        country = place.get("country", "")

        wx_resp = http.get(
            _FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            },
        )
        wx_resp.raise_for_status()
        current = wx_resp.json()["current"]
        temp = current["temperature_2m"]
        humidity = current["relative_humidity_2m"]
        wind = current["wind_speed_10m"]
        code = int(current.get("weather_code", -1))
        condition = _WEATHER_CODES.get(code, f"Weather code {code}")

        location = f"{name}, {country}" if country else str(name)
        return (
            f"Weather in {location}: {condition}, "
            f"{temp}°C, humidity {humidity}%, wind {wind} km/h."
        )
    except (httpx.HTTPError, TimeoutError, KeyError, TypeError, ValueError) as exc:
        return f"Error fetching weather for '{cleaned}': {exc}"
    finally:
        if owns_client:
            http.close()


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city using Open-Meteo.

    Args:
        city: City name (e.g. "Delhi", "London", "Tokyo").
    """
    settings = load_settings()
    return fetch_weather(city, timeout=settings.http_timeout_seconds)
