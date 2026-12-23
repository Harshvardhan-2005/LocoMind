"""Tests for the Open-Meteo weather tool."""

from __future__ import annotations

import httpx

from locomind.tools.weather import fetch_weather


def test_fetch_weather_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": "Delhi",
                            "country": "India",
                            "latitude": 28.6139,
                            "longitude": 77.2090,
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "current": {
                    "temperature_2m": 24.5,
                    "relative_humidity_2m": 45,
                    "wind_speed_10m": 8.2,
                    "weather_code": 1,
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch_weather("Delhi", client=client)
    assert "Delhi, India" in result
    assert "24.5°C" in result
    assert "Mainly clear" in result


def test_fetch_weather_unknown_city() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch_weather("NoSuchPlaceXYZ", client=client)
    assert result == "Unknown city: 'NoSuchPlaceXYZ'."


def test_fetch_weather_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch_weather("London", client=client)
    assert result.startswith("Error fetching weather for 'London':")
