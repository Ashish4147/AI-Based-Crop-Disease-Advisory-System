"""
weather_provider.py
---------------------
Provides rain-forecast info used by the Constrained Optimization stage to
decide WHEN to recommend applying a pesticide spray (spraying right before
rain washes it off and wastes the farmer's money/time).

TWO IMPLEMENTATIONS
1. OpenWeatherMapProvider - hits the real OpenWeatherMap "5 day / 3 hour"
   forecast API. Needs a free API key from https://openweathermap.org/api
   (sign up -> API keys tab -> copy the default key). New keys can take up
   to ~1-2 hours to activate after signup, so if you get an auth error right
   after creating a key, that's normal -- wait a bit and try again.
2. MockWeatherProvider - returns a forecast you set manually in code. Use
   this to test the recommendation logic without needing internet access or
   a real API key (this is what test_recommendation_demo.py uses).

Both implementations share the same interface (get_rain_risk), so
recommendation_engine.py doesn't care which one it's given.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional
import requests
from zoneinfo import ZoneInfo


@dataclass
class CurrentWeather:
    temperature_c: Optional[float]
    humidity_percent: Optional[float] = None
    description: str = ""
    source: str = ""


@dataclass
class RainRisk:
    rain_expected: bool
    max_probability: float   # 0.0-1.0, highest chance-of-rain in the checked window
    hours_checked: int
    detail: str               # human-readable note, e.g. which time slot had the risk
    source: str                # "openweathermap" or "mock" -- always show this to the user


def _forecast_time_in_ist(value: object) -> str:
    """OpenWeather forecast timestamps are UTC; display them as Asia/Kolkata."""
    text = str(value or "unknown time")
    try:
        utc_time = datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return utc_time.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M IST")
    except (TypeError, ValueError):
        return f"{text} IST"


class WeatherProvider:
    """Base interface. Subclasses implement get_rain_risk()."""

    def get_current_weather(self, lat: float, lon: float) -> CurrentWeather:
        raise NotImplementedError

    def get_rain_risk(self, lat: float, lon: float, hours: int = 24, threshold: float = 0.5) -> RainRisk:
        raise NotImplementedError


class OpenWeatherMapProvider(WeatherProvider):
    CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
    FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("OpenWeatherMapProvider needs a non-empty api_key.")
        self.api_key = api_key

    def get_current_weather(self, lat: float, lon: float) -> CurrentWeather:
        params = {"lat": lat, "lon": lon, "appid": self.api_key, "units": "metric"}
        try:
            resp = requests.get(self.CURRENT_URL, params=params, timeout=10)
        except requests.RequestException as e:
            raise RuntimeError(
                f"Could not reach OpenWeatherMap for current weather (network issue: {type(e).__name__})."
            ) from e

        if resp.status_code == 401:
            raise RuntimeError("OpenWeatherMap rejected the API key (401 Unauthorized) for current weather.")
        if resp.status_code != 200:
            raise RuntimeError(
                f"OpenWeatherMap current-weather error: {resp.status_code} {resp.text[:200]}"
            )

        data = resp.json()
        main = data.get("main", {})
        temperature = main.get("temp")
        if temperature is None:
            raise RuntimeError("OpenWeatherMap current-weather response had no temperature.")

        weather_items = data.get("weather", [])
        description = weather_items[0].get("description", "") if weather_items else ""
        return CurrentWeather(
            temperature_c=float(temperature),
            humidity_percent=float(main["humidity"]) if main.get("humidity") is not None else None,
            description=description,
            source="openweathermap",
        )

    def get_rain_risk(self, lat: float, lon: float, hours: int = 24, threshold: float = 0.5) -> RainRisk:
        params = {"lat": lat, "lon": lon, "appid": self.api_key, "units": "metric"}
        try:
            resp = requests.get(self.FORECAST_URL, params=params, timeout=10)
        except requests.RequestException as e:
            raise RuntimeError(
                f"Could not reach OpenWeatherMap (network issue: {type(e).__name__}). "
                "Check your internet connection, or use MockWeatherProvider for offline testing."
            ) from e

        if resp.status_code == 401:
            raise RuntimeError(
                "OpenWeatherMap rejected the API key (401 Unauthorized). "
                "If you just created the key, it can take 1-2 hours to activate -- try again shortly. "
                "Otherwise, double-check you copied the key correctly."
            )
        if resp.status_code != 200:
            raise RuntimeError(f"OpenWeatherMap returned an error: {resp.status_code} {resp.text[:200]}")

        data = resp.json()
        slots_needed = max(1, hours // 3)   # API gives 3-hour steps
        forecast_slots = data.get("list", [])[:slots_needed]

        if not forecast_slots:
            raise RuntimeError("OpenWeatherMap response had no forecast data -- check lat/lon values.")

        best_prob = 0.0
        best_slot_time = None
        for slot in forecast_slots:
            pop = float(slot.get("pop", 0.0))  # "probability of precipitation", 0.0-1.0
            if pop > best_prob:
                best_prob = pop
                best_slot_time = _forecast_time_in_ist(slot.get("dt_txt", "unknown time"))

        rain_expected = best_prob >= threshold
        detail = (
            f"Highest rain chance in next {hours}h: {best_prob*100:.0f}% (around {best_slot_time})"
            if rain_expected
            else f"No significant rain expected in next {hours}h (highest chance: {best_prob*100:.0f}%)"
        )
        return RainRisk(
            rain_expected=rain_expected,
            max_probability=best_prob,
            hours_checked=hours,
            detail=detail,
            source="openweathermap",
        )


class MockWeatherProvider(WeatherProvider):
    """For testing without internet/API key. Set the forecast you want to test against."""

    def __init__(
        self,
        rain_expected: bool,
        probability: float = 0.8,
        detail: Optional[str] = None,
        temperature_c: Optional[float] = None,
    ):
        self._rain_expected = rain_expected
        self._probability = probability
        self._detail = detail or ("Mocked: rain expected" if rain_expected else "Mocked: no rain expected")
        self._temperature_c = temperature_c

    def get_current_weather(self, lat: float, lon: float) -> CurrentWeather:
        return CurrentWeather(
            temperature_c=self._temperature_c,
            source="mock",
        )

    def get_rain_risk(self, lat: float, lon: float, hours: int = 24, threshold: float = 0.5) -> RainRisk:
        return RainRisk(
            rain_expected=self._rain_expected,
            max_probability=self._probability,
            hours_checked=hours,
            detail=self._detail,
            source="mock",
        )
