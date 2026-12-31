"""
nasa_power_client.py
-----------------------
Fetches recent daily weather from NASA's POWER API (free, no API key needed).

IMPORTANT: NASA POWER data has a 2-7 day reporting lag -- it tells you what
the weather WAS recently, not what it will be. That's exactly right for
weather_candidate_ranking.py (figuring out which disease is likely, based on
recent conditions), but wrong for spray-timing (that still needs a real
forecast -- see weather_provider.py's OpenWeatherMapProvider for that).

TWO IMPLEMENTATIONS (same pattern as weather_provider.py)
1. NASAPowerClient - hits the real API.
2. MockNASAPowerClient - returns weather you set manually, for offline testing.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional
import pandas as pd
import requests

PARAMETERS = ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN"]
MISSING_VALUE = -999  # NASA POWER's sentinel for "no data" -- must convert to NaN, never treat as a real reading


class NASAPowerClient:
    BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

    def get_recent_weather(self, lat: float, lon: float, days_back: int = 7) -> pd.DataFrame:
        """Returns a DataFrame with one row per day for the last `days_back` days
        (up to today), columns = PARAMETERS above. Missing readings are NaN."""
        end = date.today() - timedelta(days=2)   # NASA POWER usually lags ~2 days minimum
        start = end - timedelta(days=days_back - 1)

        params = {
            "parameters": ",".join(PARAMETERS),
            "community": "AG",
            "latitude": lat,
            "longitude": lon,
            "start": start.strftime("%Y%m%d"),
            "end": end.strftime("%Y%m%d"),
            "format": "JSON",
        }
        try:
            resp = requests.get(self.BASE_URL, params=params, timeout=15)
        except requests.RequestException as e:
            raise RuntimeError(
                f"Could not reach NASA POWER (network issue): {e}. "
                "Use MockNASAPowerClient for offline testing."
            ) from e

        if resp.status_code != 200:
            raise RuntimeError(f"NASA POWER returned an error: {resp.status_code} {resp.text[:200]}")

        data = resp.json()
        try:
            param_data = data["properties"]["parameter"]
        except KeyError:
            raise RuntimeError(f"Unexpected NASA POWER response shape: {list(data.keys())}")

        rows = {}
        for param_name, day_values in param_data.items():
            for day_str, value in day_values.items():
                rows.setdefault(day_str, {})[param_name] = None if value == MISSING_VALUE else value

        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df = df.sort_index()
        df.index.name = "date"
        return df.reset_index()


@dataclass
class MockNASAPowerClient:
    """For offline testing. Give it a fixed set of daily readings to return."""
    t2m: float = 28.0
    rh2m: float = 80.0
    prectotcorr: float = 5.0
    ws2m: float = 2.0
    days_back: int = 7

    def get_recent_weather(self, lat: float, lon: float, days_back: Optional[int] = None) -> pd.DataFrame:
        n = days_back or self.days_back
        end = date.today() - timedelta(days=2)
        dates = [end - timedelta(days=i) for i in range(n)][::-1]
        return pd.DataFrame({
            "date": pd.to_datetime(dates),
            "T2M": [self.t2m] * n,
            "T2M_MAX": [self.t2m + 5] * n,
            "T2M_MIN": [self.t2m - 5] * n,
            "PRECTOTCORR": [self.prectotcorr] * n,
            "RH2M": [self.rh2m] * n,
            "WS2M": [self.ws2m] * n,
            "ALLSKY_SFC_SW_DWN": [18.0] * n,
        })
