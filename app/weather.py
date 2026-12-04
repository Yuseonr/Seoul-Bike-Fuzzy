"""Fetch hourly temperature, humidity and liquid rainfall for central Seoul."""

import json
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from .model import LIMITS

SEOUL = ZoneInfo("Asia/Seoul")
URL = "https://api.open-meteo.com/v1/forecast?" + urlencode(
    {
        "latitude": 37.5665,
        "longitude": 126.9780,
        "hourly": "temperature_2m,relative_humidity_2m,rain,showers",
        "timezone": "Asia/Seoul",
        "forecast_days": 2,
    }
)


def seoul_weather() -> dict:
    # Match the provider's local-hour bucket, including requests crossing midnight.
    with urlopen(URL, timeout=5) as response:
        payload = json.loads(response.read(65536))
    now = datetime.now(SEOUL).replace(minute=0, second=0, microsecond=0)
    hourly = payload["hourly"]
    row = hourly["time"].index(now.strftime("%Y-%m-%dT%H:%M"))
    values = {
        "hour": now.hour,
        "temperature": hourly["temperature_2m"][row],
        "humidity": hourly["relative_humidity_2m"][row],
        "rainfall": hourly["rain"][row] + hourly["showers"][row],
    }
    for key, value in values.items():
        low, high = LIMITS[key]
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"Open-Meteo returned an invalid {key}")
    return {"timestamp": now.isoformat(), "source": "Open-Meteo", "input": values}
