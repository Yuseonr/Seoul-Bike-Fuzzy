"""Load the original hourly dataset and summarize filtered observations."""

from pathlib import Path

import pandas as pd

COLUMNS = {
    "Date": "date",
    "Hour": "hour",
    "Rented Bike Count": "actual",
    "Temperature(°C)": "temperature",
    "Humidity(%)": "humidity",
    "Rainfall(mm)": "rainfall",
    "Snowfall (cm)": "snowfall",
    "Wind speed (m/s)": "wind",
    "Solar Radiation (MJ/m2)": "solar",
    "Visibility (10m)": "visibility",
    "Dew point temperature(°C)": "dew_point",
    "Seasons": "season",
    "Holiday": "holiday",
    "Functioning Day": "operating",
}
SEASONS = {"Winter": "Dingin", "Spring": "Semi", "Summer": "Panas", "Autumn": "Gugur"}
SUBSETS = {"train": "Latih", "validation": "Validasi", "test": "Uji"}


def load_history(path: Path) -> pd.DataFrame:
    rows = pd.read_csv(path, encoding="cp1252", usecols=list(COLUMNS)).rename(columns=COLUMNS)
    rows["date"] = pd.to_datetime(rows["date"], format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    rows["timestamp"] = rows["date"] + "T" + rows["hour"].astype(str).str.zfill(2) + ":00:00+09:00"
    if len(rows) != 8760 or rows["timestamp"].duplicated().any() or rows.isna().any().any():
        raise ValueError("Dataset Seoul harus berisi 8.760 observasi unik dan lengkap.")
    rows["season"] = rows["season"].map(SEASONS)
    rows["holiday"] = rows["holiday"] == "Holiday"
    rows["operating"] = rows["operating"] == "Yes"
    rows["subset"] = "test"
    rows.loc[rows["date"] < "2018-10-09", "subset"] = "validation"
    rows.loc[rows["date"] < "2018-08-15", "subset"] = "train"
    return rows.sort_values("timestamp").reset_index(drop=True)


def summarize_history(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {
            "total": 0,
            "rentals": 0,
            "average": None,
            "rain_hours": 0,
            "peak": None,
            "by_hour": [],
            "by_month": [],
        }
    by_hour = rows.groupby("hour", as_index=False).agg(
        n=("actual", "size"), average=("actual", "mean")
    )
    by_month = rows.groupby(rows["date"].str.slice(0, 7)).agg(
        n=("actual", "size"),
        rentals=("actual", "sum"),
        average=("actual", "mean"),
    )
    return {
        "total": len(rows),
        "rentals": int(rows["actual"].sum()),
        "average": float(rows["actual"].mean()),
        "rain_hours": int((rows["rainfall"] > 0).sum()),
        "peak": rows.loc[rows["actual"].idxmax(), ["actual", "timestamp"]].to_dict(),
        "by_hour": by_hour.to_dict("records"),
        "by_month": by_month.rename_axis("month").reset_index().to_dict("records"),
    }
