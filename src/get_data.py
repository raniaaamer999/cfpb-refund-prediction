"""Download banking complaints from the CFPB Consumer Complaint Database API.

We pull one month at a time because the API returns every complaint that
matches a query as one CSV file, and smaller requests are less likely to fail.
Each request is a base url plus a params dictionary passed to requests.get.
"""

import io
import os
import time

import pandas as pd
import requests

API_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"

# Banking products only. "Credit card or prepaid card" is the older name CFPB used before splitting the two.
PRODUCTS = ["Checking or savings account", "Credit card", "Credit card or prepaid card", "Money transfer, virtual currency, or money service", "Prepaid card"]

RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "cfpb_banking_complaints_2020_2025.csv")


def month_ranges(first_year, last_year):
    # list of (first day, last day) strings for every month in the window
    months = []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            last_day = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
            months.append((f"{year}-{month:02d}-01", last_day.strftime("%Y-%m-%d")))
    return months


def get_month(start, end, retries=5):
    # one API call for one month; the API sends a 429 code when we ask too fast, so we wait and retry
    params = {"format": "csv", "no_aggs": "true", "product": PRODUCTS, "date_received_min": start, "date_received_max": end}
    for attempt in range(retries):
        r = requests.get(API_URL, params=params, timeout=120)
        if r.status_code == 200:
            return pd.read_csv(io.StringIO(r.text), dtype=str)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"API kept failing for {start} (last status {r.status_code})")


def download_complaints(first_year=2020, last_year=2025, path=RAW_PATH):
    # skip the download if we already saved the file once
    if os.path.exists(path):
        print("Using saved file:", path)
        return pd.read_csv(path, dtype=str)

    frames = []
    for start, end in month_ranges(first_year, last_year):
        frames.append(get_month(start, end))
        print(start, "rows so far:", sum(len(f) for f in frames))
        time.sleep(2)

    # a complaint can sit on a month boundary, so we drop repeated complaint IDs
    complaints = pd.concat(frames, ignore_index=True).drop_duplicates("Complaint ID")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    complaints.to_csv(path, index=False)
    return complaints


if __name__ == "__main__":
    data = download_complaints()
    print(data.shape)
