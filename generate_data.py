"""
Generate a synthetic carsharing booking dataset.

The data is modelled on the structure of a real rural carsharing network
(15 stations, one car per station, private and business customers plus internal
service trips). Every value in the output is generated. No row corresponds to a
real booking.

Usage (from the project root):
    python generate_data.py

Output:
    data/processed/bookings_synthetic.csv       one row per booking
    data/synthetic/ground_truth_stations.csv    how each station was designed
                                                (for checking results later,
                                                 never use it as model input)

How it works
    1. Every station gets a profile: busy, normal, declining or new.
       The profile sets the weekly demand level and its trend over time.
    2. For every week we draw how many booking requests a station receives
       (Poisson with extra noise and a mild yearly season).
    3. Each request gets a weekday, a start hour, a duration, a customer type
       and a tariff.
    4. Requests are processed in time order. A station has one car, so a request
       that overlaps an existing booking is lost. This is what creates the
       capacity limit at busy stations.
    5. Some bookings are cancelled or expire, finished ones get trip details
       (delays, km, revenue).
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------

SEED = 42                       # fixed seed: every run gives the same data
START = pd.Timestamp("2025-02-17")   # a Monday
N_WEEKS = 75

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "processed" / "bookings_synthetic.csv"
TRUTH = ROOT / "data" / "synthetic" / "ground_truth_stations.csv"

rng = np.random.default_rng(SEED)

# Station profiles: how many stations of each kind, the weekly customer
# requests at the start (min, max) and the demand level at the end
# relative to the start (min, max).
PROFILES = {
    "busy":      {"count": 3, "start_rate": (22, 26), "end_factor": (1.15, 1.35)},
    "normal":    {"count": 8, "start_rate": (6, 11),  "end_factor": (0.90, 1.10)},
    "declining": {"count": 3, "start_rate": (8, 11),  "end_factor": (0.25, 0.40)},
    "new":       {"count": 1, "start_rate": (8, 8),   "end_factor": (1.00, 1.00)},
}
NEW_STATION_OPENS_WEEK = 46     # the new station starts late and ramps up

INTERNAL_TRIPS_PER_WEEK = 3.0   # service and host trips per station
SEASON_AMPLITUDE = 0.12         # +-12% yearly cycle, peak in mid July
NOISE_SHAPE = 8                 # lower = more week-to-week noise

# Relative booking frequency by weekday (Mon..Sun) and start hour (0..23)
WEEKDAY_WEIGHTS = [0.75, 0.85, 1.0, 1.0, 1.0, 1.0, 0.75]
HOUR_WEIGHTS = [0, 0, 0, 0, 0, 1, 3, 6, 9, 9, 11, 8, 6, 7, 7, 7, 6, 6, 4, 2, 1.5, 1, 1, 0.5]

# Customer mix and tariffs
CUSTOMER_TYPES = {"private": 0.88, "business": 0.12}
TARIFFS = {
    "private":  {"standard": 0.68, "transit_pass": 0.27, "student": 0.05},
    "business": {"business": 0.85, "municipal_business": 0.15},
}
INTERNAL_TYPES = {"host_municipality": 0.45, "vehicle_care": 0.35, "other": 0.20}
INTERNAL_TARIFF = {"host_municipality": "service", "vehicle_care": "service", "other": "eco"}

# Prices per hour, per km and booking fee (made-up but realistic values)
PRICE_PER_HOUR = {"standard": 4.0, "transit_pass": 3.0, "student": 2.5, "eco": 3.5,
                  "business": 4.5, "municipal_business": 3.0, "service": 0.0}
PRICE_PER_KM = 0.30
DAILY_TIME_CAP = 40.0           # time cost never exceeds 40 EUR per day
BOOKING_FEE = 2.5

# Status probabilities for customer bookings
CANCEL_RATE = 0.15
CANCEL_RATE_BUSY_EXTRA = 0.05   # busier stations see a few more cancellations
EXPIRE_RATE = 0.01

# Car swaps: six stations get a new car during the period,
# two of them wait a few weeks without a car.
N_SWAPS = 6
N_SWAPS_WITH_GAP = 2


# ----------------------------------------------------------------------------
# 1. Stations and cars
# ----------------------------------------------------------------------------

def choose(options: dict, size=None):
    """Random choice from a {value: probability} dict."""
    return rng.choice(list(options), size=size, p=list(options.values()))


def build_stations() -> pd.DataFrame:
    station_ids = [f"S{i:02d}" for i in range(1, 16)]
    rng.shuffle(station_ids)        # profiles are assigned to random station IDs

    rows = []
    for profile, cfg in PROFILES.items():
        for _ in range(cfg["count"]):
            rows.append({
                "station_id": station_ids.pop(),
                "profile": profile,
                "start_rate": round(rng.uniform(*cfg["start_rate"]), 2),
                "end_factor": round(rng.uniform(*cfg["end_factor"]), 2),
            })
    stations = pd.DataFrame(rows).sort_values("station_id").reset_index(drop=True)

    # Car swaps (never at the new station, it already starts late)
    stations["swap_week"] = pd.NA
    stations["gap_weeks"] = 0
    candidates = stations.index[stations["profile"] != "new"]
    swap_rows = rng.choice(candidates, size=N_SWAPS, replace=False)
    for i, row in enumerate(swap_rows):
        stations.loc[row, "swap_week"] = int(rng.integers(20, 60))
        if i < N_SWAPS_WITH_GAP:
            stations.loc[row, "gap_weeks"] = int(rng.integers(3, 7))

    # Vehicle IDs: 15 first cars + 6 replacement cars = 21, in random order
    vehicle_ids = [f"V{i:02d}" for i in range(1, 22)]
    rng.shuffle(vehicle_ids)
    stations["first_car"] = vehicle_ids[:15]
    stations["second_car"] = pd.NA
    stations.loc[swap_rows, "second_car"] = vehicle_ids[15:]
    return stations


def car_for_week(station: pd.Series, week: int):
    """Return the car at a station in a given week, or None if there is none."""
    if station["profile"] == "new" and week < NEW_STATION_OPENS_WEEK:
        return None
    if pd.isna(station["swap_week"]) or week < station["swap_week"]:
        return station["first_car"]
    if week < station["swap_week"] + station["gap_weeks"]:
        return None                 # old car gone, new car not there yet
    return station["second_car"]


# ----------------------------------------------------------------------------
# 2. Weekly demand
# ----------------------------------------------------------------------------

def weekly_rate(station: pd.Series, week: int) -> float:
    """Expected customer requests for one station in one week."""
    progress = week / (N_WEEKS - 1)            # 0 at the start, 1 at the end
    if station["profile"] == "new":
        weeks_open = week - NEW_STATION_OPENS_WEEK
        trend = 1 - np.exp(-weeks_open / 8)    # slow ramp-up after opening
    else:
        trend = 1 + (station["end_factor"] - 1) * progress

    week_start = START + pd.Timedelta(weeks=week)
    day_of_year = week_start.day_of_year
    season = 1 + SEASON_AMPLITUDE * np.sin(2 * np.pi * (day_of_year - 105) / 365)
    return station["start_rate"] * trend * season


def draw_count(rate: float) -> int:
    """Poisson count with extra noise (some weeks are randomly busier)."""
    noisy_rate = rate * rng.gamma(NOISE_SHAPE, 1 / NOISE_SHAPE)
    return int(rng.poisson(noisy_rate))


# ----------------------------------------------------------------------------
# 3. Single booking requests
# ----------------------------------------------------------------------------

def draw_start(week: int) -> pd.Timestamp:
    weekday = rng.choice(7, p=np.array(WEEKDAY_WEIGHTS) / sum(WEEKDAY_WEIGHTS))
    hour = rng.choice(24, p=np.array(HOUR_WEIGHTS) / sum(HOUR_WEIGHTS))
    return START + pd.Timedelta(weeks=week, days=int(weekday), hours=int(hour))


def draw_customer_duration() -> float:
    """Booked hours, in half-hour steps. Mostly a few hours, rarely several days."""
    if rng.random() < 0.03:
        hours = rng.uniform(24, 72)
    else:
        hours = rng.lognormal(mean=np.log(4), sigma=0.6)
    return max(0.5, round(hours * 2) / 2)


def draw_internal_duration(kind: str) -> float:
    if kind == "vehicle_care" and rng.random() < 0.05:
        hours = rng.uniform(24, 96)          # workshop visit
    else:
        hours = rng.lognormal(mean=np.log(1.5), sigma=0.5)
    return max(0.5, round(hours * 2) / 2)


def requests_for_station(station: pd.Series) -> list[dict]:
    requests = []
    for week in range(N_WEEKS):
        car = car_for_week(station, week)
        if car is None:
            continue

        for _ in range(draw_count(weekly_rate(station, week))):
            usage = choose(CUSTOMER_TYPES)
            requests.append({
                "station_id": station["station_id"], "vehicle_id": car,
                "usage_category": usage, "tariff_group": choose(TARIFFS[usage]),
                "booking_start": draw_start(week),
                "booked_hours": draw_customer_duration(),
            })

        for _ in range(rng.poisson(INTERNAL_TRIPS_PER_WEEK)):
            usage = choose(INTERNAL_TYPES)
            requests.append({
                "station_id": station["station_id"], "vehicle_id": car,
                "usage_category": usage, "tariff_group": INTERNAL_TARIFF[usage],
                "booking_start": draw_start(week),
                "booked_hours": draw_internal_duration(usage),
            })
    return requests


# ----------------------------------------------------------------------------
# 4. Capacity: one car can only serve one booking at a time
# ----------------------------------------------------------------------------

def apply_capacity(requests: list[dict], station_profile: str) -> list[dict]:
    """Keep requests that fit into the car's calendar, drop overlapping ones."""
    requests = sorted(requests, key=lambda r: r["booking_start"])
    accepted, car_free_from = [], pd.Timestamp.min

    cancel_rate = CANCEL_RATE + (CANCEL_RATE_BUSY_EXTRA if station_profile == "busy" else 0)
    for r in requests:
        r["booking_end"] = (r["booking_start"]
                            + pd.Timedelta(hours=r["booked_hours"])).ceil("h")
        if r["booking_start"] < car_free_from:
            continue                            # car already taken: request lost

        is_customer = r["usage_category"] in CUSTOMER_TYPES
        u = rng.random()
        if is_customer and u < cancel_rate:
            r["status"] = "cancelled"           # cancelled bookings free the car
        elif is_customer and u < cancel_rate + EXPIRE_RATE:
            r["status"] = "expired"
            car_free_from = r["booking_end"]
        else:
            r["status"] = "finished"
            car_free_from = r["booking_end"]
        accepted.append(r)
    return accepted


# ----------------------------------------------------------------------------
# 5. Trip details for finished, cancelled and expired bookings
# ----------------------------------------------------------------------------

def add_trip_details(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    finished = df["status"] == "finished"
    cancelled = df["status"] == "cancelled"

    # Trips usually start a few minutes early or late and end a bit early
    start_delay = rng.normal(-5, 12, n).round()
    trip_share = np.clip(rng.normal(0.85, 0.12, n), 0.3, 1.1)
    trip_hours = (df["booked_hours"] * trip_share).round(2)
    trip_end = (df["booking_start"] + pd.to_timedelta(start_delay, unit="min")
                + pd.to_timedelta(trip_hours, unit="h"))
    return_delay = ((trip_end - df["booking_end"]).dt.total_seconds() / 60).round()

    # About 12 km per trip hour on average, rounded to 5 km like the real data
    km = (trip_hours * rng.gamma(4, 3, n) / 5).round() * 5
    km = np.maximum(km, 5)

    df["trip_hours"] = trip_hours.where(finished)
    df["km"] = km.where(finished)
    df["start_delay_min"] = pd.Series(start_delay, index=df.index).where(finished)
    df["return_delay_min"] = return_delay.where(finished)

    lead = np.clip(rng.lognormal(np.log(20), 1.2, n), 0.1, 24 * 21).round(1)
    df["cancel_lead_hours"] = pd.Series(lead, index=df.index).where(cancelled)

    # Revenue: time cost (capped per day) + km cost + booking fee
    price = df["tariff_group"].map(PRICE_PER_HOUR)
    days = np.ceil(df["booked_hours"] / 24)
    time_cost = np.minimum(df["booked_hours"] * price, days * DAILY_TIME_CAP)
    is_paid = finished & (price > 0)
    gross = (time_cost + df["km"].fillna(0) * PRICE_PER_KM + BOOKING_FEE).where(is_paid, 0.0)

    # Some customers use a 10 EUR credit voucher
    credit = np.where(rng.random(n) < 0.08, 10.0, 0.0)
    df["revenue_gross"] = gross.round(2)
    df["revenue_net"] = np.maximum(gross - credit, 0).where(is_paid, 0.0).round(2)
    return df


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

COLUMNS = [
    "booking_id", "station_id", "vehicle_id", "status", "usage_category",
    "tariff_group", "is_customer_demand", "booking_start", "booking_end",
    "booked_hours", "trip_hours", "km", "start_delay_min", "return_delay_min",
    "cancel_lead_hours", "revenue_gross", "revenue_net",
]


def main() -> None:
    stations = build_stations()

    bookings = []
    for _, station in stations.iterrows():
        requests = requests_for_station(station)
        bookings += apply_capacity(requests, station["profile"])

    df = pd.DataFrame(bookings)
    df["is_customer_demand"] = df["usage_category"].isin(CUSTOMER_TYPES)
    df = add_trip_details(df)

    df = df.sort_values(["booking_start", "station_id"]).reset_index(drop=True)
    df["booking_id"] = [f"B{i:05d}" for i in range(1, len(df) + 1)]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    TRUTH.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(OUTPUT, index=False, date_format="%Y-%m-%d %H:%M")
    stations.to_csv(TRUTH, index=False)

    print(f"Wrote {len(df)} bookings to {OUTPUT}")
    print(f"Customer bookings: {df['is_customer_demand'].sum()}")
    print(f"Period: {df['booking_start'].min()} to {df['booking_start'].max()}")
    print(f"Station design saved to {TRUTH}")


if __name__ == "__main__":
    main()
