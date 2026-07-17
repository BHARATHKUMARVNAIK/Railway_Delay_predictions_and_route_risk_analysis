"""
Project 2 - Day 1: Data & EDA
Objective: understand how delay severity behaves along a train's route, and
across train types, before deciding on a model.

Data source: real per-station delay statistics for 42 express trains
connecting Guwahati to Delhi/Mumbai/Chennai/Kolkata, Mar 2023-Mar 2024.
(github.com/ankitaanand28/DA323_IndianRailwayTrainDelayDatasets, CC BY-NC-SA 4.0)

WHY this shape of data matters for our method choice later: this is NOT
one-row-per-individual-trip data (that would need weather/date/time per
journey). It's one-row-per-(train,station) AGGREGATED statistics over a
year. That changes what we can honestly claim: we can predict "which
delay category is most likely at this point in this train's journey",
not "will THIS train be late on THIS date". Being upfront about that
scope is the same honesty principle we used in Project 1's small-data
caveat.
"""
import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path("/home/claude/vline-delay-prediction/data/raw")
PROC_DIR = Path("/home/claude/vline-delay-prediction/data/processed")
IMG_DIR = Path("/home/claude/vline-delay-prediction/images")

# ---------- 1. Load train metadata ----------
train_list = pd.read_csv(RAW_DIR / "Train_List.csv")
train_list["Train_Number"] = train_list["Train_Number"].astype(str).str.zfill(5)

# ---------- 2. Load and stack all per-route station files ----------
route_files = sorted((RAW_DIR / "Train_Route").glob("*.csv"))
frames = []
for f in route_files:
    train_number = f.stem  # filename without .csv, e.g. "12507"
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    df["Train_Number"] = train_number
    df["station_order"] = range(1, len(df) + 1)          # position along the route
    df["total_stations"] = len(df)
    df["route_progress"] = df["station_order"] / df["total_stations"]  # 0 (origin) -> 1 (destination)
    frames.append(df)

routes = pd.concat(frames, ignore_index=True)

# ---------- 3. Merge with train metadata ----------
data = routes.merge(train_list, on="Train_Number", how="left")

# ---------- 4. Clean column names, check for missing merges ----------
data = data.rename(columns={
    "Average_Delay(min)": "avg_delay_min",
    "Right Time (0-15 min's)": "pct_right_time",
    "Slight Delay (15-60 min's)": "pct_slight_delay",
    "Significant Delay (>1 Hour)": "pct_significant_delay",
    "Cancelled/Unknown": "pct_cancelled",
})

print("Rows:", len(data))
print("Unmatched trains (no metadata found):", data["Train_Name"].isna().sum())
print("\nTrain types present:\n", data["Type"].value_counts())
print("\nMissing values:\n", data[["avg_delay_min","pct_right_time","pct_slight_delay",
                                     "pct_significant_delay","pct_cancelled"]].isna().sum())

data.to_csv(PROC_DIR / "delay_master.csv", index=False)
print(f"\nSaved merged dataset to {PROC_DIR/'delay_master.csv'}")
