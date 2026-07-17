"""
Project 2 - Day 2: Feature Engineering
"""
import pandas as pd
import numpy as np

df = pd.read_csv("/home/claude/vline-delay-prediction/data/processed/delay_master.csv")

# ---------- Target: dominant delay category per station ----------
pct_cols = ["pct_right_time", "pct_slight_delay", "pct_significant_delay", "pct_cancelled"]
label_map = {"pct_right_time": "on_time", "pct_slight_delay": "slight_delay",
             "pct_significant_delay": "significant_delay", "pct_cancelled": "cancelled"}
df["delay_category"] = df[pct_cols].idxmax(axis=1).map(label_map)

# ---------- Features ----------
df["station_order_norm"] = df["station_order"] / df["total_stations"]  # same as route_progress, kept explicit
type_dummies = pd.get_dummies(df["Type"], prefix="type")
df = pd.concat([df, type_dummies], axis=1)

feature_cols = ["route_progress", "total_stations"] + list(type_dummies.columns)

print("Class balance:")
print(df["delay_category"].value_counts())
print(f"\nFeatures used ({len(feature_cols)}):", feature_cols)

df.to_csv("/home/claude/vline-delay-prediction/data/processed/features.csv", index=False)
print("\nSaved data/processed/features.csv")
