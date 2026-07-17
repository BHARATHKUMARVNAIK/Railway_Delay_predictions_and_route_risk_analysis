"""
Project 2 - Day 1: EDA
Method: same philosophy as Project 1 Day 1 -- look before modelling.
Here the central question isn't seasonality (no dates at this granularity),
it's: what predicts delay severity at a station? Route progress? Train type?
"""
import pandas as pd
import matplotlib.pyplot as plt

PROC = "/home/claude/vline-delay-prediction/data/processed/delay_master.csv"
IMG = "/home/claude/vline-delay-prediction/images"

df = pd.read_csv(PROC)

# ---------- 1. Does delay accumulate along the route? ----------
# Bin route_progress into deciles and look at average delay per bin
df["progress_decile"] = pd.cut(df["route_progress"], bins=10, labels=False)
progress_delay = df.groupby("progress_decile")["avg_delay_min"].mean()

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(progress_delay.index, progress_delay.values, marker="o", color="#1f5c8b", linewidth=2)
ax.set_xlabel("Route progress (0 = origin, 9 = near destination)")
ax.set_ylabel("Average delay (minutes)")
ax.set_title("Does Delay Accumulate Along the Route?")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{IMG}/01_delay_vs_route_progress.png", dpi=150)
plt.close(fig)

# ---------- 2. Delay severity mix by train type ----------
type_summary = df.groupby("Type")[["pct_right_time","pct_slight_delay",
                                     "pct_significant_delay","pct_cancelled"]].mean()
type_summary = type_summary.sort_values("pct_right_time", ascending=False)

fig, ax = plt.subplots(figsize=(10, 5.5))
type_summary.plot(kind="bar", stacked=True, ax=ax,
                   color=["#2a9d5c", "#e9c46a", "#e07b39", "#a83232"])
ax.set_ylabel("% of arrivals")
ax.set_title("Delay Severity Mix by Train Type")
ax.legend(["On time (0-15m)", "Slight (15-60m)", "Significant (>1hr)", "Cancelled/Unknown"],
          bbox_to_anchor=(1.02, 1), loc="upper left")
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout()
fig.savefig(f"{IMG}/02_delay_by_train_type.png", dpi=150)
plt.close(fig)

# ---------- 3. Distribution of average delay ----------
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(df["avg_delay_min"], bins=30, color="#1f5c8b", edgecolor="white")
ax.set_xlabel("Average delay at station (minutes)")
ax.set_ylabel("Number of station records")
ax.set_title("Distribution of Average Delay Across All Station Records")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(f"{IMG}/03_delay_distribution.png", dpi=150)
plt.close(fig)

print("Route progress vs avg delay (minutes):")
print(progress_delay.round(1))
print("\nDelay severity mix by train type (%):")
print(type_summary.round(1))
print(f"\nOverall avg delay: {df['avg_delay_min'].mean():.1f} min, median: {df['avg_delay_min'].median():.1f} min")
print("Saved 3 charts to images/")
