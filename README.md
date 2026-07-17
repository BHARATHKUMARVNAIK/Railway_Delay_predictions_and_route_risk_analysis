# Railway Delay Prediction & Operational Performance Analytics

## Day 1 — Data & EDA (July 14, 2026)

**Data source:** Real per-station delay statistics for 42 Indian Railways
express trains connecting Guwahati to Delhi/Mumbai/Chennai/Kolkata,
March 2023 - March 2024. github.com/ankitaanand28/DA323_IndianRailwayTrainDelayDatasets
(CC BY-NC-SA 4.0).

**Important scope note (stated upfront, same honesty principle as Project 1's
small-data caveat):** this dataset is aggregated per (train, station) over a
year — 1,479 rows, one per station along each train's route — not per
individual trip. We can honestly build a model that predicts **typical delay
severity at a given point in a train's journey**, not "will this specific
train be late tomorrow." A true per-trip UK dataset exists in principle but
the readily-available public version turned out to be synthetic/mock data,
not real records, so we chose to stay with genuinely real data on a
different (Indian Railways) network instead of using fake data labelled as
real.

**Key findings:**
- Delay accumulates strongly along the route: ~31 min average near origin,
  climbing to ~214 min near destination — a well-documented real rail
  phenomenon (early delays cascade as trains lose scheduled priority)
- `route_progress` (0=origin, 1=destination) is likely to be the single
  strongest predictive feature — analogous to `lag_12` in Project 1
- Delay severity mix varies substantially by train type: Tejas/Rajdhani
  (premium services) have the best on-time rates (~46-48%); Humsafar/Superfast
  trail (~16-20%)
- Tejas has an unusually high cancellation rate (~20%) despite otherwise good
  punctuality — flagged as a genuine anomaly, not smoothed over
- Delay distribution is right-skewed: most records under 100 min, long tail to 400+ min

**Files:**
- `data/raw/Train_List.csv`, `data/raw/Train_Route/*.csv` — raw data as downloaded
- `data/processed/delay_master.csv` — merged, cleaned dataset (1,479 rows)
- `src/01_load_and_merge.py`, `src/02_eda.py`
- `images/01_delay_vs_route_progress.png`, `02_delay_by_train_type.png`, `03_delay_distribution.png`

## Day 2 — Feature Engineering & Model Comparison (July 14, 2026)

**Target construction:** each station's dominant delay category (highest of
the four % columns) becomes a single classification label — `on_time`,
`slight_delay`, `significant_delay`, `cancelled`. This is a real
simplification of a distributional summary into one label, stated plainly:
the model predicts the *typical* outcome at a route position, not an
individual trip's fate.

**Train-level split (not row-level):** used `GroupShuffleSplit` on
`Train_Number` so entire trains (33 train / 9 test) are held out, preventing
the model from partly memorizing a specific train's route via correlated
consecutive stations.

**Models compared:**
| Model | Library | Accuracy | F1 (macro) |
|---|---|---|---|
| Logistic Regression | scikit-learn | 72.1% | 0.374 |
| **Random Forest** (class_weight="balanced") | scikit-learn | 55.5% | 0.368 |

**Chosen for dashboard: Random Forest.** Despite lower raw accuracy, its
class-balanced weighting gives real (if still weak) recall on the rare but
operationally costly `cancelled` and `slight_delay` classes, where logistic
regression scores near 0%. This is a judgment call prioritizing planning
relevance over headline accuracy, not a purely numeric win.

**Honest limitation:** both models perform poorly on minority classes
(macro F1 ~0.37 for both) — this reflects genuine data scarcity (only 51
cancelled records total, 6 in the test set), not a fixable modelling choice.
More data, not a fancier algorithm, is the real next step for production use.

**Feature importance (Random Forest):** route_progress (51%) and
total_stations (31%) dominate — train type contributes comparatively little,
confirming Day 1's route-position hypothesis.

**Files:** `src/03_feature_engineering.py`, `04_baseline_logistic.py`,
`05_random_forest.py`, `images/04_confusion_matrix.png`

## Day 3 — Dashboard (July 14, 2026)

**Final model:** Random Forest retrained on all 42 trains / 1,479 rows (the
train/test split's job — comparing models — was already done on Day 2).
Saved to `models/rf_final.joblib`.

**Dashboard design decision:** unlike Project 1 (a single number forecast
forward in time), this model predicts a *category per station*. So instead
of one forecast chart, the dashboard is a **Route Explorer** — pick a train,
see predicted delay-risk build up station by station along the journey — plus
a **Network Risk Overview** tab ranking trains and train-types by average
predicted significant-delay/cancellation risk. This answers the more useful
planning question: *where on this route does risk concentrate?*

**Dashboard:** Streamlit + Plotly (`dashboard/app.py`), consistent tooling
with Project 1. Run with:
```
pip install -r requirements.txt
streamlit run dashboard/app.py
```
Both the Streamlit process and the underlying prediction logic were tested
directly before being called done — not just assumed to work.

**Known limitation (stated plainly, same as Day 2):** macro F1 ~0.37, driven
by only 51 "cancelled" examples across 42 trains. Dashboard probabilities are
directional planning signals, not precise individual-trip forecasts — the
in-app caption says so explicitly.
