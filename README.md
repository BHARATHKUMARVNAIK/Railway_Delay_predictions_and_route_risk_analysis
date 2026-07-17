
# Railway Delay Prediction & Route Risk Analytics

A delay-risk classification system for express rail services, built on real per-station operational data. Predicts the typical delay-severity category at any point along a train's route and surfaces network-wide risk patterns through an interactive dashboard.

**Live artifact:** Streamlit dashboard (`dashboard/app.py`) · **Best model:** Random Forest (class-balanced)

---

## Business Problem

Rail operators need to understand *where* and *why* delays concentrate across a network — not just whether a single service is late — to prioritise infrastructure investment, timetable padding, and operational interventions. This project analyses real route-level delay data to identify structural delay patterns and predict delay-risk by route position and service type.

## Objectives

- Identify structural drivers of delay severity (route position, train type) through evidence-based EDA
- Build a classification model predicting delay-severity risk, evaluated honestly against a genuinely small, imbalanced dataset
- Avoid data leakage between training and evaluation by respecting the grouped structure of the data
- Deliver a route-risk exploration tool usable in an operational planning context

## Dataset

**Source:** [Indian Railways Train Delay Dataset](https://github.com/ankitaanand28/DA323_IndianRailwayTrainDelayDatasets) (CC BY-NC-SA 4.0)

- Real per-station delay statistics for 42 express trains connecting Guwahati to Delhi, Mumbai, Chennai, and Kolkata
- March 2023 – March 2024, 1,479 station-level records
- Each record reports the historical percentage breakdown of arrival outcomes (on-time, slight delay, significant delay, cancelled) at a given station for a given train

**Scope note:** this is aggregated data — one row per (train, station) — not individual-trip records. The resulting model predicts the *typical* delay outcome at a given point in a journey, not an individual service's fate on a specific date. This distinction is intentional and stated plainly rather than implied away, since a per-trip UK rail dataset that appeared readily available turned out to be synthetic/mock data rather than real records.

## Project Architecture

```
Raw Route Data (42 files) → Merge with Train Metadata → EDA
    → Feature Engineering → Grouped Train/Test Split → Model Comparison
    → Final Model Selection → Streamlit Dashboard
```

```
vline-delay-prediction/
├── data/
│   ├── raw/                  # Source data as downloaded (per-train route CSVs + metadata)
│   └── processed/            # Merged dataset, model-ready features, predictions
├── src/                      # Numbered, sequential pipeline scripts
├── models/                   # Serialized final model (joblib)
├── images/                   # EDA and evaluation charts
├── dashboard/                # Streamlit application
└── requirements.txt
```

## Exploratory Data Analysis

| Finding | Implication |
|---|---|
| Delay accumulates strongly along the route — average delay grows from ~31 min near origin to ~214 min near destination, nearly monotonically | Route position is likely the single strongest predictive feature; reflects a well-documented real phenomenon where early delays cascade as trains lose scheduled priority |
| Delay severity mix varies substantially by train type — premium services (Tejas, Rajdhani) have the best on-time rates (~46–48%); Humsafar/Superfast trail (~16–20%) | Train type/priority class is a meaningful secondary feature |
| Tejas shows an unusually high cancellation rate (~20%) despite otherwise strong punctuality | A genuine anomaly, flagged rather than smoothed over |
| Delay distribution is right-skewed, with most records under 100 minutes and a long tail past 400 | Consistent with the accumulation pattern — the tail is driven by stations near journey's end |

*See `images/01_delay_vs_route_progress.png`, `02_delay_by_train_type.png`, `03_delay_distribution.png`*

## Feature Engineering

**Target construction:** each station's *dominant* historical outcome (highest of the four percentage columns) becomes a single classification label — `on_time`, `slight_delay`, `significant_delay`, `cancelled`. This is an explicit simplification of a distributional summary into one label, made transparently rather than left implicit.

| Feature | Description |
|---|---|
| `route_progress` | Normalised position along the route (0 = origin, 1 = destination) |
| `total_stations` | Total stops on the route |
| `type_*` | One-hot encoded train category (Mail/Express, Superfast, Rajdhani, Humsafar, Tejas) |

**Train-level (grouped) split:** train/test data was split by `Train_Number` using `GroupShuffleSplit`, so all stations belonging to a given train fall entirely in one set. A row-level random split would let the model partly memorise a specific train's route via correlated consecutive stations — since delay clearly accumulates along a route, that would silently leak information and overstate accuracy.

## Model Comparison

Evaluated on a held-out set of 9 unseen trains (409 rows), never used in training:

| Model | Accuracy | F1 (macro) | Notes |
|---|---|---|---|
| Logistic Regression | 72.1% | 0.374 | High accuracy driven almost entirely by the majority class; near-zero recall on `cancelled` (0%) and `slight_delay` (2%) |
| **Random Forest** (class-balanced) | 55.5% | 0.368 | Lower raw accuracy, but meaningfully better minority-class recall (`cancelled`: 17%, `slight_delay`: 23%) |

**Model selection:** Random Forest was chosen for deployment despite its lower accuracy. In a rail-planning context, failing to flag a cancellation-prone station is a more costly error than the raw accuracy figure implies — this was a deliberate judgement call prioritising operational relevance over the headline metric, not a default to whichever score looked better.

**Honest limitation:** both models perform weakly on minority classes (macro F1 ≈ 0.37 for both). This reflects genuine data scarcity — only 51 `cancelled` records exist in the full dataset, 6 in the test set — rather than a fixable modelling choice. More data, not a different algorithm, is the highest-value next step.

**Feature importance (Random Forest):** `route_progress` (51%) and `total_stations` (31%) dominate; train type contributes comparatively little — directly confirming the EDA's route-position hypothesis.

## Dashboard

Built with **Streamlit** and **Plotly**, consistent tooling with the companion demand-forecasting project.

**Route Explorer tab:** select any train and see predicted delay-risk probabilities build up station by station along its journey.

**Network Risk Overview tab:** ranks trains and train types by average predicted significant-delay and cancellation risk across the network.

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Results

- Identified and quantified a genuine operational pattern (route-position delay accumulation) directly useful for infrastructure and timetable-padding decisions
- Built and honestly evaluated two classification approaches under real data constraints, selecting the deployed model on operational relevance rather than headline accuracy alone
- Delivered a route-level and network-level risk exploration tool

## Limitations & Future Improvements

- **Minority class performance:** `cancelled` and `slight_delay` recall remain weak in both models due to limited examples (51 and 237 records respectively, out of 1,479). More historical data, particularly more cancellation events, is the clearest path to improvement.
- **Aggregated, not per-trip, data:** predictions describe typical route-position risk, not individual-service outcomes on a specific date. A genuine per-trip dataset (with weather, specific date/time, and real-time operational context) would enable a materially more precise model.
- **Next steps:** source a real per-trip delay dataset to build a true individual-journey classifier; incorporate weather and calendar features; extend the network-risk view with time-of-day/seasonal breakdowns if richer data becomes available.

## Tech Stack

`Python` · `Pandas` · `NumPy` · `scikit-learn` (Logistic Regression, Random Forest, GroupShuffleSplit) · `Streamlit` · `Plotly` · `joblib`

---

*Data source: [DA323 Indian Railway Train Delay Datasets](https://github.com/ankitaanand28/DA323_IndianRailwayTrainDelayDatasets), used under CC BY-NC-SA 4.0.*