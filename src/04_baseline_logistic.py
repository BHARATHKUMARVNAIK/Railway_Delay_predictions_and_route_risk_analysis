"""
Project 2 - Day 2: Train/test split by TRAIN (not by row) + Logistic Regression baseline

WHY scikit-learn's GroupShuffleSplit: it's built exactly for this situation --
splitting by a group identifier (Train_Number) so all rows from the same
group land entirely in train OR test, never both. Using a plain
train_test_split here would silently leak information across the split.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

df = pd.read_csv("/home/claude/vline-delay-prediction/data/processed/features.csv")
feature_cols = ["route_progress", "total_stations", "type_Humsafar", "type_Mail/Express",
                 "type_Rajdhani", "type_Superfast", "type_Tejas"]

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(df, groups=df["Train_Number"]))
train, test = df.iloc[train_idx], df.iloc[test_idx]

print(f"Train: {len(train)} rows from {train['Train_Number'].nunique()} trains")
print(f"Test:  {len(test)} rows from {test['Train_Number'].nunique()} trains (unseen during training)")

X_train, y_train = train[feature_cols], train["delay_category"]
X_test, y_test = test[feature_cols], test["delay_category"]

# Logistic regression benefits from scaled features (route_progress and
# total_stations are on very different numeric scales) -- tree models later
# don't need this, which is itself worth knowing: scaling matters for
# distance/gradient-based models, not for split-based tree models.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)  # multinomial is the default behavior in current sklearn
model.fit(X_train_scaled, y_train)
preds = model.predict(X_test_scaled)

acc = accuracy_score(y_test, preds)
f1_macro = f1_score(y_test, preds, average="macro")

print(f"\n=== Logistic Regression Baseline ===")
print(f"Accuracy: {acc:.3f}")
print(f"F1 (macro): {f1_macro:.3f}")
print("\n", classification_report(y_test, preds, zero_division=0))

test_results = test[["Train_Number", "Station", "delay_category"]].copy()
test_results["prediction"] = preds
test_results["model"] = "logistic_regression"
test_results.to_csv("/home/claude/vline-delay-prediction/data/processed/preds_logistic.csv", index=False)

# Save the split indices so every model downstream uses the IDENTICAL split
train[["Train_Number"]].drop_duplicates().to_csv(
    "/home/claude/vline-delay-prediction/data/processed/train_trains.csv", index=False)
test[["Train_Number"]].drop_duplicates().to_csv(
    "/home/claude/vline-delay-prediction/data/processed/test_trains.csv", index=False)
