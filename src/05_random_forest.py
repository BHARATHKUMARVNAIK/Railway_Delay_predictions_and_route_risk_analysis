"""
Project 2 - Day 2: Random Forest Classifier

WHY Random Forest over XGBoost here (see explanation in chat): small,
imbalanced, multi-class dataset -- bagging tends to be more robust than
boosting when data is this limited, and needs far less tuning.

WHY class_weight="balanced": with only 51 "cancelled" rows out of 1,479,
an unweighted model would happily ignore that class entirely and still
score well on raw accuracy (as the logistic regression baseline just
showed). Balancing class weights forces the model to actually try on
minority classes, which matters more here than headline accuracy --
missing a genuine cancellation-prone station is a worse planning error
than missing a slight delay.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

df = pd.read_csv("/home/claude/vline-delay-prediction/data/processed/features.csv")
feature_cols = ["route_progress", "total_stations", "type_Humsafar", "type_Mail/Express",
                 "type_Rajdhani", "type_Superfast", "type_Tejas"]

train_trains = pd.read_csv("/home/claude/vline-delay-prediction/data/processed/train_trains.csv")["Train_Number"]
test_trains = pd.read_csv("/home/claude/vline-delay-prediction/data/processed/test_trains.csv")["Train_Number"]

train = df[df["Train_Number"].isin(train_trains)]
test = df[df["Train_Number"].isin(test_trains)]

X_train, y_train = train[feature_cols], train["delay_category"]
X_test, y_test = test[feature_cols], test["delay_category"]

# No scaling needed -- tree splits don't care about feature magnitude,
# unlike the logistic regression baseline
model = RandomForestClassifier(
    n_estimators=200, max_depth=6, min_samples_leaf=5,
    class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)
preds = model.predict(X_test)

acc = accuracy_score(y_test, preds)
f1_macro = f1_score(y_test, preds, average="macro")

print("=== Random Forest ===")
print(f"Accuracy: {acc:.3f}")
print(f"F1 (macro): {f1_macro:.3f}")
print("\n", classification_report(y_test, preds, zero_division=0))

print("Feature importances:")
for feat, imp in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feat}: {imp:.3f}")

# Confusion matrix
labels = sorted(y_test.unique())
cm = confusion_matrix(y_test, preds, labels=labels)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Random Forest — Confusion Matrix (held-out trains)")
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max()/2 else "black")
fig.tight_layout()
fig.savefig("/home/claude/vline-delay-prediction/images/04_confusion_matrix.png", dpi=150)
print("\nSaved images/04_confusion_matrix.png")

test_results = test[["Train_Number", "Station", "delay_category"]].copy()
test_results["prediction"] = preds
test_results["model"] = "random_forest"
test_results.to_csv("/home/claude/vline-delay-prediction/data/processed/preds_rf.csv", index=False)
