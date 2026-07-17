"""
Project 2 - Day 3: Final model training
Same principle as Project 1 Day 3 -- the train/test split's only job was to
compare Logistic Regression vs Random Forest fairly. That's decided now, so
we retrain Random Forest on ALL 42 trains before deploying it.
"""
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("/home/claude/vline-delay-prediction/data/processed/features.csv")
feature_cols = ["route_progress", "total_stations", "type_Humsafar", "type_Mail/Express",
                 "type_Rajdhani", "type_Superfast", "type_Tejas"]

X, y = df[feature_cols], df["delay_category"]

final_model = RandomForestClassifier(
    n_estimators=200, max_depth=6, min_samples_leaf=5,
    class_weight="balanced", random_state=42
)
final_model.fit(X, y)

joblib.dump(final_model, "/home/claude/vline-delay-prediction/models/rf_final.joblib")
joblib.dump(feature_cols, "/home/claude/vline-delay-prediction/models/feature_cols.joblib")
print(f"Trained final Random Forest on {len(df)} rows across {df['Train_Number'].nunique()} trains")
print("Saved to models/rf_final.joblib")
