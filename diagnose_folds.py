
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# Load complete dataset
df = pd.read_csv("data/features.csv")

metadata = [
    "recording_id",
    "timestamp",
    "label"
]

feature_columns = [
    c for c in df.columns
    if c not in metadata
]

X = df[feature_columns]
y = df["label"]
groups = df["recording_id"]

# Same cross-validation setup
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\n========== FOLD DIAGNOSTICS ==========")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Identify held-out recordings
    test_groups = sorted(
        groups.iloc[test_idx].unique()
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print("\n" + "=" * 40)
    print("FOLD:", fold)

    print("\nHeld-out recording IDs:")
    for recording in test_groups:
        print(recording)

    print("\nClass distribution:")
    print(y_test.value_counts())

    print("\nAccuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

print("\n========== DIAGNOSTICS COMPLETE ==========")
