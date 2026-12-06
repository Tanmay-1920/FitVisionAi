
import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score


# Load complete engineered dataset
df = pd.read_csv("data/features.csv")

metadata = ["recording_id", "timestamp", "label"]

feature_columns = [
    c for c in df.columns
    if c not in metadata
]

X = df[feature_columns]
y = df["label"]
groups = df["recording_id"]


# Five-fold group-based validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# Evaluate models
for name, model in models.items():

    accuracy_scores = []
    f1_scores = []

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        macro_f1 = f1_score(
            y_test, predictions,
            average="macro"
        )

        accuracy_scores.append(accuracy)
        f1_scores.append(macro_f1)

        print(
            f"Fold {fold}: "
            f"Accuracy = {accuracy * 100:.2f}% | "
            f"Macro F1 = {macro_f1:.4f}"
        )

    print("\nAVERAGE RESULTS")

    print(
        "Mean accuracy:",
        round(np.mean(accuracy_scores) * 100, 2),
        "%"
    )

    print(
        "Accuracy standard deviation:",
        round(np.std(accuracy_scores) * 100, 2),
        "%"
    )

    print(
        "Mean macro F1:",
        round(np.mean(f1_scores), 4)
    )

print("\nCROSS-VALIDATION COMPLETE")
