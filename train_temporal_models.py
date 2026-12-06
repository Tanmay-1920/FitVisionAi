
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)


# ---------- LOAD DATA ----------

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(
    DATA_DIR / "temporal_features.csv"
)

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

labels = sorted(y.unique())

print("Movement windows:", len(df))
print("ML features:", len(feature_columns))
print("Recordings:", groups.nunique())


# ---------- DEFINE MODELS ----------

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
    ),

    "Tuned Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=2,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42
        ))
    ])
}


# ---------- REUSE ORIGINAL RECORDING FOLDS ----------

original_df = pd.read_csv(
    DATA_DIR / "features.csv"
)

original_X = original_df.drop(
    columns=metadata
)

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = []

for _, original_test_idx in cv.split(
    original_X,
    original_df["label"],
    original_df["recording_id"]
):

    test_groups = set(
        original_df.iloc[original_test_idx]
        ["recording_id"]
    )

    test_mask = groups.isin(test_groups)

    train_idx = np.flatnonzero(~test_mask)
    test_idx = np.flatnonzero(test_mask)

    assert set(groups.iloc[train_idx]).isdisjoint(
        set(groups.iloc[test_idx])
    )

    folds.append((train_idx, test_idx))


# ---------- TRAIN AND EVALUATE ----------

results = []
all_predictions = {}

for name, model in models.items():

    print("\n" + "=" * 45)
    print("MODEL:", name)
    print("=" * 45)

    accuracies = []
    f1_scores = []

    oof_predictions = np.empty(
        len(df), dtype=object
    )

    for fold, (train_idx, test_idx) in enumerate(
        folds, start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        fold_model = clone(model)

        fold_model.fit(X_train, y_train)

        predictions = fold_model.predict(X_test)

        oof_predictions[test_idx] = predictions

        accuracy = accuracy_score(
            y_test, predictions
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        )

        accuracies.append(accuracy)
        f1_scores.append(macro_f1)

        print(
            f"Fold {fold}: "
            f"Accuracy = {accuracy * 100:.2f}% | "
            f"F1 = {macro_f1:.4f}"
        )

    results.append({
        "Model": name,
        "Mean Accuracy": np.mean(accuracies),
        "Accuracy Std": np.std(accuracies),
        "Macro F1": np.mean(f1_scores)
    })

    all_predictions[name] = oof_predictions

    print("\nMean accuracy:",
          round(np.mean(accuracies) * 100, 2), "%")

    print("Mean macro F1:",
          round(np.mean(f1_scores), 4))


# ---------- MODEL COMPARISON ----------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Macro F1",
    ascending=False
)

print("\n========== FINAL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    MODEL_DIR / "temporal_model_results.csv",
    index=False
)


# ---------- SELECT BEST CANDIDATE ----------

best_name = results_df.iloc[0]["Model"]

print("\nBEST CANDIDATE:", best_name)

predictions = all_predictions[best_name]

print("\nCROSS-VALIDATION CLASSIFICATION REPORT")

print(
    classification_report(
        y,
        predictions,
        labels=labels,
        zero_division=0
    )
)


# ---------- SAVE CONFUSION MATRIX ----------

ConfusionMatrixDisplay.from_predictions(
    y,
    predictions,
    labels=labels,
    cmap="Blues",
    values_format="d"
)

plt.title(
    f"{best_name} - Temporal Classification"
)

plt.tight_layout()

plt.savefig(
    MODEL_DIR / "temporal_confusion.png",
    dpi=150
)

plt.close()


# ---------- TRAIN FINAL PROTOTYPE ----------

best_model = clone(models[best_name])

best_model.fit(X, y)

joblib.dump(
    {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_columns,
        "classes": labels,
        "window_ms": 2000,
        "step_ms": 500,
        "min_frames": 10
    },
    MODEL_DIR / "temporal_classifier.joblib"
)

print("\nModel saved successfully!")
print("Training complete.")
