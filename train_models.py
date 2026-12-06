
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

import matplotlib.pyplot as plt


# ---------- LOAD DATA ----------

DATA_DIR = Path("data")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))


# ---------- PREPARE FEATURES ----------

metadata = [
    "recording_id",
    "timestamp",
    "label"
]

feature_columns = [
    col for col in train_df.columns
    if col not in metadata
]

X_train = train_df[feature_columns]
y_train = train_df["label"]

X_test = test_df[feature_columns]
y_test = test_df["label"]

print("\nNumber of ML features:", len(feature_columns))
print("Exercise categories:", sorted(y_train.unique()))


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
    )
}


# ---------- TRAIN AND EVALUATE ----------

results = {}

labels = sorted(y_train.unique())

for name, model in models.items():

    print("\n" + "=" * 45)
    print("TRAINING:", name)
    print("=" * 45)

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Calculate metrics
    train_predictions = model.predict(X_train)

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    test_accuracy = accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    results[name] = {
        "model": model,
        "accuracy": test_accuracy,
        "macro_f1": macro_f1
    }

    print("\nTraining accuracy:",
          round(train_accuracy * 100, 2), "%")

    print("Testing accuracy:",
          round(test_accuracy * 100, 2), "%")

    print("Macro F1 score:",
          round(macro_f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            zero_division=0
        )
    )

    # Save model
    model_name = name.lower().replace(" ", "_")

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "classes": labels
        },
        MODEL_DIR / f"{model_name}.joblib"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / f"{model_name}_confusion.png"
    )

    plt.show()
    plt.close()


# ---------- FEATURE IMPORTANCE ----------

forest = results["Random Forest"]["model"]

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": forest.feature_importances_
})

importance = importance.sort_values(
    "Importance", ascending=False
)

print("\nTOP 10 IMPORTANT FEATURES")
print(importance.head(10).to_string(index=False))


# ---------- FINAL COMPARISON ----------

print("\n" + "=" * 45)
print("MODEL COMPARISON")
print("=" * 45)

for name, result in results.items():

    print(
        name,
        "| Accuracy:",
        round(result["accuracy"] * 100, 2),
        "%",
        "| Macro F1:",
        round(result["macro_f1"], 4)
    )

print("\nBoth models have been saved in the models folder.")
