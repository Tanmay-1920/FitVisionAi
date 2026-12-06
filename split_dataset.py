
import pandas as pd
import numpy as np
from pathlib import Path

# Load engineered dataset
DATA_DIR = Path("data")

df = pd.read_csv(DATA_DIR / "features.csv")

print("Original dataset:", df.shape)

# Set reproducible random seed
rng = np.random.default_rng(42)

train_parts = []
test_parts = []

# Split recordings independently within each class
for label in sorted(df["label"].unique()):

    class_df = df[df["label"] == label]

    recording_ids = sorted(
        class_df["recording_id"].unique()
    )

    if len(recording_ids) < 2:
        raise ValueError(
            f"Not enough recordings for {label}"
        )

    shuffled_ids = rng.permutation(recording_ids)

    # One complete recording for testing
    test_ids = shuffled_ids[:1]

    # Remaining recordings for training
    train_ids = shuffled_ids[1:]

    train_parts.append(
        class_df[
            class_df["recording_id"].isin(train_ids)
        ]
    )

    test_parts.append(
        class_df[
            class_df["recording_id"].isin(test_ids)
        ]
    )

# Combine datasets
train_df = pd.concat(
    train_parts, ignore_index=True
)

test_df = pd.concat(
    test_parts, ignore_index=True
)

# Verify there is no recording overlap
train_groups = set(train_df["recording_id"])
test_groups = set(test_df["recording_id"])

assert train_groups.isdisjoint(test_groups)

# Check class coverage
assert set(train_df["label"]) == set(df["label"])
assert set(test_df["label"]) == set(df["label"])

# Check for invalid feature values
metadata = [
    "recording_id",
    "timestamp",
    "label"
]

feature_columns = [
    c for c in df.columns
    if c not in metadata
]

assert train_df[feature_columns].notna().all().all()
assert test_df[feature_columns].notna().all().all()

# Save datasets
train_df.to_csv(
    DATA_DIR / "train.csv",
    index=False
)

test_df.to_csv(
    DATA_DIR / "test.csv",
    index=False
)

# Display results
print("\n========== SPLIT RESULTS ==========")

print("\nTraining samples:", len(train_df))
print("Testing samples:", len(test_df))

print("\nTraining recordings:", len(train_groups))
print("Testing recordings:", len(test_groups))

print("\nTraining class distribution:")
print(train_df["label"].value_counts())

print("\nTesting class distribution:")
print(test_df["label"].value_counts())

print("\nRecording overlap:", len(
    train_groups.intersection(test_groups)
))

print("\nDataset splitting completed!")
