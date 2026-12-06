
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

df = pd.read_csv(DATA_DIR / "features.csv")

WINDOW_MS = 2000
STEP_MS = 500
MIN_FRAMES = 10

ANGLE_FEATURES = [
    "left_elbow_angle",
    "right_elbow_angle",
    "left_knee_angle",
    "right_knee_angle",
    "left_shoulder_angle",
    "right_shoulder_angle",
    "left_hip_angle",
    "right_hip_angle"
]

temporal_rows = []

# Process each recording separately
for recording_id, group in df.groupby("recording_id"):

    group = group.sort_values("timestamp")

    if group["label"].nunique() != 1:
        print("Skipping mixed-label recording:", recording_id)
        continue

    label = group["label"].iloc[0]

    start = group["timestamp"].min()
    end = group["timestamp"].max()

    for window_start in range(
        int(start),
        int(end - WINDOW_MS) + 1,
        STEP_MS
    ):

        window = group[
            (group["timestamp"] >= window_start)
            & (
                group["timestamp"]
                < window_start + WINDOW_MS
            )
        ]

        if len(window) < MIN_FRAMES:
            continue

        features = {
            "recording_id": recording_id,
            "timestamp": window_start,
            "label": label
        }

        timestamps = (
            window["timestamp"].to_numpy()
            / 1000.0
        )

        dt = np.diff(timestamps)

        for column in ANGLE_FEATURES:

            values = window[column].to_numpy(
                dtype=float
            )

            features[f"{column}_mean"] = np.mean(values)

            features[f"{column}_std"] = np.std(values)

            features[f"{column}_min"] = np.min(values)

            features[f"{column}_max"] = np.max(values)

            features[f"{column}_range"] = (
                np.max(values) - np.min(values)
            )

            valid = dt > 0

            velocity = (
                np.diff(values)[valid]
                / dt[valid]
            )

            features[f"{column}_velocity"] = (
                np.mean(np.abs(velocity))
                if len(velocity) else 0
            )

        temporal_rows.append(features)

# Create new dataset
temporal_df = pd.DataFrame(temporal_rows)

temporal_df = temporal_df.replace(
    [np.inf, -np.inf], np.nan
).dropna()

output = DATA_DIR / "temporal_features.csv"

temporal_df.to_csv(output, index=False)

print("\nTEMPORAL FEATURE ENGINEERING COMPLETE")

print("Original frames:", len(df))
print("Movement windows:", len(temporal_df))
print("ML features:", len(temporal_df.columns) - 3)

print("\nWindows per exercise:")
print(temporal_df["label"].value_counts())

print("\nRecordings per exercise:")
print(
    temporal_df.groupby("label")["recording_id"]
    .nunique()
)

print("\nSaved to:", output)
