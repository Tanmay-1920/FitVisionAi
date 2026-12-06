
import pandas as pd
import numpy as np
from pathlib import Path

# ---------- LOAD DATA ----------

DATA_DIR = Path("data")

df = pd.read_csv(
    DATA_DIR / "exercise_data.csv"
)

print("Original dataset:", df.shape)


# ---------- JOINT COORDINATES ----------

def get_point(row, joint):

    return np.array([
        row[f"joint_{joint}_x"],
        row[f"joint_{joint}_y"],
        row[f"joint_{joint}_z"]
    ], dtype=float)


# ---------- ANGLE CALCULATION ----------

def calculate_angle(a, b, c):

    v1 = a - b
    v2 = c - b

    denominator = (
        np.linalg.norm(v1)
        * np.linalg.norm(v2)
    )

    if denominator < 1e-8:
        return np.nan

    cosine = np.dot(v1, v2) / denominator
    cosine = np.clip(cosine, -1, 1)

    return np.degrees(np.arccos(cosine))


# ---------- FEATURE EXTRACTION ----------

def extract_features(row):

    features = {}

    # Read all 12 landmarks
    joints = {}

    for joint in [
        11, 12, 13, 14, 15, 16,
        23, 24, 25, 26, 27, 28
    ]:

        joints[joint] = get_point(row, joint)

        features[f"joint_{joint}_visibility"] = (
            row[f"joint_{joint}_visibility"]
        )

    # Normalize coordinates relative to body
    hip_center = (
        joints[23] + joints[24]
    ) / 2

    shoulder_center = (
        joints[11] + joints[12]
    ) / 2

    torso_length = np.linalg.norm(
        shoulder_center - hip_center
    )

    if torso_length < 1e-6:
        torso_length = 1e-6

    for joint, point in joints.items():

        normalized = (
            point - hip_center
        ) / torso_length

        features[f"joint_{joint}_nx"] = normalized[0]
        features[f"joint_{joint}_ny"] = normalized[1]
        features[f"joint_{joint}_nz"] = normalized[2]

    # Elbow angles
    features["left_elbow_angle"] = calculate_angle(
        joints[11], joints[13], joints[15]
    )

    features["right_elbow_angle"] = calculate_angle(
        joints[12], joints[14], joints[16]
    )

    # Knee angles
    features["left_knee_angle"] = calculate_angle(
        joints[23], joints[25], joints[27]
    )

    features["right_knee_angle"] = calculate_angle(
        joints[24], joints[26], joints[28]
    )

    # Shoulder angles
    features["left_shoulder_angle"] = calculate_angle(
        joints[13], joints[11], joints[23]
    )

    features["right_shoulder_angle"] = calculate_angle(
        joints[14], joints[12], joints[24]
    )

    # Hip angles
    features["left_hip_angle"] = calculate_angle(
        joints[11], joints[23], joints[25]
    )

    features["right_hip_angle"] = calculate_angle(
        joints[12], joints[24], joints[26]
    )

    return features


# ---------- PROCESS DATASET ----------

feature_rows = []

for _, row in df.iterrows():

    features = extract_features(row)

    feature_rows.append(features)

features_df = pd.DataFrame(feature_rows)

# Keep metadata for later training
metadata = df[
    ["recording_id", "timestamp", "label"]
].reset_index(drop=True)

final_df = pd.concat(
    [metadata, features_df],
    axis=1
)

# Save engineered dataset
output_path = DATA_DIR / "features.csv"

final_df.to_csv(output_path, index=False)

print("\nFEATURE ENGINEERING COMPLETE")
print("Original columns:", len(df.columns))
print("Engineered features:", len(features_df.columns))
print("Final dataset shape:", final_df.shape)

print("\nClass distribution:")
print(final_df["label"].value_counts())

print("\nRecording distribution:")
print(
    final_df.groupby("label")["recording_id"].nunique()
)

print("\nSaved to:", output_path)
