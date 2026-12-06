
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from collections import deque, Counter


BASE_DIR = Path(__file__).parent

ANGLE_JOINTS = {
    "left_elbow_angle": (11, 13, 15),
    "right_elbow_angle": (12, 14, 16),
    "left_knee_angle": (23, 25, 27),
    "right_knee_angle": (24, 26, 28),
    "left_shoulder_angle": (13, 11, 23),
    "right_shoulder_angle": (14, 12, 24),
    "left_hip_angle": (11, 23, 25),
    "right_hip_angle": (12, 24, 26)
}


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


def extract_angles(landmarks):

    angles = {}

    for name, ids in ANGLE_JOINTS.items():

        points = [
            np.array([
                landmarks[i].x,
                landmarks[i].y,
                landmarks[i].z
            ], dtype=float)
            for i in ids
        ]

        angles[name] = calculate_angle(*points)

    return angles


class ExerciseClassifier:

    def __init__(self):

        model_path = (
            BASE_DIR
            / "models"
            / "temporal_classifier.joblib"
        )

        bundle = joblib.load(model_path)

        self.model = bundle["model"]
        self.model_name = bundle["model_name"]
        self.feature_columns = bundle["feature_columns"]

        self.window_ms = bundle["window_ms"]
        self.step_ms = bundle["step_ms"]
        self.min_frames = bundle["min_frames"]

        self.sample_interval = 100

        self.reset()

        print("Loaded ML model:", self.model_name)

    def reset(self):

        self.buffer = deque()
        self.predictions = deque(maxlen=3)

        self.last_sample = None
        self.last_prediction = None

        self.current_label = "WAITING"
        self.raw_label = "WAITING"
        self.agreement = 0

    def update(self, landmarks, timestamp):

        if self.last_sample is not None:

            gap = timestamp - self.last_sample

            if gap > 500:
                self.reset()

            elif gap < self.sample_interval:
                return self.current_label

        angles = extract_angles(landmarks)

        if not np.isfinite(
            list(angles.values())
        ).all():

            self.reset()
            return self.current_label

        self.last_sample = timestamp

        self.buffer.append(
            (timestamp, angles)
        )

        # Keep approximately two seconds of data
        while (
            len(self.buffer) > 1
            and timestamp - self.buffer[1][0]
            >= self.window_ms
        ):
            self.buffer.popleft()

        if len(self.buffer) < self.min_frames:
            return self.current_label

        duration = (
            self.buffer[-1][0]
            - self.buffer[0][0]
        )

        if duration < self.window_ms:
            return self.current_label

        if self.last_prediction is not None:

            if (
                timestamp - self.last_prediction
                < self.step_ms
            ):
                return self.current_label

        self.last_prediction = timestamp

        features = self.build_features()

        if not np.isfinite(
            list(features.values())
        ).all():

            self.reset()
            return self.current_label

        X = pd.DataFrame(
            [features],
            columns=self.feature_columns
        )

        # Predict using our trained SVM
        prediction = str(
            self.model.predict(X)[0]
        )

        self.raw_label = prediction

        self.predictions.append(prediction)

        # Require consistent predictions
        counts = Counter(self.predictions)

        label, votes = counts.most_common(1)[0]

        self.agreement = votes / len(
            self.predictions
        )

        if len(self.predictions) < 3:

            self.current_label = "WAITING"

        elif votes >= 2:

            self.current_label = label

        else:

            self.current_label = "UNCERTAIN"

        return self.current_label

    def build_features(self):

        features = {}

        timestamps = np.array([
            item[0] / 1000.0
            for item in self.buffer
        ])

        dt = np.diff(timestamps)
        valid = dt > 0

        for column in ANGLE_JOINTS:

            values = np.array([
                item[1][column]
                for item in self.buffer
            ])

            features[f"{column}_mean"] = np.mean(values)

            features[f"{column}_std"] = np.std(values)

            features[f"{column}_min"] = np.min(values)

            features[f"{column}_max"] = np.max(values)

            features[f"{column}_range"] = (
                np.max(values) - np.min(values)
            )

            velocity = (
                np.diff(values)[valid]
                / dt[valid]
            )

            features[f"{column}_velocity"] = (
                np.mean(np.abs(velocity))
                if len(velocity) else 0
            )

        return features
