
import cv2
import mediapipe as mp
import csv
import time
import uuid
from pathlib import Path


# ---------- CONFIGURATION ----------

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DATA_FILE = DATA_DIR / "exercise_data.csv"

LABELS = {
    ord("1"): "CURL",
    ord("2"): "SQUAT",
    ord("3"): "PRESS",
    ord("4"): "OTHER"
}

JOINTS = [
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28
]

SAMPLE_INTERVAL = 0.1

label = "CURL"
recording = False
sample_count = 0
last_sample = 0
recording_id = ""


# ---------- CSV SETUP ----------

header = [
    "recording_id",
    "timestamp",
    "label"
]

for joint in JOINTS:
    for axis in ["x", "y", "z", "visibility"]:
        header.append(f"joint_{joint}_{axis}")


# ---------- AI MODEL ----------

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(
            BASE_DIR / "pose_landmarker_lite.task"
        )
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_poses=1
)


# ---------- CAMERA ----------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Unable to open camera")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

start_time = time.monotonic()
last_timestamp = -1

new_file = (
    not DATA_FILE.exists()
    or DATA_FILE.stat().st_size == 0
)


# ---------- DATA COLLECTION ----------

try:

    with open(
        DATA_FILE, "a", newline=""
    ) as file:

        writer = csv.writer(file)

        if new_file:
            writer.writerow(header)

        with mp.tasks.vision.PoseLandmarker.create_from_options(
            options
        ) as detector:

            while camera.isOpened():

                success, frame = camera.read()

                if not success:
                    break

                frame = cv2.resize(
                    frame, (1280, 720)
                )

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                now = time.monotonic()

                timestamp = max(
                    int((now - start_time) * 1000),
                    last_timestamp + 1
                )

                last_timestamp = timestamp

                result = detector.detect_for_video(
                    image, timestamp
                )

                pose_detected = bool(
                    result.pose_landmarks
                )

                if pose_detected:

                    landmarks = result.pose_landmarks[0]

                    for i in JOINTS:

                        point = landmarks[i]

                        if point.visibility > 0.5:

                            x = int(point.x * 1280)
                            y = int(point.y * 720)

                            cv2.circle(
                                frame, (x, y),
                                6, (0, 255, 0), -1
                            )

                    if (
                        recording
                        and now - last_sample
                        >= SAMPLE_INTERVAL
                    ):

                        row = [
                            recording_id,
                            timestamp,
                            label
                        ]

                        for i in JOINTS:

                            point = landmarks[i]

                            row.extend([
                                point.x,
                                point.y,
                                point.z,
                                point.visibility
                            ])

                        writer.writerow(row)
                        file.flush()

                        sample_count += 1
                        last_sample = now

                # ---------- INTERFACE ----------

                cv2.rectangle(
                    frame, (0, 0),
                    (1280, 150),
                    (25, 25, 25), -1
                )

                cv2.putText(
                    frame,
                    "FITVISION AI | DATA COLLECTION",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (80, 220, 100), 2
                )

                status = (
                    "RECORDING"
                    if recording
                    else "PAUSED"
                )

                color = (
                    (0, 0, 255)
                    if recording
                    else (0, 255, 255)
                )

                cv2.putText(
                    frame,
                    f"{status} | LABEL: {label}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2
                )

                cv2.putText(
                    frame,
                    f"Samples: {sample_count}",
                    (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2
                )

                if not pose_detected:

                    cv2.putText(
                        frame, "NO POSE DETECTED",
                        (800, 115),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2
                    )

                cv2.rectangle(
                    frame, (0, 650),
                    (1280, 720),
                    (25, 25, 25), -1
                )

                cv2.putText(
                    frame,
                    "1-Curl  2-Squat  3-Press  4-Other",
                    (20, 675),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1
                )

                cv2.putText(
                    frame,
                    "SPACE-Record/Pause  Q-Quit",
                    (20, 705),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1
                )

                cv2.imshow(
                    "FitVision Data Collector", frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key in LABELS:

                    recording = False
                    label = LABELS[key]

                elif key == ord(" "):

                    recording = not recording

                    if recording:
                        recording_id = uuid.uuid4().hex
                        last_sample = 0

                elif key == ord("q"):
                    break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print(f"Samples collected: {sample_count}")
    print(f"Dataset saved to: {DATA_FILE}")
