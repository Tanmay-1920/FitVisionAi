
import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path


# Calculate angle between three points
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = (
        np.arctan2(c[1] - b[1], c[0] - b[0])
        - np.arctan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(np.degrees(radians))

    if angle > 180:
        angle = 360 - angle

    return angle


# Load MediaPipe model
model_path = str(
    Path(__file__).parent / "pose_landmarker_lite.task"
)

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_poses=1
)

camera = cv2.VideoCapture(0)

counter = 0
stage = None

start_time = time.monotonic()
last_timestamp = -1

with mp.tasks.vision.PoseLandmarker.create_from_options(
    options
) as detector:

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            break

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        timestamp = max(timestamp, last_timestamp + 1)
        last_timestamp = timestamp

        result = detector.detect_for_video(
            mp_image, timestamp
        )

        height, width = frame.shape[:2]

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            # Right shoulder, elbow and wrist
            joint_ids = [12, 14, 16]

            if all(
                landmarks[i].visibility > 0.5
                for i in joint_ids
            ):

                points = [
                    (
                        int(landmarks[i].x * width),
                        int(landmarks[i].y * height)
                    )
                    for i in joint_ids
                ]

                shoulder, elbow, wrist = points

                angle = calculate_angle(
                    shoulder, elbow, wrist
                )

                # Repetition counting logic
                if angle > 160:
                    stage = "DOWN"

                if angle < 40 and stage == "DOWN":
                    stage = "UP"
                    counter += 1

                # Draw arm skeleton
                cv2.line(
                    frame, shoulder, elbow,
                    (0, 255, 0), 3
                )

                cv2.line(
                    frame, elbow, wrist,
                    (0, 255, 0), 3
                )

                for point in points:
                    cv2.circle(
                        frame, point, 7,
                        (0, 255, 255), -1
                    )

                # Display elbow angle
                cv2.putText(
                    frame,
                    f"{int(angle)} deg",
                    (elbow[0] + 15, elbow[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2
                )

        # Dashboard background
        cv2.rectangle(
            frame, (0, 0), (320, 120),
            (35, 35, 35), -1
        )

        cv2.putText(
            frame, "FITVISION AI",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"REPS: {counter}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (255, 255, 255), 2
        )

        cv2.putText(
            frame, f"STAGE: {stage or 'READY'}",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        cv2.imshow(
            "FitVision AI - Bicep Tracker", frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"):
            counter = 0
            stage = None

        if key == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
