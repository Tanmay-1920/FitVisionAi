
import cv2
import mediapipe as mp
import time
from pathlib import Path

# Load the AI model
model_path = str(
    Path(__file__).parent / "pose_landmarker_lite.task"
)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.VIDEO,
    num_poses=1
)

# Open webcam
camera = cv2.VideoCapture(0)

# Important body joint connections
connections = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

start_time = time.monotonic()
last_timestamp = -1

with PoseLandmarker.create_from_options(options) as detector:

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            break

        # Convert image for the AI model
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

        # Detect body landmarks
        result = detector.detect_for_video(
            mp_image, timestamp
        )

        height, width = frame.shape[:2]

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            points = []

            for landmark in landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

                if landmark.visibility > 0.5:
                    cv2.circle(
                        frame, (x, y), 5,
                        (0, 255, 0), -1
                    )

            # Draw skeleton
            for a, b in connections:
                if (landmarks[a].visibility > 0.5
                        and landmarks[b].visibility > 0.5):
                    cv2.line(
                        frame, points[a], points[b],
                        (255, 255, 255), 2
                    )

        cv2.imshow("FitVision AI - Pose Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
