
import cv2
import mediapipe as mp
import time

from pathlib import Path

from exercise_trackers import ExerciseTracker
from exercise_classifier import ExerciseClassifier
from database import initialize_database, save_workout


BASE_DIR = Path(__file__).parent

EXERCISES = {
    "CURL": "Bicep Curls",
    "SQUAT": "Squats",
    "PRESS": "Shoulder Press"
}


class WorkoutEngine:

    def __init__(self):

        initialize_database()

        self.classifier = ExerciseClassifier()

        self.camera = None
        self.detector = None

        self.running = False

        self.mode = "AUTO"
        self.manual_exercise = "CURL"

        self.active_exercise = None
        self.detected_exercise = "WAITING"

        self.squat_side = None

        self.session_start = None
        self.elapsed_before_start = 0

        self.camera_start = None
        self.last_timestamp = -1

        self.trackers = self.create_trackers()


    def create_trackers(self):

        return {
            exercise: {
                "LEFT": ExerciseTracker(
                    exercise, "LEFT"
                ),
                "RIGHT": ExerciseTracker(
                    exercise, "RIGHT"
                )
            }
            for exercise in EXERCISES
        }


    def clear_movement(self, exercise):

        if exercise in self.trackers:

            for tracker in self.trackers[
                exercise
            ].values():

                tracker.lose_tracking()


    def start(self):

        if self.running:
            return

        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():

            self.camera.release()
            self.camera = None

            raise RuntimeError(
                "Unable to open webcam."
            )

        self.camera.set(
            cv2.CAP_PROP_FRAME_WIDTH, 1280
        )

        self.camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT, 720
        )

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(
                    BASE_DIR
                    / "pose_landmarker_lite.task"
                )
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1
        )

        try:

            self.detector = (
                mp.tasks.vision.PoseLandmarker
                .create_from_options(options)
            )

        except Exception:

            self.camera.release()
            self.camera = None

            raise

        self.classifier.reset()

        self.camera_start = time.monotonic()
        self.session_start = time.monotonic()

        self.last_timestamp = -1

        self.running = True


    def stop(self):

        if self.running:

            self.elapsed_before_start += (
                time.monotonic()
                - self.session_start
            )

        self.running = False

        if self.camera is not None:

            self.camera.release()
            self.camera = None

        if self.detector is not None:

            self.detector.close()
            self.detector = None

        self.clear_movement(
            self.active_exercise
        )

        self.active_exercise = None
        self.detected_exercise = "WAITING"

        self.classifier.reset()


    def set_mode(self, mode):

        if mode == "AUTO":

            self.mode = "AUTO"

        elif mode in EXERCISES:

            self.mode = "MANUAL"
            self.manual_exercise = mode

        self.clear_movement(
            self.active_exercise
        )

        self.active_exercise = None
        self.detected_exercise = "WAITING"

        self.classifier.reset()


    def total_reps(self, exercise):

        return sum(
            tracker.reps
            for tracker in self.trackers[
                exercise
            ].values()
        )


    def duration(self):

        elapsed = self.elapsed_before_start

        if self.running:

            elapsed += (
                time.monotonic()
                - self.session_start
            )

        return int(elapsed)


    def reset(self):

        self.trackers = self.create_trackers()

        self.classifier.reset()

        self.active_exercise = None
        self.detected_exercise = "WAITING"

        self.squat_side = None

        self.elapsed_before_start = 0

        if self.running:

            self.session_start = (
                time.monotonic()
            )


    def save_session(self):

        saved = save_workout(
            self.duration(),
            self.total_reps("CURL"),
            self.total_reps("SQUAT"),
            self.total_reps("PRESS")
        )

        if saved:

            self.reset()

        return saved


    def get_stats(self):

        stats = {
            "mode": self.mode,

            "exercise": EXERCISES.get(
                self.detected_exercise,
                self.detected_exercise
            ),

            "duration": self.duration(),

            "curls": self.total_reps("CURL"),

            "squats": self.total_reps("SQUAT"),

            "presses": self.total_reps("PRESS"),

            "left_reps": 0,
            "right_reps": 0,

            "feedback": "Waiting for movement",

            "agreement": int(
                self.classifier.agreement * 100
            )
        }

        if self.active_exercise == "SQUAT":

            side = self.squat_side or "LEFT"

            tracker = self.trackers[
                "SQUAT"
            ][side]

            stats["left_reps"] = tracker.reps

            stats["feedback"] = tracker.feedback

        elif self.active_exercise in EXERCISES:

            left = self.trackers[
                self.active_exercise
            ]["LEFT"]

            right = self.trackers[
                self.active_exercise
            ]["RIGHT"]

            stats["left_reps"] = left.reps
            stats["right_reps"] = right.reps

            stats["feedback"] = (
                f"L: {left.feedback} | "
                f"R: {right.feedback}"
            )

        return stats


    def process_frame(self):

        if not self.running:

            return None

        success, frame = self.camera.read()

        if not success:

            return None

        frame = cv2.resize(
            frame, (1280, 720)
        )

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            int(
                (time.monotonic()
                 - self.camera_start) * 1000
            ),
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        result = self.detector.detect_for_video(
            mp_image, timestamp
        )

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            if self.mode == "AUTO":

                self.detected_exercise = (
                    self.classifier.update(
                        landmarks, timestamp
                    )
                )

            else:

                self.detected_exercise = (
                    self.manual_exercise
                )

            new_exercise = (
                self.detected_exercise
                if self.detected_exercise
                in EXERCISES
                else None
            )

            if new_exercise != self.active_exercise:

                self.clear_movement(
                    self.active_exercise
                )

                self.active_exercise = new_exercise

                self.clear_movement(
                    self.active_exercise
                )

            if self.active_exercise == "SQUAT":

                if self.squat_side is None:

                    left_visibility = min(
                        landmarks[i].visibility
                        for i in [11, 23, 25, 27]
                    )

                    right_visibility = min(
                        landmarks[i].visibility
                        for i in [12, 24, 26, 28]
                    )

                    if max(
                        left_visibility,
                        right_visibility
                    ) > 0.5:

                        self.squat_side = (
                            "LEFT"
                            if left_visibility
                            >= right_visibility
                            else "RIGHT"
                        )

                if self.squat_side is not None:

                    self.trackers["SQUAT"][
                        self.squat_side
                    ].update(landmarks, frame)

            elif self.active_exercise in EXERCISES:

                for tracker in self.trackers[
                    self.active_exercise
                ].values():

                    tracker.update(
                        landmarks, frame
                    )

        else:

            self.classifier.reset()

            self.clear_movement(
                self.active_exercise
            )

            self.active_exercise = None
            self.detected_exercise = "WAITING"

        return cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )
