
import cv2
import numpy as np
import time


# ---------- CONFIGURATION ----------

GREEN = (80, 220, 100)
RED = (70, 70, 240)
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)

VISIBILITY = 0.5
SMOOTHING = 0.65
MIN_REP_TIME = 0.7


# ---------- GEOMETRY ----------

def vector_angle(v1, v2):

    denominator = (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )

    if denominator < 0.000001:
        return None

    cosine = np.dot(v1, v2) / denominator
    cosine = np.clip(cosine, -1, 1)

    return float(np.degrees(np.arccos(cosine)))


def calculate_angle(a, b, c):
    return vector_angle(a - b, c - b)


# ---------- EXERCISE TRACKER ----------

class ExerciseTracker:

    def __init__(self, exercise, side):

        self.exercise = exercise
        self.side = side

        if side == "LEFT":
            self.shoulder = 11
            self.elbow = 13
            self.wrist = 15
            self.hip = 23
            self.knee = 25
            self.ankle = 27
        else:
            self.shoulder = 12
            self.elbow = 14
            self.wrist = 16
            self.hip = 24
            self.knee = 26
            self.ankle = 28

        self.reset()

    def reset(self):

        self.reps = 0
        self.rejected = 0
        self.angle = None
        self.stage = "WAITING"
        self.feedback = "Get into position"
        self.progress = 0
        self.rep_start = None
        self.invalid = False
        self.invalid_reason = ""
        self.start_elbow = None
        self.start_torso = None

    def lose_tracking(self):

        self.angle = None
        self.stage = "WAITING"
        self.feedback = "Body not visible"
        self.progress = 0
        self.invalid = False
        self.rep_start = None

    def invalidate(self, reason):

        if not self.invalid:
            self.invalid = True
            self.invalid_reason = reason

    def update(self, landmarks, frame):

        height, width = frame.shape[:2]

        # Select joints required by exercise
        if self.exercise == "SQUAT":

            joint_ids = [
                self.shoulder,
                self.hip,
                self.knee,
                self.ankle
            ]

        else:

            joint_ids = [
                self.shoulder,
                self.elbow,
                self.wrist,
                self.hip
            ]

        # Check visibility
        if not all(
            landmarks[i].visibility > VISIBILITY
            for i in joint_ids
        ):
            self.lose_tracking()
            return

        points = {}

        for i in joint_ids:

            points[i] = np.array([
                landmarks[i].x * width,
                landmarks[i].y * height
            ])

        shoulder = points[self.shoulder]
        hip = points[self.hip]

        torso = hip - shoulder
        torso_length = np.linalg.norm(torso)

        if torso_length < 1:
            self.lose_tracking()
            return

        valid_position = True
        reason = ""
        relative_elbow = None

        # ---------- BICEP CURL ----------

        if self.exercise == "CURL":

            elbow = points[self.elbow]
            wrist = points[self.wrist]

            raw_angle = calculate_angle(
                shoulder, elbow, wrist
            )

            upper_angle = vector_angle(
                torso, elbow - shoulder
            )

            if upper_angle is None:
                self.lose_tracking()
                return

            if upper_angle > 35:
                valid_position = False
                reason = "Upper arm swinging"

            relative_elbow = (
                (elbow - shoulder) / torso_length
            )

            start_threshold = 160
            target_threshold = 40
            movement_threshold = 145
            reverse = False

            draw_points = [
                shoulder, elbow, wrist
            ]

        # ---------- SQUAT ----------

        elif self.exercise == "SQUAT":

            knee = points[self.knee]
            ankle = points[self.ankle]

            raw_angle = calculate_angle(
                hip, knee, ankle
            )

            vertical = np.array([0, 1])

            torso_angle = vector_angle(
                torso, vertical
            )

            if torso_angle is None:
                self.lose_tracking()
                return

            if torso_angle > 65:
                valid_position = False
                reason = "Excessive torso lean"

            start_threshold = 160
            target_threshold = 100
            movement_threshold = 145
            reverse = False

            draw_points = [
                shoulder, hip, knee, ankle
            ]

        # ---------- SHOULDER PRESS ----------

        else:

            elbow = points[self.elbow]
            wrist = points[self.wrist]

            raw_angle = calculate_angle(
                shoulder, elbow, wrist
            )

            upper_angle = vector_angle(
                torso, elbow - shoulder
            )

            if upper_angle is None:
                self.lose_tracking()
                return

            # Wrist should remain near or above
            # shoulder level during a press
            if wrist[1] > (
                shoulder[1] + 0.15 * torso_length
            ):
                valid_position = False
                reason = "Raise wrist to shoulder"

            if upper_angle < 60:
                valid_position = False
                reason = "Raise upper arm"

            start_threshold = 100
            target_threshold = 155
            movement_threshold = 115
            reverse = True

            draw_points = [
                shoulder, elbow, wrist
            ]

        if raw_angle is None:
            self.lose_tracking()
            return

        # ---------- SMOOTHING ----------

        if self.angle is None:
            self.angle = raw_angle
        else:
            self.angle = (
                SMOOTHING * raw_angle
                + (1 - SMOOTHING) * self.angle
            )

        angle = self.angle
        now = time.monotonic()

        # Handle both movement directions
        if reverse:

            at_start = angle < start_threshold
            at_target = angle > target_threshold
            moving = angle > movement_threshold

            self.progress = np.clip(
                (angle - start_threshold)
                / (target_threshold - start_threshold),
                0, 1
            )

        else:

            at_start = angle > start_threshold
            at_target = angle < target_threshold
            moving = angle < movement_threshold

            self.progress = np.clip(
                (start_threshold - angle)
                / (start_threshold - target_threshold),
                0, 1
            )

        # ---------- STATE MACHINE ----------

        if self.stage == "WAITING":

            self.feedback = "Get into position"

            if at_start and valid_position:
                self.stage = "READY"
                self.feedback = "Ready"

        elif self.stage == "READY":

            if not valid_position:
                self.stage = "WAITING"
                self.feedback = reason

            elif moving:

                self.stage = "MOVING"
                self.rep_start = now
                self.invalid = False
                self.invalid_reason = ""

                self.start_torso = torso.copy()

                if relative_elbow is not None:
                    self.start_elbow = (
                        relative_elbow.copy()
                    )

        if self.stage in ("MOVING", "RETURNING"):

            if not valid_position:
                self.invalidate(reason)

            # Preserve curl-specific validation
            if self.exercise == "CURL":

                elbow_drift = np.linalg.norm(
                    relative_elbow - self.start_elbow
                )

                if elbow_drift > 0.25:
                    self.invalidate(
                        "Elbow moving too much"
                    )

                torso_swing = vector_angle(
                    self.start_torso, torso
                )

                if (
                    torso_swing is not None
                    and torso_swing > 20
                ):
                    self.invalidate("Body swinging")

            if self.stage == "MOVING":

                self.feedback = "Keep moving"

                if at_target:
                    self.stage = "RETURNING"
                    self.feedback = "Return slowly"

                elif at_start:

                    self.rejected += 1
                    self.stage = "WAITING"
                    self.feedback = "Incomplete rep"

            elif self.stage == "RETURNING":

                self.feedback = "Return slowly"

                if at_start:

                    duration = now - self.rep_start

                    if duration < MIN_REP_TIME:
                        self.invalidate("Rep too fast")

                    if self.invalid:

                        self.rejected += 1
                        self.feedback = (
                            self.invalid_reason
                        )

                    else:

                        self.reps += 1
                        self.feedback = "Rep completed"

                    self.stage = "WAITING"

            if (
                self.invalid
                and self.stage in (
                    "MOVING", "RETURNING"
                )
            ):
                self.feedback = self.invalid_reason

        # ---------- DRAW SKELETON ----------

        warning = (
            not valid_position
            or (
                self.invalid
                and self.stage in (
                    "MOVING", "RETURNING"
                )
            )
        )

        color = RED if warning else GREEN

        pixels = [
            tuple(p.astype(int))
            for p in draw_points
        ]

        for i in range(len(pixels) - 1):

            cv2.line(
                frame,
                pixels[i],
                pixels[i + 1],
                color, 3
            )

        for point in pixels:

            cv2.circle(
                frame, point, 6, YELLOW, -1
            )

        joint = (
            pixels[2]
            if self.exercise == "SQUAT"
            else pixels[1]
        )

        cv2.putText(
            frame,
            f"{int(self.angle)} deg",
            (joint[0] + 10, joint[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, color, 2
        )
