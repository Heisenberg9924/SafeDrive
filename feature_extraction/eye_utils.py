import cv2
import numpy as np


LEFT_EYE_IDXS = [36, 37, 38, 39, 40, 41]
RIGHT_EYE_IDXS = [42, 43, 44, 45, 46, 47]


class EyeUtils:

    def __init__(
        self,
        eye_size=(64, 64),
        padding=10
    ):
        self.eye_size = eye_size
        self.padding = padding

    def _crop_eye(
        self,
        frame,
        eye_landmarks
    ):
        x_min = int(np.min(eye_landmarks[:, 0]))
        y_min = int(np.min(eye_landmarks[:, 1]))

        x_max = int(np.max(eye_landmarks[:, 0]))
        y_max = int(np.max(eye_landmarks[:, 1]))

        x_min -= self.padding
        y_min -= self.padding
        x_max += self.padding
        y_max += self.padding

        h, w = frame.shape[:2]

        x_min = max(0, x_min)
        y_min = max(0, y_min)

        x_max = min(w, x_max)
        y_max = min(h, y_max)

        eye_crop = frame[
            y_min:y_max,
            x_min:x_max
        ]

        if eye_crop.size == 0:
            return None

        eye_crop = cv2.cvtColor(
            eye_crop,
            cv2.COLOR_BGR2GRAY
        )

        eye_crop = cv2.resize(
            eye_crop,
            self.eye_size
        )

        eye_crop = eye_crop.astype(np.float32) / 255.0

        return eye_crop

    def extract_eyes(
        self,
        frame,
        landmarks
    ):
        left_eye_landmarks = landmarks[
            LEFT_EYE_IDXS
        ]

        right_eye_landmarks = landmarks[
            RIGHT_EYE_IDXS
        ]

        left_eye = self._crop_eye(
            frame,
            left_eye_landmarks
        )

        right_eye = self._crop_eye(
            frame,
            right_eye_landmarks
        )

        return left_eye, right_eye