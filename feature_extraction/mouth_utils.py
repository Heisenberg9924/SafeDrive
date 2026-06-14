import cv2
import numpy as np


MOUTH_IDXS = list(range(48, 68))


class MouthUtils:

    def __init__(
        self,
        mouth_size=(64, 64),
        padding=15
    ):
        self.mouth_size = mouth_size
        self.padding = padding

    def extract_mouth(
        self,
        frame,
        landmarks
    ):
        mouth_landmarks = landmarks[MOUTH_IDXS]

        x_min = int(np.min(mouth_landmarks[:, 0]))
        y_min = int(np.min(mouth_landmarks[:, 1]))

        x_max = int(np.max(mouth_landmarks[:, 0]))
        y_max = int(np.max(mouth_landmarks[:, 1]))

        x_min -= self.padding
        y_min -= self.padding

        x_max += self.padding
        y_max += self.padding

        h, w = frame.shape[:2]

        x_min = max(0, x_min)
        y_min = max(0, y_min)

        x_max = min(w, x_max)
        y_max = min(h, y_max)

        mouth_crop = frame[
            y_min:y_max,
            x_min:x_max
        ]

        if mouth_crop.size == 0:
            return None

        mouth_crop = cv2.cvtColor(
            mouth_crop,
            cv2.COLOR_BGR2GRAY
        )

        mouth_crop = cv2.resize(
            mouth_crop,
            self.mouth_size
        )

        mouth_crop = mouth_crop.astype(
            np.float32
        ) / 255.0

        return mouth_crop