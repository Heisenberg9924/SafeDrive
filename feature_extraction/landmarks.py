import cv2
import numpy as np
import face_alignment


class FaceLandmarkDetector:

    def __init__(self):

        self.fa = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D,
            flip_input=False
        )

    def get_landmarks(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        landmarks = self.fa.get_landmarks(rgb)

        if landmarks is None:
            return None

        return landmarks[0]