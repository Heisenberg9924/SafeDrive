import cv2
import numpy as np


class HeadPoseEstimator:

    def __init__(self):

        self.model_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye corner
            (225.0, 170.0, -135.0),   # Right eye corner
            (-150.0, -150.0, -125.0), # Left mouth corner
            (150.0, -150.0, -125.0)   # Right mouth corner
        ], dtype=np.float64)

    def _normalize_angle(self, angle):

        while angle > 180:
            angle -= 360

        while angle < -180:
            angle += 360

        return angle

    def estimate_pose(
        self,
        frame,
        landmarks
    ):

        image_points = np.array([
            landmarks[30],  # Nose tip
            landmarks[8],   # Chin
            landmarks[36],  # Left eye corner
            landmarks[45],  # Right eye corner
            landmarks[48],  # Left mouth corner
            landmarks[54]   # Right mouth corner
        ], dtype=np.float64)

        h, w = frame.shape[:2]

        focal_length = 1.2 * w

        camera_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        rotation_matrix, _ = cv2.Rodrigues(
            rotation_vector
        )

        sy = np.sqrt(
            rotation_matrix[0, 0] ** 2 +
            rotation_matrix[1, 0] ** 2
        )

        singular = sy < 1e-6

        if not singular:

            pitch = np.degrees(
                np.arctan2(
                    rotation_matrix[2, 1],
                    rotation_matrix[2, 2]
                )
            )

            yaw = np.degrees(
                np.arctan2(
                    -rotation_matrix[2, 0],
                    sy
                )
            )

            roll = np.degrees(
                np.arctan2(
                    rotation_matrix[1, 0],
                    rotation_matrix[0, 0]
                )
            )

        else:

            pitch = np.degrees(
                np.arctan2(
                    -rotation_matrix[1, 2],
                    rotation_matrix[1, 1]
                )
            )

            yaw = np.degrees(
                np.arctan2(
                    -rotation_matrix[2, 0],
                    sy
                )
            )

            roll = 0.0

        pitch = self._normalize_angle(pitch)
        yaw = self._normalize_angle(yaw)
        roll = self._normalize_angle(roll)

        return {
            "pitch": float(pitch),
            "yaw": float(yaw),
            "roll": float(roll),
            "rotation_vector": rotation_vector,
            "translation_vector": translation_vector
        }