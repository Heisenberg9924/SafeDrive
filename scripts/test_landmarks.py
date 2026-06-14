import cv2
import os
import sys

sys.path.append(
    os.path.abspath(
        "/home/ruproy9924/projects/SafeDrive"
    )
)

from feature_extraction.landmarks import FaceLandmarkDetector
from feature_extraction.head_pose import HeadPoseEstimator


IMAGE_PATH = "/home/ruproy9924/projects/SafeDrive/data/video_frames/3-FemaleGlasses-Normal/000000.jpg"


def main():

    detector = FaceLandmarkDetector()
    pose_estimator = HeadPoseEstimator()

    img = cv2.imread(IMAGE_PATH)

    if img is None:
        raise FileNotFoundError(
            f"Could not load image: {IMAGE_PATH}"
        )

    landmarks = detector.get_landmarks(
        img
    )

    if landmarks is None:
        print("No face detected")
        return

    pose = pose_estimator.estimate_pose(
        img,
        landmarks
    )

    if pose is None:
        print("Pose estimation failed")
        return

    print(
        f"Pitch: {pose['pitch']:.2f}"
    )

    print(
        f"Yaw: {pose['yaw']:.2f}"
    )

    print(
        f"Roll: {pose['roll']:.2f}"
    )

    cv2.putText(
        img,
        f"Pitch: {pose['pitch']:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        img,
        f"Yaw: {pose['yaw']:.1f}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        img,
        f"Roll: {pose['roll']:.1f}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Head Pose",
        img
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()