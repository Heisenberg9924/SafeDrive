from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

import os
import sys

sys.path.append(os.path.abspath("/home/ruproy9924/projects/SafeDrive/"))

from feature_extraction.landmarks import FaceLandmarkDetector
from feature_extraction.head_pose import HeadPoseEstimator
from feature_extraction.geometry_features import (
    compute_ear,
    compute_mar
)

# ==========================================================
# PATHS
# ==========================================================

FRAME_ROOT = Path("data/video_frames")
OUTPUT_CSV = Path("data/features.csv")

# ==========================================================
# INITIALIZE
# ==========================================================

landmark_detector = FaceLandmarkDetector()
head_pose_estimator = HeadPoseEstimator()

rows = []

# ==========================================================
# VIDEO FOLDERS
# ==========================================================

video_folders = sorted([
    folder
    for folder in FRAME_ROOT.iterdir()
    if folder.is_dir()
])

# ==========================================================
# MAIN LOOP
# ==========================================================

for video_dir in video_folders:

    image_paths = sorted(
        video_dir.glob("*.jpg")
    )

    print(
        f"\nProcessing {video_dir.name}"
    )

    for image_path in tqdm(image_paths):

        frame = cv2.imread(
            str(image_path)
        )

        if frame is None:
            continue

        landmarks = landmark_detector.get_landmarks(
            frame
        )

        if landmarks is None:
            continue

        # --------------------------------------
        # Eyes
        # --------------------------------------

        left_eye = landmarks[36:42]
        right_eye = landmarks[42:48]

        left_ear = compute_ear(
            left_eye
        )

        right_ear = compute_ear(
            right_eye
        )

        avg_ear = (
            left_ear +
            right_ear
        ) / 2.0

        # --------------------------------------
        # Mouth
        # --------------------------------------

        mouth = landmarks[48:68]

        mar = compute_mar(
            mouth
        )

        # --------------------------------------
        # Head Pose
        # --------------------------------------

        pose = head_pose_estimator.estimate_pose(
            frame,
            landmarks
        )

        if pose is None:
            continue

        # --------------------------------------
        # Label
        # --------------------------------------

        folder_name = video_dir.name.lower()

        label = 0

        if "yawning" in folder_name:
            label = 1

        rows.append({

            "video": video_dir.name,

            "frame": image_path.stem,

            "left_ear": float(left_ear),
            "right_ear": float(right_ear),
            "avg_ear": float(avg_ear),

            "mar": float(mar),

            "pitch": pose["pitch"],
            "yaw": pose["yaw"],
            "roll": pose["roll"],

            "label": label
        })

# ==========================================================
# SAVE
# ==========================================================

df = pd.DataFrame(rows)

df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\n===================================")
print("Feature Extraction Complete")
print("===================================")
print(f"Rows saved : {len(df)}")
print(f"Output     : {OUTPUT_CSV}")
print("===================================")