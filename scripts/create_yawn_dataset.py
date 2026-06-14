from pathlib import Path

import cv2
from tqdm import tqdm


# ==========================================================
# PATHS
# ==========================================================

FRAME_ROOT = Path("data/video_frames")

YAWN_DIR = Path("data/yawn_dataset/yawn")
NON_YAWN_DIR = Path("data/yawn_dataset/non_yawn")

YAWN_DIR.mkdir(parents=True, exist_ok=True)
NON_YAWN_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# CONFIG
# ==========================================================

FRAME_STRIDE = 10
TARGET_SIZE = (96, 96)


# ==========================================================
# FACE DETECTOR
# ==========================================================

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError(
        "Failed to load Haar Cascade"
    )


# ==========================================================
# STATS
# ==========================================================

processed_frames = 0
skipped_frames = 0

yawn_count = 0
non_yawn_count = 0


# ==========================================================
# GET FOLDERS
# ==========================================================

folders = sorted([
    folder
    for folder in FRAME_ROOT.iterdir()
    if folder.is_dir()
])


# ==========================================================
# MAIN LOOP
# ==========================================================

for folder in folders:

    folder_name = folder.name

    # ----------------------------------
    # Ignore noisy folders
    # ----------------------------------

    if "Talking" in folder_name:
        continue

    if (
        "Yawning" not in folder_name
        and
        "Normal" not in folder_name
    ):
        continue

    images = sorted(
        folder.glob("*.jpg")
    )[::FRAME_STRIDE]

    for image_path in tqdm(
        images,
        desc=folder_name
    ):

        frame = cv2.imread(
            str(image_path)
        )

        if frame is None:
            skipped_frames += 1
            continue

        height, width = frame.shape[:2]

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) == 0:
            skipped_frames += 1
            continue

        # ----------------------------------
        # Largest face
        # ----------------------------------

        x, y, w, h = max(
            faces,
            key=lambda box: box[2] * box[3]
        )

        # ----------------------------------
        # Mouth region
        # Bottom half of face
        # ----------------------------------

        mouth_y1 = y + h // 2
        mouth_y2 = y + h

        mouth_x1 = x
        mouth_x2 = x + w

        mouth = frame[
            mouth_y1:mouth_y2,
            mouth_x1:mouth_x2
        ]

        if mouth.size == 0:
            skipped_frames += 1
            continue

        mouth = cv2.resize(
            mouth,
            TARGET_SIZE
        )

        filename = (
            f"{folder_name}_"
            f"{image_path.stem}.jpg"
        )

        # ----------------------------------
        # YAWN
        # ----------------------------------

        if "Yawning" in folder_name:

            cv2.imwrite(
                str(YAWN_DIR / filename),
                mouth
            )

            yawn_count += 1

        # ----------------------------------
        # NON YAWN
        # ----------------------------------

        elif "Normal" in folder_name:

            cv2.imwrite(
                str(
                    NON_YAWN_DIR /
                    filename
                ),
                mouth
            )

            non_yawn_count += 1

        processed_frames += 1


# ==========================================================
# SUMMARY
# ==========================================================

print("\n========== SUMMARY ==========")
print(f"Processed Frames : {processed_frames}")
print(f"Skipped Frames   : {skipped_frames}")
print(f"Yawn Images      : {yawn_count}")
print(f"Non-Yawn Images  : {non_yawn_count}")
print("=============================")