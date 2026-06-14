from pathlib import Path
import cv2

RAW_VIDEO_DIR = Path("raw_videos")
OUTPUT_DIR = Path("data/video_frames")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FRAME_SKIP = 5

video_extensions = {".avi", ".mp4", ".mov", ".mkv"}

for video_path in RAW_VIDEO_DIR.iterdir():

    if video_path.suffix.lower() not in video_extensions:
        continue

    save_dir = OUTPUT_DIR / video_path.stem
    save_dir.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    frame_count = 0
    saved_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % FRAME_SKIP == 0:

            save_path = save_dir / f"{saved_count:06d}.jpg"

            cv2.imwrite(
                str(save_path),
                frame
            )

            saved_count += 1

        frame_count += 1

    cap.release()

    print(
        f"{video_path.name}: "
        f"{saved_count} frames saved"
    )

print("Frame extraction complete.")