from pathlib import Path
import shutil
import random

# ==========================================================
# CONFIG
# ==========================================================

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SOURCE_ROOT = Path("data/yawn_dataset")

# Current structure:
#
# data/yawn_dataset/
# ├── yawn
# └── non_yawn

DEST_ROOT = Path("data/yawn_split")

random.seed(SEED)

# ==========================================================
# CREATE FOLDERS
# ==========================================================

for split in ["train", "val", "test"]:
    for cls in ["yawn", "non_yawn"]:

        (
            DEST_ROOT /
            split /
            cls
        ).mkdir(
            parents=True,
            exist_ok=True
        )


# ==========================================================
# SPLIT FUNCTION
# ==========================================================

def split_class(class_name):

    source_dir = SOURCE_ROOT / class_name

    images = list(source_dir.glob("*.jpg"))

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)

    val_end = train_end + int(total * VAL_RATIO)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }

    for split_name, split_images in splits.items():

        destination_dir = (
            DEST_ROOT /
            split_name /
            class_name
        )

        for image_path in split_images:

            shutil.copy(
                image_path,
                destination_dir / image_path.name
            )

    print(
        f"{class_name}: "
        f"train={len(train_images)}, "
        f"val={len(val_images)}, "
        f"test={len(test_images)}"
    )


# ==========================================================
# RUN
# ==========================================================

split_class("yawn")
split_class("non_yawn")

print("\nDataset split complete.")