"""
GDXray dataset preparation.
Download: https://domingomery.ing.puc.cl/material/gdxray/
Place weld images under data/raw/ in class-named subdirectories.

Structure expected:
data/raw/
├── cavity/
├── cracks/
├── inclusion/
├── lack_of_fusion/
├── normal/
└── shape_defects/
"""

import os
import shutil
import random
from pathlib import Path


CLASSES = ["cavity", "cracks", "inclusion", "lack_of_fusion", "normal", "shape_defects"]


def verify_structure(raw_dir="data/raw"):
    missing = [c for c in CLASSES if not os.path.isdir(os.path.join(raw_dir, c))]
    if missing:
        print(f"Missing class folders: {missing}")
        return False
    for c in CLASSES:
        count = len(list(Path(f"{raw_dir}/{c}").glob("*.png"))) + \
                len(list(Path(f"{raw_dir}/{c}").glob("*.jpg")))
        print(f"  {c}: {count} images")
    return True


def create_processed_split(raw_dir="data/raw", out_dir="data/processed", train_ratio=0.8, seed=42):
    random.seed(seed)
    for split in ["train", "val"]:
        for c in CLASSES:
            os.makedirs(f"{out_dir}/{split}/{c}", exist_ok=True)

    for c in CLASSES:
        imgs = list(Path(f"{raw_dir}/{c}").glob("*.[pj][np][g]*"))
        random.shuffle(imgs)
        n_train = int(len(imgs) * train_ratio)
        for i, img in enumerate(imgs):
            split = "train" if i < n_train else "val"
            shutil.copy(img, f"{out_dir}/{split}/{c}/{img.name}")
    print("Split complete.")


if __name__ == "__main__":
    if verify_structure():
        create_processed_split()
