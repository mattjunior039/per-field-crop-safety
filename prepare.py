"""Turn CropAndWeed into a YOLO training set that leaves out every field we don't train on.

python prepare.py data
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from score import CROPS, PHOTO, SPLIT, WEEDS, read_labels, read_split


def main(data, split_file=SPLIT):
    data, split = Path(data), read_split(split_file)
    photos, labels = sorted((data / "images").glob("*.jpg")), data / "bboxes/CropAndWeed"
    if not photos or {p.stem for p in photos} != {p.stem for p in labels.glob("*.csv")}:
        sys.exit("Photos and labels don't match. Get both with the dataset's setup.py.")

    lists, taught = {"train": [], "val": [], "score": []}, []
    (data / "labels").mkdir(exist_ok=True)
    for path in photos:
        field = path.stem[:8]
        if field.startswith("vwg"):  # the experimental field; a tenth of its plots only track progress
            role = "val" if field.endswith("0") else "train"
        else:
            role = split[field]["role"]
        with Image.open(path) as photo:
            if photo.size != tuple(PHOTO[:2]):
                sys.exit(f"{path} is the wrong size.")
        if role in ("train", "val"):
            boxes, ids = read_labels(labels / f"{path.stem}.csv")
            kind = np.select([np.isin(ids, CROPS), np.isin(ids, WEEDS)], [0, 1], -1)
            if len(kind) and kind.max() < 0:
                continue  # its only plants are unidentified
            boxes = boxes / PHOTO
            (data / "labels" / f"{path.stem}.txt").write_text("".join(
                f"{k} {(l + r) / 2:.6f} {(t + b) / 2:.6f} {r - l:.6f} {b - t:.6f}\n"
                for k, (l, t, r, b) in zip(kind, boxes) if k >= 0))
            taught.append(path.stem)
        if role in lists:
            lists[role].append(f"./images/{path.name}\n")

    if {p.stem for p in (data / "labels").iterdir()} != set(taught):
        sys.exit(f"{data / 'labels'} has labels for other photos. Empty it and run this again.")
    for name, lines in lists.items():
        (data / f"{name}.txt").write_text("".join(lines))
        print(f"{name:6}{len(lines):6,} photos")
    (data / "crop_weed.yaml").write_text("train: train.txt\nval: val.txt\nnames: [crop, weed]\n")


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) == 2 else sys.exit(__doc__)
