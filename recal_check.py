"""Set a pooled threshold on ReCal's old fields, then try it on its new ones.

python recal_check.py weedcoco.json recal-predictions-v1 PhenoBench/val

The files are the Lincoln Beet labels from Weed-AI, ReCal's predictions (10.5281/zenodo.23654669)
and PhenoBench's validation masks.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from score import pooled, score_plants


def lincoln_beet(path):
    """Each photo's plants: left, top, right, bottom, and whether it's a beet."""
    data = json.loads(Path(path).read_text())
    name = {i["id"]: re.sub(r"_png\.rf\.\w+\.jpg$", "", i["file_name"]) for i in data["images"]}
    plants = {photo: [] for photo in name.values()}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        plants[name[a["image_id"]]].append((x, y, x + w, y + h, a["category_id"] == 1))
    return plants


def phenobench(folder):
    """The same for PhenoBench, boxed the way ReCal does it: a plant is what most of its pixels are."""
    plants = {}
    for path in sorted((Path(folder) / "semantics").glob("*.png")):
        kinds, ids = (np.array(Image.open(p)).astype(int)
                      for p in (path, Path(folder) / "plant_instances" / path.name))
        plants[path.stem] = boxes = []
        for n, box in enumerate(ndimage.find_objects(ids), 1):
            kind = np.bincount(kinds[box][ids[box] == n]).argmax() if box else 0
            if kind:
                y, x = box
                boxes.append((x.start, y.start, x.stop, y.stop, kind in (1, 3)))
    return plants


def scores(path, plants):
    """Highest weed confidence of any shot that hits each beet, and each weed."""
    beets, weeds = [], []
    for photo in json.loads(path.read_text())["images"]:
        if photo["id"] not in plants:
            continue  # Weed-AI has 4,307 of the 4,402 Lincoln Beet photos
        shots = [(*p["xyxy"], p["confidence"]) for p in photo["predictions"] if p["class_id"] == 1]
        shots, boxes = (np.array(rows, float).reshape(-1, 5) for rows in (shots, plants[photo["id"]]))
        best, _ = score_plants(shots[:, :4], shots[:, 4], boxes[:, :4])
        beets.append(best[boxes[:, 4] == 1])
        weeds.append(best[boxes[:, 4] == 0])
    return np.concatenate(beets), np.concatenate(weeds)


def main(labels, predictions, pheno):
    lincoln, farm = lincoln_beet(labels), phenobench(pheno)
    for field in ("bbro", "near30", "walledgarden"):
        run = Path(predictions) / f"runs/{field}__yolo26m__seed0/attempt01/predictions01"
        t = pooled([scores(run / "source_holdout.json", lincoln)[0]], 0.05)
        for place, plants in ((field, lincoln), ("PhenoBench", farm)):
            beets, weeds = scores(run / f"{place}.json", plants)
            print(f"set without {field:13} tried on {place:13} {np.sum(beets > t):,} of {len(beets):,} beets hit"
                  f" ({np.mean(beets > t):.1%}) and {np.mean(weeds > t):.1%} of {len(weeds):,} weeds")


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) == 4 else sys.exit(__doc__)
