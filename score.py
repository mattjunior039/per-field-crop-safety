"""Score a weed detector the way PROTOCOL.md describes.

python score.py data/bboxes/CropAndWeed runs/detect/seed0/labels
"""
import csv
import sys
from pathlib import Path

import numpy as np

# Label ids from the dataset's CropOrWeed2 list
CROPS = [*range(1, 14), 15, 18, 24, 26, 27, 94]
WEEDS = [22, *range(29, 40), 41, 42, 44, 45, *range(47, 53), 54, *range(56, 73), *range(74, 82),
         *range(83, 90), 91, 96]
PHOTO = np.array([1920, 1088, 1920, 1088])


def read_labels(path):
    rows = np.array([line.split(",") for line in path.read_text().split()], float).reshape(-1, 7)
    return rows[:, :4], rows[:, 4]


def read_detections(path):
    """Weed boxes and confidences. YOLO writes no file for a photo with no detections."""
    lines = path.read_text().splitlines() if path.exists() else []
    rows = [(x - w / 2, y - h / 2, x + w / 2, y + h / 2, conf)
            for kind, x, y, w, h, conf in (map(float, line.split()) for line in lines) if kind == 1]
    rows = np.array(rows).reshape(-1, 5)
    return rows[:, :4] * PHOTO, rows[:, 4]


def score_plants(shots, conf, plants):
    """Highest confidence of any shot that hits each plant, or 0.

    A shot hits the plant whose box holds its center, or the best match if there are several.
    The second score counts it for all of them.
    """
    if not len(plants):
        return np.zeros((2, 0))
    s, p = shots[:, None], plants[None]
    center = (s[..., :2] + s[..., 2:]) / 2
    inside = ((p[..., :2] <= center) & (center <= p[..., 2:])).all(-1)
    area = lambda box: (box[..., 2:] - box[..., :2]).prod(-1)
    shared = np.clip(np.minimum(s[..., 2:], p[..., 2:]) - np.maximum(s[..., :2], p[..., :2]), 0, None).prod(-1)
    match = np.where(inside, shared / (area(s) + area(p) - shared + 1e-9), -1)
    best, hits = np.zeros(len(plants)), inside.any(1)
    np.maximum.at(best, match[hits].argmax(1), conf[hits])
    return best, np.where(inside, conf[:, None], 0).max(0, initial=0)


def load(labels, detections, split):
    """Crop scores, weed scores, and crop scores with every shot counted, by field."""
    crops, weeds, every = {}, {}, {}
    for field, row in split.items():
        photos = [np.zeros((3, 0))]
        for path in labels.glob(f"{field}-*.csv"):
            plants, ids = read_labels(path)
            photos.append(np.vstack([ids, score_plants(*read_detections(detections / f"{path.stem}.txt"), plants)]))
        ids, best, all_shots = np.hstack(photos)
        crop, weed = np.isin(ids, CROPS), np.isin(ids, WEEDS)
        if (crop.sum(), weed.sum()) != (int(row["crops"]), int(row["weeds"])):
            sys.exit(f"Wrong labels for {field}. Use bboxes/CropAndWeed.")
        crops[field], weeds[field], every[field] = best[crop], best[weed], all_shots[crop]
    scores = np.concatenate([*crops.values(), *weeds.values()])
    if not 0 < min(scores[scores > 0], default=0) < 0.01:
        sys.exit("Detections are missing. Run predict with conf=0.001.")
    return crops, weeds, every


def nth_highest(scores, share):
    n = int(share * (len(scores) + 1) + 1e-9)
    return np.sort(scores)[-n] if n else np.inf


def pooled(fields, limit):
    return nth_highest(np.concatenate(fields), limit)


def per_field(fields, limit):
    """Each field's own threshold, then one that 90% of new fields stay under (Duchi et al. 2024)."""
    return nth_highest([np.sort(f)[-1 - int(limit * len(f) + 1e-9)] for f in fields], 0.10)


def average(fields, limit):
    """Caps the average field, counting the next one as a total loss (Angelopoulos et al. 2022)."""
    for t in np.unique(np.concatenate(fields)):
        if sum(np.mean(f > t) for f in fields) + 1 <= limit * (len(fields) + 1) + 1e-9:
            return t
    return np.inf


BOTH = pooled, per_field


def evaluate(rule, limit, crops, weeds, calibrate, test):
    """Test fields over the limit, share of weeds hit, and the threshold."""
    t = rule([crops[f] for f in calibrate], limit)
    over = sum(np.mean(crops[f] > t) > limit + 1e-9 for f in test)
    return int(over), np.mean([np.mean(weeds[f] > t) for f in test if len(weeds[f]) >= 10]), t


def split_by_block(fields, n, rng):
    """Random split that never divides ten neighboring field numbers."""
    blocks = sorted({f[:-1] for f in fields})
    order = dict(zip(blocks, rng.permutation(len(blocks))))
    fields = sorted(fields, key=lambda f: order[f[:-1]])
    while fields[n - 1][:-1] == fields[n][:-1]:
        n += 1
    return fields[:n], fields[n:]


def main(labels, detections, split_file=Path(__file__).with_name("field_split.csv")):
    with open(split_file) as f:
        split = {row["field"]: row for row in csv.DictReader(f)}
    crops, weeds, every = load(Path(labels), Path(detections), split)
    where = lambda column, value: [f for f in split if split[f][column] == value]
    calibrate, test = where("role", "calibrate"), where("role", "test")
    diffuse, sunny = where("lighting", "diffuse"), where("lighting", "sunny")

    results = {}
    for name, rules, limit, scores, a, b in [
        ("main result", BOTH, 0.05, crops, calibrate, test),
        ("2% limit", BOTH, 0.02, crops, calibrate, test),
        ("5% cap on the average", (average,), 0.05, crops, calibrate, test),
        ("diffuse light to sun", BOTH, 0.05, crops, diffuse, sunny),
        ("every shot counted", BOTH, 0.05, every, calibrate, test),
    ]:
        for rule in rules:
            over, hit, t = results[name, rule.__name__] = evaluate(rule, limit, scores, weeds, a, b)
            print(f"{name:23}{rule.__name__:11}{over:3} of {len(b)} fields over, {hit:.0%} of weeds hit, threshold {t:.3f}")

    rng, fields, n = np.random.default_rng(0), sorted(split), len(calibrate)
    lost, together = [], []
    for _ in range(1000):
        order = rng.permutation(fields)
        p, f = (evaluate(rule, 0.05, crops, weeds, order[:n], order[n:])[1] for rule in BOTH)
        lost.append(p - f)
        a, b = split_by_block(fields, n, rng)
        together.append([evaluate(rule, 0.05, crops, weeds, a, b)[0] / len(b) for rule in BOTH])
    print("neighbors together     pooled {:.0%} of fields over, per_field {:.0%}".format(*np.mean(together, 0)))

    over, hit, _ = results["main result", "pooled"]
    print(f"\nPooling {'breaks the promise' if over >= 16 else 'was not shown to break the promise'} (cutoff 16).")
    given_up = 100 * np.array([hit - results["main result", "per_field"][1], *np.quantile(lost, [0.025, 0.975])])
    print("The per-field rule gives up {:.0f} points of weeds hit ({:.0f} to {:.0f} over 1,000 new splits).".format(*given_up))
    return results


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) == 3 else sys.exit(__doc__)
