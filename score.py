"""Score a weed detector the way PROTOCOL.md describes.

python score.py data/bboxes/CropAndWeed runs/detect/seed0_scored/labels
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

# Label ids from the dataset's CropOrWeed2 list
CROPS = [*range(1, 14), 15, 18, 24, 26, 27, 94]
WEEDS = [22, *range(29, 40), 41, 42, 44, 45, *range(47, 53), 54, *range(56, 73), *range(74, 82),
         *range(83, 90), 91, 96]
PHOTO = np.array([1920, 1088, 1920, 1088])
SPLIT = Path(__file__).with_name("field_split.csv")


def read_split(path=SPLIT):
    with open(path) as f:
        return {row["field"]: row for row in csv.DictReader(f)}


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
    crops, weeds, every, found = {}, {}, {}, []
    for field, row in split.items():
        photos = [np.zeros((3, 0))]
        for path in labels.glob(f"{field}-*.csv"):
            plants, ids = read_labels(path)
            shots = detections / f"{path.stem}.txt"
            if len(plants):
                found.append(shots.exists())
            photos.append(np.vstack([ids, score_plants(*read_detections(shots), plants)]))
        ids, best, all_shots = np.hstack(photos)
        crop, weed = np.isin(ids, CROPS), np.isin(ids, WEEDS)
        if (crop.sum(), weed.sum()) != (int(row["crops"]), int(row["weeds"])):
            sys.exit(f"Wrong labels for {field}. Use bboxes/CropAndWeed.")
        crops[field], weeds[field], every[field] = best[crop], best[weed], all_shots[crop]
    scores = np.concatenate([*crops.values(), *weeds.values()])
    if np.mean(found) < 0.9 or not 0 < min(scores[scores > 0], default=0) < 0.01:
        sys.exit("Detections are missing. Run predict on every photo in score.txt with conf=0.001.")
    return crops, weeds, every


def nth_highest(scores, share):
    n = int(share * (len(scores) + 1) + 1e-9)
    return np.sort(scores)[-n] if n else np.inf


def pooled(fields, limit):
    return nth_highest(np.concatenate(fields), limit)


def per_field(fields, limit):
    """Each field's own threshold, then one that 90% of new fields stay under (Angelopoulos 2022, sec. 4.2)."""
    return nth_highest([np.sort(f)[-1 - int(limit * len(f) + 1e-9)] for f in fields], 0.10)


def average(fields, limit):
    """Caps the average field, counting the next one as a total loss (Angelopoulos 2022, eq. 4)."""
    scores = np.concatenate(fields)
    share = np.concatenate([np.full(len(f), 1 / len(f)) for f in fields])
    order = np.argsort(-scores)
    allowed = limit * (len(fields) + 1) - 1 + 1e-9
    if allowed < 0:
        return np.inf
    return scores[order][np.searchsorted(np.cumsum(share[order]), allowed, side="right")]


def number(field):
    return int(field[4:])


def block(field):
    """Fields with nearby numbers look alike, so they're kept together 20 at a time."""
    return number(field) // 20


def redraw(fields, rng):
    """Draw whole blocks with replacement."""
    blocks = sorted({block(f) for f in fields})
    return [f for b in rng.choice(blocks, len(blocks)) for f in fields if block(f) == b]


def run(rule, limit, crops, weeds, fields, setters, testers):
    """Crops hit, crops, and share of weeds hit in each test field.

    The threshold comes from the setters outside the field's own block.
    """
    rows = []
    for b in sorted({block(f) for f in fields if f in testers}):
        given = [crops[f] for f in fields if f in setters and block(f) != b]
        t = rule(given, limit) if given else np.inf
        rows += [(np.sum(crops[f] > t), len(crops[f]), np.mean(weeds[f] > t) if len(weeds[f]) >= 10 else np.nan)
                 for f in fields if f in testers and block(f) == b]
    return np.array(rows, float).reshape(-1, 3).T


def mean(values):
    values = values[~np.isnan(values)]
    return values.mean() if len(values) else np.nan


def over(hit, crops, limit):
    """Share of fields over the limit."""
    return mean((hit / crops > limit + 1e-9).astype(float))


def truly_over(hit, crops, limit):
    """Share of fields whose real hit rate is over the limit, from a beta-binomial fit."""
    def misfit(p):
        a, b = np.exp(p)
        return (special.betaln(a, b) - special.betaln(hit + a, crops - hit + b)).sum()
    a, b = np.exp(optimize.minimize(misfit, [-1, 2], method="Nelder-Mead").x)
    return stats.beta.sf(limit, a, b)


BOTH = pooled, per_field


def main(labels, detections, split_file=SPLIT, draws=1000):
    split = read_split(split_file)
    scored = {f: row for f, row in split.items() if row["role"] == "score"}
    crops, weeds, every = load(Path(labels), Path(detections), scored)

    fields = sorted(scored)
    everyone, half = set(fields), len(fields) // 2
    where = lambda column, value: {f for f in fields if scored[f][column] == value}
    trained = [number(f) for f in split if split[f]["role"] == "train"]
    far = {f for f in fields if min(abs(number(f) - n) for n in trained) > 10}
    tests = [
        ("main result", BOTH, over, 0.05, crops, everyone, everyone),
        ("allowing for small samples", BOTH, truly_over, 0.05, crops, everyone, everyone),
        ("diffuse light to sun", BOTH, over, 0.05, crops, where("lighting", "diffuse"), where("lighting", "sunny")),
        ("low field numbers to high", BOTH, over, 0.05, crops, set(fields[:half]), set(fields[half:])),
        *[(f"other crops to {crop}", BOTH, over, 0.05, crops, everyone - where("crop", crop), where("crop", crop))
          for crop in ("maize", "sugar beet", "sunflower", "soy") if where("crop", crop)],
        ("far from training fields", BOTH, over, 0.05, crops, far, far),
        ("2% limit", BOTH, over, 0.02, crops, everyone, everyone),
        ("5% cap on the average", (average,), over, 0.05, crops, everyone, everyone),
        ("every shot counted", BOTH, over, 0.05, every, everyone, everyone),
    ]
    rng = np.random.default_rng(0)
    samples = [fields] + [redraw(fields, rng) for _ in range(draws)]

    results = {}
    print(f"{'':39}{'fields over limit':21}{'weeds hit':21}crops lost, worst tenth")
    for name, rules, measure, limit, scores, setters, testers in tests:
        for rule in rules:
            found = []
            for sample in samples:
                hit, total, weeds_hit = run(rule, limit, scores, weeds, sample, setters, testers)
                worst = np.quantile(hit / total, 0.9) if len(hit) else np.nan
                found.append((measure(hit, total, limit), mean(weeds_hit), worst))
            found = results[name, rule.__name__] = np.array(found)
            low, high = np.nanquantile(found[1:], [0.025, 0.975], axis=0)
            cells = [f"{x:.0%} ({a:.0%} to {b:.0%})" for x, a, b in zip(found[0], low, high)]
            print(f"{name:28}{rule.__name__:11}{cells[0]:21}{cells[1]:21}{cells[2]:21}"
                  + ("promise broken" if low[0] > 0.10 else ""))

    gap = 100 * (results["main result", "pooled"] - results["main result", "per_field"])[:, 1]
    print("\nThe per-field rule hits {:.0f} points fewer weeds ({:.0f} to {:.0f}).".format(
        gap[0], *np.nanquantile(gap[1:], [0.025, 0.975])))
    return results


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) == 3 else sys.exit(__doc__)
