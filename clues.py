"""Can what the robot already sees win back weeds? The second follow-up in PROTOCOL.md.

python clues.py data/bboxes/CropAndWeed runs/detect/seed0_scored/labels
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import optimize, special

from score import CROPS, PHOTO, WEEDS, block, nth_highest, read_labels, read_split

LIMIT, ALLOWED = 0.05, 0.10  # at most 10% of fields may lose more than 5% of their crops
SURE = 0.5  # crop boxes at least this sure give the field's typical crop size
FLOOR = 5e-4  # crop confidence where there's no crop box
FIRST_HALF = {6, 7, 12, 15, 16, 17, 18, 21, 27, 28}  # the blocks we chose the clues on


@dataclass
class Field:
    name: str
    crop: str
    clues: np.ndarray  # a row per shot: weed confidence, crop confidence there, size against the typical crop
    plant: np.ndarray  # the plant each shot hits, or -1
    kind: np.ndarray  # each plant: 1 crop, 2 weed, 0 unidentified
    large: np.ndarray = None  # each plant: is it larger than the field's median crop?

    def scores(self, weights):
        """Every plant's highest score. Without weights, that's the weed confidence alone."""
        score = self.clues[:, 0]
        if weights:
            score = score + weights.crop * (self.clues[:, 1] - weights.middle[1]) \
                + weights.size * np.nan_to_num(self.clues[:, 2] - weights.middle[2])
        best, hit = np.full(len(self.kind), -np.inf), self.plant >= 0
        np.maximum.at(best, self.plant[hit], score[hit])
        return best[self.kind == 1], best[self.kind == 2]


def look(weed_boxes, weed_conf, crop_boxes, crop_conf, typical):
    """What the robot sees at each shot: weed confidence, the surest crop box there, and the plant's size."""
    at = (weed_boxes[:, None, :2] + weed_boxes[:, None, 2:]) / 2
    there = ((crop_boxes[:, :2] <= at) & (at <= crop_boxes[:, 2:])).all(-1)
    crop = np.where(there, crop_conf, FLOOR).max(1, initial=FLOOR)
    logit = lambda p: special.logit(np.clip(p, FLOOR, 1 - FLOOR))
    return np.c_[logit(weed_conf), logit(crop), np.clip(np.log(size(weed_boxes) / typical), -3, 3)]


def size(boxes):
    return np.sqrt(np.maximum((boxes[:, 2:] - boxes[:, :2]).prod(1), 1))


def aim(shots, plants):
    """The plant each shot hits, matched as in score.py, or -1."""
    if not len(shots) or not len(plants):
        return np.full(len(shots), -1)
    s, p = shots[:, None], plants[None]
    at = (s[..., :2] + s[..., 2:]) / 2
    inside = ((p[..., :2] <= at) & (at <= p[..., 2:])).all(-1)
    shared = np.clip(np.minimum(s[..., 2:], p[..., 2:]) - np.maximum(s[..., :2], p[..., :2]), 0, None).prod(-1)
    area = (s[..., 2:] - s[..., :2]).prod(-1) + (p[..., 2:] - p[..., :2]).prod(-1)
    match = np.where(inside, shared / (area - shared + 1e-9), -1)
    return np.where(inside.any(1), match.argmax(1), -1)


def read_boxes(path):
    """Every box, its confidence, and whether it's a weed box."""
    rows = np.array([line.split() for line in path.read_text().splitlines()] if path.exists() else [], float).reshape(-1, 6)
    middle, half = rows[:, 1:3], rows[:, 3:5] / 2
    return np.hstack([middle - half, middle + half]) * PHOTO, rows[:, 5], rows[:, 0] == 1


def read_field(labels, detections, name, crop):
    paths = sorted(Path(labels).glob(f"{name}-*.csv"))
    seen = [read_boxes(Path(detections) / f"{p.stem}.txt") for p in paths]
    sure = np.concatenate([size(b[~weed & (conf >= SURE)]) for b, conf, weed in seen])
    typical = np.median(sure) if len(sure) >= 3 else np.nan
    clues, plant, kind, sizes = [np.zeros((0, 3))], [], [], []
    for path, (boxes, conf, weed) in zip(paths, seen):
        plants, ids = read_labels(path)
        hit = aim(boxes[weed], plants)
        plant.append(np.where(hit < 0, -1, hit + sum(map(len, kind))))
        kind.append(np.where(np.isin(ids, CROPS), 1, np.where(np.isin(ids, WEEDS), 2, 0)))
        sizes.append(size(plants))
        if weed.any():
            clues.append(look(boxes[weed], conf[weed], boxes[~weed], conf[~weed], typical))
    kind, sizes = np.concatenate(kind), np.concatenate(sizes)
    return Field(name, crop, np.concatenate(clues), np.concatenate(plant).astype(int), kind, sizes > np.median(sizes[kind == 1]))


def fit(fields):
    """Logistic regression of weed against crop, on each plant's surest shot. Every field counts the same.

    Weed confidence keeps its own scale. The two clues only shift it.
    """
    x, y, w = [], [], []
    for f in fields:
        hit = np.flatnonzero(f.plant >= 0)
        hit = hit[np.argsort(-f.clues[hit, 0], kind="stable")]
        top = hit[np.unique(f.plant[hit], return_index=True)[1]]
        for kind, least in ((1, 1), (2, 10)):
            rows = f.clues[top[f.kind[f.plant[top]] == kind]]
            x.append(rows)
            y.append(np.full(len(rows), 1 if kind == 2 else -1))
            w.append(np.full(len(rows), 1 / max(np.sum(f.kind == kind), least)))
    x, y, w = np.concatenate(x), np.concatenate(y), np.concatenate(w) / sum(map(np.sum, w))
    middle, spread = np.nanmean(x, 0), np.nanstd(x, 0)
    design = np.c_[np.ones(len(x)), np.nan_to_num((x - middle) / spread)]

    def loss(b):
        margin = y * (design @ b)
        return w @ np.logaddexp(0, -margin), -(w * y * special.expit(-margin)) @ design

    b = optimize.minimize(loss, np.zeros(4), jac=True).x[1:] / spread
    return SimpleNamespace(crop=b[1] / max(b[0], 0.05), size=b[2] / max(b[0], 0.05), middle=middle)


def prepare(test, setters, past, use=True, new_crop=False):
    """Everything each group of test fields needs. A group shares a block, and a crop for new_crop.

    Weights for a test field come from past fields in other blocks. Setters are treated as if they were new,
    so their weights leave out their own block too.
    """
    fitted = {}

    def weights(crop, *blocks):
        key = crop, frozenset(blocks)
        if use and key not in fitted:
            fitted[key] = fit([f for f in past if block(f.name) not in blocks and f.crop != crop])
        return fitted.get(key)

    groups = {}
    for f in test:
        groups.setdefault((block(f.name), f.crop if new_crop else None), []).append(f)
    for (b, crop), fields in groups.items():
        others = [g for g in setters if block(g.name) != b and g.crop != crop]
        crops = [g.scores(weights(crop, b, block(g.name)))[0] for g in others]
        own = np.array([np.sort(c)[-1 - int(LIMIT * len(c) + 1e-9)] for c in crops])
        yield SimpleNamespace(block=b, own=own, crops=crops, blocks=np.array([block(g.name) for g in others]),
                              fields=fields, scores=[f.scores(weights(crop, b)) for f in fields])


def apply(groups, copies=None, pool=False):
    """Set each group's threshold and see what it does. copies: how often each block was drawn."""
    results = []
    for g in groups:
        times = np.array([1 if copies is None else copies[b] for b in g.blocks])
        if pool:
            t = nth_highest(np.concatenate([np.tile(c, n) for c, n in zip(g.crops, times)] or [[]]), LIMIT)
        else:
            t = nth_highest(np.repeat(g.own, times), ALLOWED)
        for f, (crops, weeds) in zip(g.fields, g.scores):
            lost = np.mean(crops > t)
            results.append(SimpleNamespace(
                name=f.name, crop=f.crop, threshold=t, lost=lost, over=lost > LIMIT + 1e-9, hit=weeds > t,
                weeds=np.mean(weeds > t) if len(weeds) >= 10 else np.nan, copies=1 if copies is None else copies[g.block]))
    return results


def run(test, setters, past, use=True, new_crop=False):
    done = {r.name: r for r in apply(list(prepare(test, setters, past, use, new_crop)))}
    return [done[f.name] for f in test]


def summary(results):
    """Share of fields over the limit, and average share of weeds hit."""
    copies, over, weeds = (np.array([getattr(r, k) for r in results], float) for k in ("copies", "over", "weeds"))
    has = ~np.isnan(weeds) & (copies > 0)
    return np.average(over, weights=copies), np.average(weeds[has], weights=copies[has]) if has.any() else np.nan


def compare(test, setters, past, new_crop=False, redraws=1000):
    """Weed confidence alone against the two clues, with intervals from redrawing whole blocks of fields."""
    alone, both = (list(prepare(test, setters, past, use, new_crop)) for use in (False, True))
    blocks, rng, rows = sorted({block(f.name) for f in [*test, *setters]}), np.random.default_rng(0), []
    for i in range(redraws + 1):
        drawn = rng.choice(blocks, len(blocks))
        copies = {b: int(np.sum(drawn == b)) for b in blocks} if i else dict.fromkeys(blocks, 1)
        if not any(copies[block(f.name)] for f in test):
            continue
        rows.append([summary(apply(alone, copies)), summary(apply(both, copies)), summary(apply(alone, copies, pool=True))])
    return np.array(rows)


def show(title, rows):
    low, high = np.nanquantile(rows[1:], [0.025, 0.975], axis=0)
    print(f"\n{title}\n{'':26}{'fields over limit':21}weeds hit")
    for i, name in enumerate(["weed confidence alone", "with the two clues", "pooled"]):
        cells = [f"{rows[0, i, m]:.0%} ({low[i, m]:.0%} to {high[i, m]:.0%})" for m in (0, 1)]
        print(f"{name:26}{cells[0]:21}{cells[1]:21}" + ("promise broken" if low[i, 0] > ALLOWED else ""))
    gain = rows[:, 1, 1] - rows[:, 0, 1]
    print("The two clues gain {:.0f} points of weeds ({:.0f} to {:.0f}).".format(100 * gain[0], *100 * np.nanquantile(gain[1:], [0.025, 0.975])))


def main(labels, detections):
    split = {f: row for f, row in read_split().items() if row["role"] == "score"}
    every = [read_field(labels, detections, f, row["crop"]) for f, row in split.items()]
    half = [f for f in every if block(f.name) not in FIRST_HALF]
    show(f"test half, {len(half)} fields", compare(half, half, every))
    show("test half, crop no past field had", compare(half, half, every, new_crop=True))
    show("all 100 fields, half of them used to choose the clues", compare(every, every, every))
    hits = [(r.hit, f.large[f.kind == 2]) for f, r in zip(half, run(half, half, every)) if np.sum(f.kind == 2) >= 10]
    for name, big in (("smaller", False), ("larger", True)):
        share = [np.mean(hit[large == big]) for hit, large in hits if np.any(large == big)]
        print(f"Weeds {name} than the field's median crop: {np.mean(share):.0%} hit ({len(share)} fields)")


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) == 3 else sys.exit(__doc__)
