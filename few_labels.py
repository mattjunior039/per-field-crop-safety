"""How many marked crops does a new field need? The follow-up in PROTOCOL.md.

python few_labels.py data/bboxes/CropAndWeed runs/detect/seed0_scored/labels
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

from score import CROPS, WEEDS, block, nth_highest, number, read_detections, read_labels, read_split, score_plants

LIMIT, ALLOWED = 0.05, 0.10  # at most 10% of fields may lose more than 5% of their crops
MIX = 10  # average past crops mixed into a field's hardness


def read_photos(labels, detections, field):
    """The scores of the crops and of the weeds in each of a field's photos, in order."""
    photos = []
    for path in sorted(Path(labels).glob(f"{field}-*.csv"), key=lambda p: int(p.stem.split("-")[2])):
        plants, ids = read_labels(path)
        best, _ = score_plants(*read_detections(Path(detections) / f"{path.stem}.txt"), plants)
        photos.append((best[np.isin(ids, CROPS)], best[np.isin(ids, WEEDS)]))
    return photos


def deal(crops, amounts, draws, rng):
    """Put a field's photos in random orders, and say how many get marked to reach each amount of crops.

    The photos left after the largest amount are the test. Fields that can't leave 20 crops there are out.
    """
    orders, cuts = [], []
    for tries in range(1, 2 * draws + 1):
        order = rng.permutation(len(crops)) if rng else np.arange(len(crops))
        cut = np.searchsorted(np.cumsum(crops[order]), amounts) + (np.array(amounts) > 0)
        if crops[order[cut[-1]:]].sum() >= 20:
            orders.append(order)
            cuts.append(cut)
        if len(orders) == draws:
            return (orders, cuts) if draws >= 0.95 * tries else None


def at_least(scores, groups):
    """How many crops in each group score at least this high."""
    return np.array([len(g) - np.searchsorted(np.sort(g), scores) for g in groups], float)


def prepare(photos, amounts, draws, rng):
    counts = np.array([len(crops) for crops, _ in photos])
    dealt = deal(counts, amounts, draws, rng)
    if not dealt:
        return None
    f = SimpleNamespace(crops=np.concatenate([c for c, _ in photos]), photo=np.repeat(np.arange(len(photos)), counts))
    place = np.argsort(dealt[0], axis=1)  # each photo's place in each order
    f.marked = (place[:, None] < np.array(dealt[1])[:, :, None]).astype(float)
    f.test = place >= np.array(dealt[1])[:, -1:]
    f.n = f.marked @ counts
    f.own = []  # the crop whose score is the lowest safe threshold on the test photos
    for test in f.test:
        crops = np.flatnonzero(test[f.photo])
        f.own.append(crops[np.argsort(-f.crops[crops], kind="stable")[int(LIMIT * len(crops) + 1e-9)]])
    weeds = np.concatenate([w for _, w in photos])
    order = np.argsort(-weeds, kind="stable")
    f.weeds, f.enough = weeds[order], len(weeds) >= 10
    tested = f.test[:, np.repeat(np.arange(len(photos)), [len(w) for _, w in photos])[order]]
    f.top = np.pad(np.cumsum(tested, 1), ((0, 0), (1, 0)))  # test weeds among the k highest
    return f


class Study:
    def __init__(self, photos, crop_of, amounts, draws=100, in_order=False):
        names = sorted(photos)
        rng = lambda name: None if in_order else np.random.default_rng(number(name))
        ready = {n: prepare(photos[n], amounts, 1 if in_order else draws, rng(n)) for n in names}
        self.fields = {n: f for n, f in ready.items() if f}
        self.cells = sorted({(block(n), crop_of[n]) for n in names})
        self.block, self.crop = (np.array(x) for x in zip(*self.cells))
        crops = {n: np.concatenate([c for c, _ in photos[n]]) for n in names}
        inside = [[n for n in names if (block(n), crop_of[n]) == cell] for cell in self.cells]
        groups = [np.concatenate([crops[n] for n in cell]) for cell in inside]
        self.size, self.pool = np.array([len(g) for g in groups], float), np.concatenate(groups)
        self.of = np.repeat(np.arange(len(groups)), self.size.astype(int))
        self.higher = at_least(self.pool, groups)
        start = dict(zip([n for cell in inside for n in cell],
                         np.cumsum([0] + [len(crops[n]) for cell in inside for n in cell])))
        for n, f in self.fields.items():
            f.cell, f.name = self.cells.index((block(n), crop_of[n])), n
            f.slice, f.own_at = slice(start[n], start[n] + len(f.crops)), start[n] + np.array(f.own)
            f.weeds_higher = at_least(f.weeds, groups)

    def hardness(self, f, surprise, typical):
        """Average surprise of a field's marked crops, mixed with some average past crops."""
        seen = f.marked @ np.bincount(f.photo, surprise[f.slice], f.marked.shape[2])
        return (MIX * typical + seen) / (MIX + f.n)

    def run(self, copies=None, new_crop=False):
        """Set each field's threshold on the fields in other blocks, and with other crops if new_crop."""
        copies = np.ones(len(self.cells)) if copies is None else copies
        fields = list(self.fields.values())
        shape = len(fields), *fields[0].n.shape
        out = {k: np.full(shape, np.nan) for k in ("over", "weeds", "line")}
        usual = {k: np.full(shape[:2], np.nan) for k in ("over", "weeds")}

        def look(past):
            """Surprise: -log of the share of past crops that score at least as high."""
            surprise = np.log(1 + past @ self.size) - np.log(1 + past @ self.higher)
            return surprise, (past[self.of] * surprise).sum() / (past @ self.size)

        def shoot(f, past, line):
            """Over the limit or not, and the share of weeds hit, if every surprise above the line is shot."""
            total = np.log(1 + past @ self.size)
            over = total - np.log(1 + past @ self.higher[:, f.own_at]) > line.T + 1e-9
            weeds = np.log(1 + past @ f.weeds_higher) - total  # minus the surprise, so it rises
            hit = np.searchsorted(weeds, -(line + 1e-9))
            hits = np.take_along_axis(f.top, hit.reshape(len(f.top), -1), 1).reshape(hit.shape)
            tested = f.top[:, -1].reshape(-1, *[1] * (line.ndim - 1))
            return over.T, np.where(f.enough & (tested > 0), hits / np.maximum(tested, 1), np.nan)

        for b, crop in sorted({(self.block[f.cell], self.crop[f.cell] if new_crop else "") for f in fields}):
            past = copies * (self.block != b) * (self.crop != crop)
            setters, needs = [f for f in fields if past[f.cell]], []
            looks = {c: look(past * (self.block != c)) for c in {self.block[f.cell] for f in setters}}
            for f in setters:  # treat each past field as if it were new
                surprise, typical = looks[self.block[f.cell]]
                needs.append(surprise[f.own_at][:, None] / self.hardness(f, surprise, typical))
            weight = np.array([past[f.cell] for f in setters])
            spare = (ALLOWED * (weight.sum() + 1) - 1) * shape[1]
            level = np.full(shape[2], np.inf)
            for a in range(shape[2]) if spare >= 0 else ():
                need = np.array([n[:, a] for n in needs]).ravel()
                order = np.argsort(-need)
                level[a] = need[order][np.searchsorted(np.cumsum(np.repeat(weight, shape[1])[order]), spare + 1e-9, side="right")]
            surprise, typical = look(past)
            total = past @ self.size
            pooled = -np.log((int(LIMIT * (total + 1) + 1e-9) + 0.5) / (1 + total))
            for i, f in enumerate(fields):
                if self.block[f.cell] == b and (not new_crop or self.crop[f.cell] == crop):
                    out["line"][i] = level * self.hardness(f, surprise, typical)
                    out["over"][i], out["weeds"][i] = shoot(f, past, out["line"][i])
                    usual["over"][i], usual["weeds"][i] = shoot(f, past, np.full(shape[1], pooled))
        return {**out, "pooled_over": usual["over"], "pooled_weeds": usual["weeds"]}

    def alone(self, choose):
        """The same, with the threshold chosen from the marked crops only."""
        over, weeds = (np.full((len(self.fields), *next(iter(self.fields.values())).n.shape), np.nan) for _ in range(2))
        for i, f in enumerate(self.fields.values()):
            for r, a in np.ndindex(f.n.shape):
                t = choose(f.crops[f.marked[r, a][f.photo] > 0], f.crops[f.own[r]])
                over[i, r, a] = f.crops[f.own[r]] > t
                if f.enough and f.top[r, -1]:
                    weeds[i, r, a] = f.top[r, np.searchsorted(-f.weeds, -t)] / f.top[r, -1]
        return {"over": over, "weeds": weeds}


def usual(marks, own):
    return nth_highest(marks, LIMIT) if len(marks) else np.inf


def sure(marks, own):
    """90% sure from the marked crops alone, if they're independent. Takes at least 45."""
    n = int((stats.binom.cdf(np.arange(len(marks)), len(marks), LIMIT) <= ALLOWED).sum())
    return np.sort(marks)[-n] if n else np.inf


def best(marks, own):
    return own


def average(shares, weight):
    """Average over a field's draws, then over fields. Fields with no weeds to test are skipped."""
    seen = ~np.isnan(shares)
    each = np.where(seen, shares, 0).sum(1) / np.maximum(seen.sum(1), 1)
    return np.average(each, axis=0, weights=weight[:, None] * seen.any(1))


def summary(result, weight):
    return average(result["over"], weight), average(result["weeds"], weight)


def compare(photos, crop_of, redraws=1000):
    """Print each test's table. The intervals redraw whole blocks of fields, as score.py does."""
    some, more = (0, 1, 5, 10, 20), (0, 1, 5, 10, 20, 45)
    tests = [("random photos", some, {}, {}), ("fields with the most crops", more, {}, {}),
             ("first photos", some, {"in_order": True}, {}), ("new crop", some, {}, {"new_crop": True})]
    results = {}
    for name, amounts, setup, options in tests:
        study = Study(photos, crop_of, amounts, **setup)
        cell = np.array([f.cell for f in study.fields.values()])
        alone = {f"{amounts[-1]}+ alone, usual way": study.alone(usual), f"{amounts[-1]}+ alone, 90% sure": study.alone(sure),
                 "each field's own best": study.alone(best)}
        blocks, place = np.unique(study.block, return_inverse=True)
        rng, found = np.random.default_rng(0), []
        for i in range(redraws + 1):
            drawn = np.bincount(np.searchsorted(blocks, rng.choice(blocks, len(blocks))), minlength=len(blocks)) if i else np.ones(len(blocks))
            copies = drawn[place].astype(float)
            if not copies[cell].any():
                continue
            result, weight = study.run(copies, **options), copies[cell]
            found.append({"marked": summary(result, weight),
                          "pooled": summary({k: result[f"pooled_{k}"][:, :, None] for k in ("over", "weeds")}, weight),
                          **{k: summary(v, weight) for k, v in alone.items()}})
        results[name] = study, found

        photos_used = np.median([f.marked.sum(2) for f in study.fields.values()], (0, 1))
        rows = [(f"{n}+ crops marked ({p:.0f} photo{'s' if p > 1 else ''})" if n else "none marked", "marked", a)
                for a, (n, p) in enumerate(zip(amounts, photos_used))] + [(k, k, -1) for k in ("pooled", *alone)]
        print(f"\n{name}, {len(study.fields)} fields\n{'':34}{'fields over limit':21}weeds hit")
        for label, key, a in rows:
            values = np.array([[row[key][m][a] for m in (0, 1)] for row in found])
            low, high = np.nanquantile(values[1:], [0.025, 0.975], axis=0)
            cells = [f"{x:.0%} ({a:.0%} to {b:.0%})" for x, a, b in zip(values[0], low, high)]
            print(f"{label:34}{cells[0]:21}{cells[1]:21}" + ("promise broken" if low[0] > ALLOWED else ""))
    return results


def main(labels, detections):
    split = {f: row for f, row in read_split().items() if row["role"] == "score"}
    return compare({f: read_photos(labels, detections, f) for f in split}, {f: row["crop"] for f, row in split.items()})


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) == 3 else sys.exit(__doc__)
