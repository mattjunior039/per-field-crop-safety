from collections import Counter

import numpy as np
import pytest

import score


def test_shot_counts_for_the_best_match():
    crop, weed = [0, 0, 100, 100], [40, 40, 60, 60]  # the weed grows under the crop
    plants = np.array([crop, weed], float)
    best, every = score.score_plants(np.array([weed], float), np.array([0.9]), plants)
    assert best.tolist() == [0, 0.9] and every.tolist() == [0.9, 0.9]
    best, _ = score.score_plants(np.array([crop], float), np.array([0.9]), plants)
    assert best.tolist() == [0.9, 0]  # crop mistaken for a weed


def test_reads_weeds_from_yolo_files(tmp_path):
    (tmp_path / "a.txt").write_text("1 0.5 0.5 0.1 0.25 0.8\n0 0.5 0.5 0.1 0.25 0.9\n")
    boxes, conf = score.read_detections(tmp_path / "a.txt")
    assert boxes.tolist() == [[864, 408, 1056, 680]] and conf.tolist() == [0.8]


def test_thresholds():
    assert score.pooled([np.arange(1, 2001), np.arange(2001, 4765)], 0.05) == 4527  # 5% of 4,764 crops
    fields = [np.array([1, i / 100] + [0] * 18) for i in range(1, 55)]
    assert score.per_field(fields, 0.05) == 0.50  # fifth highest of 54
    assert score.average(np.arange(1, 781).reshape(39, 20), 0.05) == 760
    assert score.average([np.arange(20)] * 18, 0.05) == np.inf  # too few fields for a 5% cap


def test_training_blocks_come_from_the_seed():
    """8 of the 30 blocks, redrawn until they hold a fifth to a third of every crop's fields."""
    split = score.read_split()
    big = [f for f in split if int(split[f]["crops"]) >= 20]
    total = Counter(split[f]["crop"] for f in big)
    blocks = sorted({score.block(f) for f in split})
    assert len(split) == 264 and len(blocks) == 30
    rng = np.random.default_rng(20261222)
    while True:
        drawn = set(rng.permutation(blocks)[:8])
        taught = Counter(split[f]["crop"] for f in big if score.block(f) in drawn)
        if all(n / 5 <= taught[crop] <= n / 3 for crop, n in total.items()):
            break
    for f, row in split.items():
        assert row["role"] == ("train" if score.block(f) in drawn else "score" if f in big else "unused")


def test_neighbors_never_set_a_fields_threshold():
    fields = ["ave-0001", "ave-0019", "ave-0020", "ave-0041"]
    crops = {f: np.full(20, score.block(f)) for f in fields}
    used = []
    score.run(lambda given, _: used.append([c[0] for c in given]) or np.inf, 0.05, crops, crops, fields,
              set(fields), set(fields))
    assert used == [[1, 2], [0, 0, 2], [0, 0, 1]]


def test_redraws_keep_blocks_whole():
    fields = [f"ave-{i:04d}" for i in range(0, 200, 7)]
    copies = Counter(score.redraw(fields, np.random.default_rng(0)))
    assert max(copies.values()) > 1
    for b in {score.block(f) for f in fields}:
        assert len({copies[f] for f in fields if score.block(f) == b}) == 1


def test_chance_alone_puts_no_field_truly_over():
    crops = np.full(400, 25)
    hit = np.random.default_rng(0).binomial(25, 0.03, 400)  # every field really loses 3%
    assert score.over(hit, crops, 0.05) > 0.1 and score.truly_over(hit, crops, 0.05) < 0.02


@pytest.fixture
def data(tmp_path):
    """11 fields in 11 blocks. The detector takes 5 of the last field's 20 crops for weeds."""
    crops = [(10 + 90 * i, 100, 70 + 90 * i, 160) for i in range(20)]
    weeds = [(10 + 90 * i, 400, 40 + 90 * i, 430) for i in range(10)]
    split = "field,role,crop,crops,weeds,lighting\nave-0300,train,maize,20,10,sunny\nave-0301,unused,,0,3,sunny\n"
    for i in range(11):
        field = f"ave-{20 * i:04d}"
        labels = [(*b, 1, 0, 0) for b in crops] + [(*b, 87, 0, 0) for b in weeds]
        shots = [(weeds[0], 0.001)] + [(w, 0.9) for w in weeds[1:]] + [(c, 0.95) for c in crops[:5] if i == 10]
        (tmp_path / f"{field}-0001.csv").write_text("".join(",".join(map(str, x)) + "\n" for x in labels))
        (tmp_path / f"{field}-0001.txt").write_text("".join(
            f"1 {(l + r) / 3840} {(t + b) / 2176} {(r - l) / 1920} {(b - t) / 1088} {c}\n"
            for (l, t, r, b), c in shots))
        split += f"{field},score,{'maize' if i < 8 else 'soy'},20,10,{'diffuse' if i < 9 else 'sunny'}\n"
    (tmp_path / "split.csv").write_text(split)
    return tmp_path


def test_only_the_bad_field_goes_over(data):
    results = score.main(data, data, data / "split.csv", draws=20)
    # Fields over the limit, weeds hit, and crops lost in the worst tenth of fields.
    # Once the bad field helps set the threshold, the per-field rule stops firing at 0.9.
    assert np.allclose(results["main result", "pooled"][0], [1 / 11, 1, 0])
    assert np.allclose(results["main result", "per_field"][0], [1 / 11, 1 / 11, 0])
    assert np.allclose(results["diffuse light to sun", "per_field"][0], [1 / 2, 1, 0.225])


def test_stops_if_predict_was_cut_short(data):
    for i in (0, 20):
        (data / f"ave-{i:04d}-0001.txt").unlink()
    with pytest.raises(SystemExit):
        score.main(data, data, data / "split.csv", draws=1)
