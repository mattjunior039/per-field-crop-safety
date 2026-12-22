from math import comb

import numpy as np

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


def test_cutoff_is_16_of_82():
    """Odds that x test fields beat the fifth highest of 54 calibration fields."""
    odds = [comb(x + 4, 4) * comb(131 - x, 49) / comb(136, 54) for x in range(83)]
    assert sum(odds[16:]) < 0.05 < sum(odds[15:])


def test_split_comes_from_its_seed():
    fields = np.genfromtxt("field_split.csv", delimiter=",", dtype=str, skip_header=1)[:, :2]
    drawn = np.random.default_rng(20261222).permutation(sorted(fields[:, 0]))[:54]
    assert set(fields[fields[:, 1] == "calibrate", 0]) == set(drawn)


def test_neighbors_stay_together():
    fields = [f"ave-{i:04d}" for i in range(0, 200, 2)]
    a, b = score.split_by_block(fields, 54, np.random.default_rng(0))
    assert sorted(a + b) == fields and not {f[:-1] for f in a} & {f[:-1] for f in b}


def test_mistaking_5_of_20_crops_puts_a_field_over(tmp_path):
    crops = [(10 + 90 * i, 100, 70 + 90 * i, 160) for i in range(20)]
    weeds = [(10 + 90 * i, 400, 40 + 90 * i, 430) for i in range(10)]
    split = "field,role,crops,weeds,lighting\n"
    for i in range(11):
        field = f"ave-{10 * i:04d}"
        labels = [(*b, 1, 0, 0) for b in crops] + [(*b, 87, 0, 0) for b in weeds]
        shots = [(weeds[0], 0.001)] + [(w, 0.9) for w in weeds[1:]] + [(c, 0.95) for c in crops[:5] if i == 10]
        (tmp_path / f"{field}-0001.csv").write_text("".join(",".join(map(str, x)) + "\n" for x in labels))
        (tmp_path / f"{field}-0001.txt").write_text("".join(
            f"1 {(l + r) / 3840} {(t + b) / 2176} {(r - l) / 1920} {(b - t) / 1088} {c}\n" for (l, t, r, b), c in shots))
        split += f"{field},{'calibrate,20,10,diffuse' if i < 9 else 'test,20,10,sunny'}\n"
    (tmp_path / "split.csv").write_text(split)
    results = score.main(tmp_path, tmp_path, tmp_path / "split.csv")
    assert results["main result", "per_field"][:2] == (1, 1)  # one field over, every weed hit
