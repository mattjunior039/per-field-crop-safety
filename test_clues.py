import numpy as np

import clues


def box(x, y, size):
    return [x - size / 2, y - size / 2, x + size / 2, y + size / 2]


def test_clues_by_hand():
    weed_boxes, weed_conf = np.array([box(100, 100, 40), box(500, 500, 20)]), np.array([0.8, 0.6])
    crop_boxes, crop_conf = np.array([box(100, 100, 80), box(105, 100, 50)]), np.array([0.3, 0.7])
    found = clues.look(weed_boxes, weed_conf, crop_boxes, crop_conf, typical=40)
    logit = lambda p: np.log(p / (1 - p))
    assert np.allclose(found[0], [logit(0.8), logit(0.7), 0])  # the surer crop box there, and typical size
    assert np.allclose(found[1], [logit(0.6), logit(clues.FLOOR), np.log(0.5)])  # no crop there, half the size


def made_up(rng, name, plants=40):
    """Crops and weeds the detector is equally sure are weeds. Only size and crop confidence differ."""
    kind = np.repeat([1, 2], plants)
    sure = rng.normal(0, 1, 2 * plants)
    crop = np.where(kind == 1, 1, -3) + rng.normal(0, 1, 2 * plants)
    size = np.where(kind == 1, 0, -1) + rng.normal(0, 0.3, 2 * plants)
    return clues.Field(name, "maize", np.c_[sure, crop, size], np.arange(2 * plants), kind)


def fields(seed=0, n=40):
    rng = np.random.default_rng(seed)
    return [made_up(rng, f"ave-{10 * i:04}") for i in range(n)]


def test_the_weights_favor_small_plants_that_do_not_look_like_crops():
    data = fields()
    weights = clues.fit(data)
    assert weights.crop < 0 and weights.size < 0
    crops, weeds = data[0].scores(weights)
    assert np.mean(weeds > np.max(crops)) > 0.9
    crops, weeds = data[0].scores(None)  # weed confidence alone can't tell them apart
    assert np.mean(weeds > np.max(crops)) < 0.2


def test_a_field_never_helps_set_its_own_threshold():
    data = fields()
    before = clues.run(data, data, data)
    for f in data[:2]:  # the first block: swap its crops and weeds
        f.kind = 3 - f.kind
    after = clues.run(data, data, data)
    assert [r.threshold for r in before[:2]] == [r.threshold for r in after[:2]]
    assert before[5].threshold != after[5].threshold


def test_new_crop_leaves_that_crop_out():
    data = fields()
    for f in data[10:20]:
        f.crop = "soy"
    before = clues.run(data, data, data, new_crop=True)
    for f in data[14:20]:
        f.kind = 3 - f.kind
    after = clues.run(data, data, data, new_crop=True)
    assert before[10].threshold == after[10].threshold and before[0].threshold != after[0].threshold


def test_keeps_the_promise_and_finds_the_weeds():
    over, plain, both = [], [], []
    for seed in range(8):
        data = fields(seed)
        results = clues.run(data, data, data)
        over.append(np.mean([r.over for r in results]))
        both.append(np.mean([r.weeds for r in results]))
        plain.append(np.mean([r.weeds for r in clues.run(data, data, data, use=False)]))
    assert np.mean(over) < 0.13 and np.mean(both) > 0.8 > 0.3 > np.mean(plain)
