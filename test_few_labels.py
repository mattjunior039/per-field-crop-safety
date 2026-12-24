import numpy as np

import few_labels as few


def made_up(rng, fields=60, photos=12, plants=5):
    """Fields that differ in how weed-like their crops look, two to a block."""
    data = {}
    for i in range(fields):
        level = rng.normal(0, 1)
        look = lambda shift: 1 / (1 + np.exp(-rng.normal(level + shift, 1, plants)))
        data[f"ave-{10 * i:04}"] = [(look(-2), look(1)) for _ in range(photos)]
    return data


def test_marked_photos_are_never_tested():
    crops = np.array([0, 3, 9, 1, 4, 6, 2, 8, 5, 7, 9, 8])
    orders, cuts = few.deal(crops, (0, 1, 5, 20), 50, np.random.default_rng(0))
    for order, cut in zip(orders, cuts):
        assert sorted(order) == list(range(12)) and cut[0] == 0
        marked = [crops[order[:n]].sum() for n in cut]
        assert marked[1] >= 1 and marked[2] >= 5 and marked[3] >= 20
        assert crops[order[:cut[2] - 1]].sum() < 5  # stops as soon as there are enough
        assert crops[order[cut[-1]:]].sum() >= 20


def test_fields_without_enough_crops_are_left_out():
    assert few.deal(np.array([5, 5, 5, 5]), (0, 10), 50, np.random.default_rng(0)) is None


def test_surprise_is_the_share_of_past_crops_at_least_as_weed_like():
    crops = np.array([0.1, 0.2, 0.2, 0.9])
    counts = few.at_least(np.array([0.2, 0.95]), [crops])
    assert counts.tolist() == [[3, 0]]


def test_no_marks_is_the_per_field_rule():
    from score import block, per_field
    data = made_up(np.random.default_rng(1))
    study = few.Study(data, {f: "maize" for f in data}, (0, 20), draws=1)
    result = study.run()
    tested = {f: np.concatenate([data[f][p][0] for p in np.flatnonzero(study.fields[f].test[0])]) for f in study.fields}
    by_hand = [np.mean(tested[f] > per_field([tested[g] for g in tested if block(g) != block(f)], 0.05)) > 0.05 for f in tested]
    assert abs(result["over"][:, 0, 0].sum() - sum(by_hand)) <= 1


def test_the_promise_holds_and_marks_help():
    over, weeds = [], []
    for seed in range(12):
        data = made_up(np.random.default_rng(seed))
        result = few.Study(data, {f: "maize" for f in data}, (0, 5, 20), draws=10).run()
        over.append(result["over"].mean((0, 1)))
        weeds.append(np.nanmean(result["weeds"], (0, 1)))
    over, weeds = np.mean(over, 0), np.mean(weeds, 0)
    assert (over < 0.11).all() and (over > 0.05).all()
    assert weeds[0] < weeds[1] < weeds[2]


def test_weeds_and_losses_match_a_plain_count():
    data = made_up(np.random.default_rng(3), fields=24)
    study = few.Study(data, {f: "maize" for f in data}, (0, 5, 20), draws=3)
    result = study.run()
    name = list(study.fields)[4]
    field, i = study.fields[name], 4
    for r in range(3):
        crops = np.concatenate([data[name][p][0] for p in np.flatnonzero(field.test[r])])
        weeds = np.concatenate([data[name][p][1] for p in np.flatnonzero(field.test[r])])
        past = np.concatenate([c for f in data if few.block(f) != few.block(name) for c, _ in data[f]])
        surprise = lambda s: -np.log((1 + (past >= s[:, None]).sum(1)) / (1 + len(past)))
        for a in range(3):
            line = result["line"][i, r, a]
            assert result["over"][i, r, a] == (np.mean(surprise(crops) > line + 1e-9) > 0.05)
            assert np.isclose(result["weeds"][i, r, a], np.mean(surprise(weeds) > line + 1e-9))


def test_the_whole_comparison_runs(capsys):
    data = made_up(np.random.default_rng(5), photos=16)
    results = few.compare(data, {f: "maize" if i % 3 else "soy" for i, f in enumerate(data)}, redraws=3)
    printed = capsys.readouterr().out
    assert [name for name in results] == ["random photos", "fields with the most crops", "first photos", "new crop"]
    assert printed.count("none marked") == 4 and "45+ crops marked (9 photos)" in printed
