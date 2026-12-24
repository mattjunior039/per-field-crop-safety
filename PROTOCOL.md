# Plan

December 22, 2026

A weeding robot fires when its detector is confident enough that a plant is a weed. We want at most 5% of the crops hit in at least 90% of new fields. Trials have called losses of 4% to 5.5% acceptable ([Visentin 2023](https://doi.org/10.1016/j.compag.2023.108270), [Gerhards 2024](https://doi.org/10.1111/wre.12603), [Kimmel 2025](https://doi.org/10.17221/335/2025-PSE)).

We'll compare two ways to set the threshold:

- Pooled (the usual way): 5% of all past crops score above it.
- Per-field: 90% of past fields lose at most 5% ([Angelopoulos 2022](https://doi.org/10.48550/arXiv.2208.02814), [Duchi 2024](https://doi.org/10.48550/arXiv.2403.16336)).

## Setup

- Data: [CropAndWeed](https://doi.org/10.1109/WACV56688.2023.00372). Only fields with at least 20 labeled crops are scored.
- Split: fields with nearby numbers look alike, so blocks of 20 numbers stay together. We train on the experimental field and 8 random blocks, then score the other 100 fields, each block with the threshold set on the rest.
- Detector: YOLO26m with [ReCal](https://doi.org/10.5281/zenodo.23660902)'s settings and 1,280-pixel input. Seed 0 is the main result; 1 and 2 are repeats.

## Results

A rule fails if the 95% interval for its share of fields over 5% is entirely above 10% (blocks redrawn 1,000 times).

The per-field rule should land near 10% by design, so we'll also try both on fields that differ: sun after diffuse light, high field numbers after low, and each main crop after the others.

We'll also report weeds hit, the worst tenth of fields, the other checks in `score.py`, and pooling on ReCal's [public predictions](https://doi.org/10.5281/zenodo.23654669) (YOLO26m, seed 0). Anything else is exploratory.

## So far

In a pilot with a simple classifier on the same fields, pooling put 27% of fields over 5% and the per-field rule 10%, but weeds hit fell from 64% to 40%. The detector has only had short test runs, and this split hasn't been scored.

It replaces the first split, which had 15 pumpkins to learn from and many scored fields next to training ones.

## Follow-up

December 23, 2026. Written after the results, before any numbers for this. We worked the rule out on the pilot's scores.

How many crops would someone have to mark in a new field to win back the weeds the per-field rule gives up?

The more weed-like the marked crops look next to past ones, the higher the threshold goes. Past fields get the same treatment, so 90% of them still lose at most 5% ([Fisch 2021](https://proceedings.mlr.press/v139/fisch21a.html) learns from past tasks in the same way). With nothing marked, it's the per-field rule.

- Rule: a crop's surprise is -log of the share of past crops that score at least as high. A field's hardness is the average surprise of its marked crops and 10 average past crops. The robot fires on surprises above some multiple of the hardness, and past fields set that multiple.
- Amounts: photos are drawn at random until at least 1, 5, 10 or 20 crops are marked. The rest, with at least 20 crops, is the test. 57 fields have enough. In the 41 with the most crops we also try 45, the fewest that could back the promise without past fields.
- Answer: the fewest marked crops at which the rule doesn't fail and hits at least as many weeds as pooling.
- Checks: the first photos, a crop no past field had, and both repeat runs.

## Second follow-up

December 24, 2026. Planned after choosing the clues on 52 of the 100 fields, before scoring the other 48 with them.

Can things the robot already sees win back weeds without breaking the promise?

- Rule: two clues shift each shot's weed confidence. One is how sure the detector is of a crop at the same spot. The other is the plant's size next to the field's typical crop, the median of the crop boxes it's at least 50% sure of. Logistic regression on past fields sets the weights, and the per-field rule sets the threshold.
- Test: the other 48 fields, once. Their thresholds come from each other, always from other blocks. We tried about 50 versions on the first 52.
- Answer: it works if the rule doesn't fail and the 95% interval for the gain in weeds hit is above zero.
- Checks: both repeat runs, a crop no past field had, all 100 fields, and small against large weeds.
