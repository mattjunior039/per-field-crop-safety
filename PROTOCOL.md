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
