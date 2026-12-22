# Plan

December 22, 2026

A weeding robot fires when its detector is confident enough that a plant is a weed. That threshold is usually set by pooling the crops from past fields. We'll test whether pooling keeps this promise: in at least 90% of new fields, at most 5% of the crops get hit. We'll also test whether a per-field rule keeps it, and how many weeds that costs.

## Already done

A pilot ran a simple classifier on the calibration and test fields. Pooling put 28% of new fields over 5%, against 9% for the per-field rule, but weeds hit dropped from 57% to 34%. No detector has been trained, and this split hasn't been scored.

## Setup

[CropAndWeed](https://doi.org/10.1109/WACV56688.2023.00372) has 264 commercial fields, each visited once. The 136 with at least 20 labeled crops are split at random, 54 for calibration and 82 for testing. Everything else is for training.

The detector is YOLO26m with [ReCal](https://doi.org/10.5281/zenodo.23660902)'s settings, except for 1,280-pixel input. We train it with seeds 0, 1 and 2, and seed 0 is the main result. Nothing is tuned on the 136 fields.

Each weed detection is a shot at its center. It counts for the labeled plant whose box it lands in, or the best match if there are several.

- Pooled: 5% of all calibration crops score above the threshold.
- Per-field ([Duchi 2024](https://doi.org/10.48550/arXiv.2403.16336)): find that threshold in each calibration field, then use the fifth highest of the 54.

## What we'll report

Pooling breaks the promise if 16 or more of the 82 test fields go over 5%. A rule that just keeps the promise would reach 16 in 4% of random splits.

We'll also report these, whatever they show:

- how many weeds the per-field rule gives up, with the range over 1,000 new splits
- a 2% limit, and a 5% cap on the average field
- calibrating in diffuse light and testing in sun
- keeping neighboring fields on the same side of the split
- counting every shot in a crop's box, even one at a weed underneath
- pooling on ReCal's [public predictions](https://doi.org/10.5281/zenodo.23654669)

Changes will be dated here, and anything extra will be called exploratory.
