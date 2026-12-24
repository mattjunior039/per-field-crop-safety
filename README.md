# Per-field crop safety

Can a weeding robot hit at most 5% of the crops in at least 90% of new fields? This repo tests it on the [CropAndWeed](https://github.com/cropandweed/cropandweed-dataset) photos. The [plan](PROTOCOL.md) came before training, but after a pilot on the same fields.

## Results

The usual threshold, pooled over past fields, doesn't manage it: 26 of 100 new fields lost more than 5% of their crops. A per-field threshold kept it to 10, but hit 10% of the weeds instead of 32%. Two repeat runs agree. In harder tests, the per-field threshold failed on sunflower, where 5 of 13 fields went over.

Marking about 20 crops in the new field first (four photos) helps. In the 57 fields with enough crops, weeds hit went from 6% to 21%, and 9% of fields lost more than 5% of their crops. The threshold still has to use past fields: set on the marked crops alone, it failed.

Two clues the robot already has also help, with nothing to mark: how sure the detector is of a crop at the same spot, and how big the plant is next to the field's typical crop. On 48 fields kept aside for this test, weeds hit went from 7% to 25%. That put 9 fields over the limit instead of 7, and the repeat runs had 4 and 2. The gain is all in small weeds.

![Results](results.png)

A rule fails a test when its whole 95% interval is above 10%.

## Run it

You need numpy and scipy, but no GPU. Download the dataset into `data` with its own `setup.py`. The boxes our detector drew in the 100 fields are in `detections.tgz`, so you don't have to train it:

```
tar xzf detections.tgz
python score.py data/bboxes/CropAndWeed detections/seed0
python few_labels.py data/bboxes/CropAndWeed detections/seed0
python clues.py data/bboxes/CropAndWeed detections/seed0
```

Seeds 1 and 2 are the repeat runs. `recal_check.py` tries pooling on [ReCal](https://doi.org/10.5281/zenodo.23654669)'s detections, and also needs Pillow.

To train the detector yourself, install Ultralytics 8.4.176 and run this for seeds 0, 1 and 2. Each run takes about 8 hours on an NVIDIA L40S. Then use `runs/detect/seed0_scored/labels` in place of `detections/seed0`.

```
python prepare.py data
yolo train cfg=train.yaml seed=0 name=seed0
yolo predict model=runs/detect/seed0/weights/last.pt source=data/score.txt imgsz=1280 \
    conf=0.001 max_det=1000 save=False save_txt=True save_conf=True name=seed0_scored
```

CropAndWeed and our detections are for non-commercial use only. For the dataset, cite [Steininger et al. 2023](https://doi.org/10.1109/WACV56688.2023.00372).
