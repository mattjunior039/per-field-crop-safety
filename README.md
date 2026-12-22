# Per-field crop safety

Can a weeding robot promise to hit at most 5% of the crops in at least 90% of new fields?

This is the [plan](PROTOCOL.md) for finding out with the [CropAndWeed](https://github.com/cropandweed/cropandweed-dataset) photos, plus the script that does the scoring. The plan came before training a detector, but after a pilot on the same fields.

## Run it

Train with crops as class 0 and weeds as class 1, using every field that isn't in `field_split.csv`. Then, for each seed:

```
yolo predict model=seed0.pt source=data/images imgsz=1280 conf=0.001 classes=1 \
    save=False save_txt=True save_conf=True name=seed0
python score.py data/bboxes/CropAndWeed runs/detect/seed0/labels
```

You need numpy and Ultralytics 8.4.176. The plan's ReCal check isn't in the script yet.

## Data

CropAndWeed is free for non-commercial use but can't be reshared, so get it from its own repo. The paper to cite is [Steininger et al. 2023](https://doi.org/10.1109/WACV56688.2023.00372).
