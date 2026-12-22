# Per-field crop safety

Can a weeding robot hit at most 5% of the crops in at least 90% of new fields? This repo tests it on the [CropAndWeed](https://github.com/cropandweed/cropandweed-dataset) photos. The [plan](PROTOCOL.md) came before training, but after a pilot on the same fields.

You need numpy, scipy and Ultralytics 8.4.176. Download the dataset into `data` with its own `setup.py`, then run this for seeds 0, 1 and 2:

```
python prepare.py data
yolo train cfg=train.yaml seed=0 name=seed0
yolo predict model=runs/detect/seed0/weights/last.pt source=data/score.txt imgsz=1280 \
    conf=0.001 max_det=1000 save=False save_txt=True save_conf=True name=seed0_scored
python score.py data/bboxes/CropAndWeed runs/detect/seed0_scored/labels
```

CropAndWeed is for non-commercial use only. The paper to cite is [Steininger et al. 2023](https://doi.org/10.1109/WACV56688.2023.00372).
