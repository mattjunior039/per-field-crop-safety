import pytest
from PIL import Image

import prepare

CROP, WEED, UNKNOWN = "0,0,192,544,1,0,0\n", "960,544,1920,1088,87,0,0\n", "0,0,10,10,255,0,0\n"
PHOTOS = {
    "vwg-0011-0001": CROP + WEED + UNKNOWN,  # experimental field
    "vwg-0010-0001": WEED,  # experimental, held back to watch progress
    "ave-0060-0001": "",  # training field, bare soil
    "ave-0060-0002": UNKNOWN,  # training field, but its only plant is unidentified
    "ave-0037-0001": CROP,  # scored field
    "ave-0038-0001": WEED,  # field we don't use
}


@pytest.fixture
def data(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "bboxes/CropAndWeed").mkdir(parents=True)
    for name, plants in PHOTOS.items():
        Image.new("RGB", (1920, 1088)).save(tmp_path / f"images/{name}.jpg")
        (tmp_path / f"bboxes/CropAndWeed/{name}.csv").write_text(plants)
    (tmp_path / "split.csv").write_text("field,role\nave-0060,train\nave-0037,score\nave-0038,unused\n")
    return tmp_path


def test_only_training_fields_are_taught(data):
    prepare.main(data, data / "split.csv")
    listed = {name: (data / f"{name}.txt").read_text().split() for name in ("train", "val", "score")}
    assert listed == {
        "train": ["./images/ave-0060-0001.jpg", "./images/vwg-0011-0001.jpg"],
        "val": ["./images/vwg-0010-0001.jpg"],
        "score": ["./images/ave-0037-0001.jpg"],
    }
    assert {p.stem: p.read_text() for p in (data / "labels").iterdir()} == {
        "vwg-0011-0001": "0 0.050000 0.250000 0.100000 0.500000\n1 0.750000 0.750000 0.500000 0.500000\n",
        "vwg-0010-0001": "1 0.750000 0.750000 0.500000 0.500000\n",
        "ave-0060-0001": "",
    }


def test_stops_if_other_fields_have_labels(data):
    (data / "labels").mkdir()
    (data / "labels/ave-0037-0001.txt").write_text("")
    with pytest.raises(SystemExit):
        prepare.main(data, data / "split.csv")


def test_stops_if_photos_are_missing(data):
    (data / "images/vwg-0011-0001.jpg").unlink()
    with pytest.raises(SystemExit):
        prepare.main(data, data / "split.csv")
