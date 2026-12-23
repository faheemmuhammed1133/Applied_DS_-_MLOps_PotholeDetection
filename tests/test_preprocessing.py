import xml.etree.ElementTree as ET

import cv2
import numpy as np

from src.data.preprocessing import collect_records, prepare_dataset


def _write_pair(images, annotations, name, class_name="D40"):
    image_path = images / f"{name}.jpg"
    assert cv2.imwrite(str(image_path), np.zeros((20, 30, 3), dtype=np.uint8))
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = image_path.name
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = "30"
    ET.SubElement(size, "height").text = "20"
    obj = ET.SubElement(root, "object")
    ET.SubElement(obj, "name").text = class_name
    box = ET.SubElement(obj, "bndbox")
    for key, value in {"xmin": 2, "ymin": 3, "xmax": 12, "ymax": 13}.items():
        ET.SubElement(box, key).text = str(value)
    ET.ElementTree(root).write(annotations / f"{name}.xml")


def test_voc_pair_and_yolo_output(tmp_path):
    images = tmp_path / "images"
    annotations = tmp_path / "xml"
    images.mkdir()
    annotations.mkdir()
    for index in range(1, 9):
        _write_pair(images, annotations, f"India_{index:06d}", "D40" if index % 2 else "D00")

    records, audit = collect_records(images, annotations)
    assert len(records) == 8
    assert audit["pothole_boxes_D40"] == 4
    output = tmp_path / "prepared"
    report = prepare_dataset(images, annotations, output, seed=42, group_block_size=1)
    assert report["images_written"] == 8
    assert {path.name for path in (output / "images").iterdir()} == {"train", "val", "test"}
    assert (output / "split_manifest.csv").is_file()
    assert sum(report["split_image_counts"].values()) == 8
    labels = list((output / "labels").rglob("*.txt"))
    assert len(labels) == 8
