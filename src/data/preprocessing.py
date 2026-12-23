"""Audit RDD2022 images and convert PASCAL VOC labels to YOLO format."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
POTHOLE_CLASS = "D40"
GROUP_SUFFIX = re.compile(r"^(.*?)(\d+)$")


@dataclass
class ObjectAnnotation:
    name: str
    box: tuple[float, float, float, float]


@dataclass
class ImageRecord:
    image_path: Path
    xml_path: Path
    width: int
    height: int
    objects: list[ObjectAnnotation]
    classes: list[str]


def _image_files(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _xml_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.xml") if path.is_file())


def _match_image(xml_path: Path, images_root: Path, by_name: dict[str, list[Path]]) -> Path | None:
    """Match the VOC filename where possible, falling back to a unique stem."""
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError):
        root = None

    filename = root.findtext("filename") if root is not None else None
    candidates: list[Path] = []
    if filename:
        cleaned = filename.replace("\\", "/")
        candidate = xml_path.parent / Path(cleaned).name
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
            return candidate
        candidate = images_root / cleaned
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
            return candidate
        candidates = by_name.get(Path(cleaned).name.casefold(), [])
    if len(candidates) == 1:
        return candidates[0]

    candidates = by_name.get(f"stem:{xml_path.stem.casefold()}", [])
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        # Prefer an image in a folder with the same country/source prefix.
        xml_parts = {part.casefold() for part in xml_path.parts}
        overlap = [p for p in candidates if any(part.casefold() in xml_parts for part in p.parts[:-1])]
        if len(overlap) == 1:
            return overlap[0]
    return None


def _read_record(xml_path: Path, image_path: Path) -> tuple[ImageRecord | None, str | None]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None, "unreadable_image"
    height, width = image.shape[:2]
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError):
        return None, "invalid_xml"

    objects: list[ObjectAnnotation] = []
    classes: list[str] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if not name:
            continue
        classes.append(name)
        box = obj.find("bndbox")
        if box is None:
            continue
        try:
            xmin = float(box.findtext("xmin", "nan"))
            ymin = float(box.findtext("ymin", "nan"))
            xmax = float(box.findtext("xmax", "nan"))
            ymax = float(box.findtext("ymax", "nan"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite([xmin, ymin, xmax, ymax]).all():
            continue
        # VOC coordinates are 1-based in some exports. Clipping accommodates
        # either convention while rejecting boxes with no visible image area.
        xmin = min(max(xmin, 0.0), float(width))
        xmax = min(max(xmax, 0.0), float(width))
        ymin = min(max(ymin, 0.0), float(height))
        ymax = min(max(ymax, 0.0), float(height))
        if xmax <= xmin or ymax <= ymin:
            continue
        objects.append(ObjectAnnotation(name=name, box=(xmin, ymin, xmax, ymax)))

    return ImageRecord(image_path, xml_path, width, height, objects, classes), None


def collect_records(images_root: Path, annotations_root: Path) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Pair VOC XML files with images and return valid annotation records."""
    if not images_root.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {images_root}")
    if not annotations_root.is_dir():
        raise FileNotFoundError(f"Annotations directory does not exist: {annotations_root}")

    images = _image_files(images_root)
    xml_files = _xml_files(annotations_root)
    by_name: dict[str, list[Path]] = defaultdict(list)
    for image_path in images:
        by_name[image_path.name.casefold()].append(image_path)
        by_name[f"stem:{image_path.stem.casefold()}"].append(image_path)

    records: list[ImageRecord] = []
    paired_images: set[Path] = set()
    issues: Counter[str] = Counter()
    dimensions: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    pothole_boxes = 0

    for xml_path in xml_files:
        image_path = _match_image(xml_path, images_root, by_name)
        if image_path is None:
            issues["unmatched_xml"] += 1
            continue
        paired_images.add(image_path)
        record, error = _read_record(xml_path, image_path)
        if error:
            issues[error] += 1
            continue
        assert record is not None
        records.append(record)
        dimensions[f"{record.width}x{record.height}"] += 1
        class_counts.update(record.classes)
        pothole_boxes += sum(obj.name == POTHOLE_CLASS for obj in record.objects)

    issues["images_without_xml"] = max(0, len(images) - len(paired_images))
    report = {
        "images_found": len(images),
        "xml_annotations_found": len(xml_files),
        "valid_image_annotation_pairs": len(records),
        "pothole_boxes_D40": pothole_boxes,
        "class_object_counts": dict(sorted(class_counts.items())),
        "image_dimensions": dict(sorted(dimensions.items())),
        "issues": dict(sorted(issues.items())),
    }
    return records, report


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    return value


def inspect_dataset(images_root: Path, annotations_root: Path, output: Path) -> dict[str, Any]:
    records, report = collect_records(images_root, annotations_root)
    report["records_usable_for_pothole_training"] = len(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_to_json_safe(report), indent=2) + "\n", encoding="utf-8")
    return report


def visualize_samples(images_root: Path, annotations_root: Path, output: Path,
                      count: int = 9, seed: int = 42) -> Path:
    """Write a contact sheet with D40 boxes for a reproducible image sample."""
    if count < 1:
        raise ValueError("sample count must be at least 1")
    records, _ = collect_records(images_root, annotations_root)
    positives = [record for record in records if any(obj.name == POTHOLE_CLASS for obj in record.objects)]
    if not positives:
        raise ValueError("No valid D40 annotations were found to visualize.")
    rng = random.Random(seed)
    samples = rng.sample(positives, min(count, len(positives)))

    columns = 3
    cell_size = 320
    title_height = 34
    rows = math.ceil(len(samples) / columns)
    sheet = np.full((rows * (cell_size + title_height), columns * cell_size, 3), 245, dtype=np.uint8)
    for index, record in enumerate(samples):
        image = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.resize(image, (cell_size, cell_size), interpolation=cv2.INTER_AREA)
        scale_x = cell_size / record.width
        scale_y = cell_size / record.height
        box_count = 0
        for obj in record.objects:
            if obj.name != POTHOLE_CLASS:
                continue
            xmin, ymin, xmax, ymax = obj.box
            p1 = (round(xmin * scale_x), round(ymin * scale_y))
            p2 = (round(xmax * scale_x), round(ymax * scale_y))
            cv2.rectangle(image, p1, p2, (64, 220, 90), 2)
            box_count += 1
        x = (index % columns) * cell_size
        y = (index // columns) * (cell_size + title_height)
        sheet[y:y + title_height, x:x + cell_size] = (35, 40, 48)
        label = f"{record.image_path.name} | D40: {box_count}"
        cv2.putText(sheet, label[:43], (x + 8, y + 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
        sheet[y + title_height:y + title_height + cell_size, x:x + cell_size] = image

    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet):
        raise OSError(f"Could not write visualization: {output}")
    return output


def _group_key(image_path: Path, images_root: Path, block_size: int) -> str:
    relative = image_path.relative_to(images_root)
    match = GROUP_SUFFIX.match(relative.stem)
    parent = relative.parent.as_posix()
    if not match:
        return f"{parent}/{relative.stem}"
    prefix, index = match.groups()
    block = int(index) // block_size
    return f"{parent}/{prefix}block-{block}"


def _assign_splits(records: list[ImageRecord], seed: int, block_size: int,
                   images_root: Path) -> dict[Path, str]:
    """Assign filename groups to splits, approximating 70/20/10 by image count."""
    if block_size < 1:
        raise ValueError("group_block_size must be at least 1")
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        grouped[_group_key(record.image_path, images_root, block_size)].append(record)

    split_names = ["train", "val", "test"]
    weights = {"train": 0.70, "val": 0.20, "test": 0.10}
    targets = {name: len(records) * weights[name] for name in split_names}
    counts = Counter()
    rng = random.Random(seed)
    groups = list(grouped.items())
    rng.shuffle(groups)
    groups.sort(key=lambda item: len(item[1]), reverse=True)
    assignment: dict[Path, str] = {}
    for _, group_records in groups:
        size = len(group_records)
        def added_error(name: str) -> float:
            target = max(targets[name], 1)
            before = (counts[name] - targets[name]) / target
            after = (counts[name] + size - targets[name]) / target
            return after * after - before * before

        target_split = min(split_names, key=lambda name: (added_error(name), rng.random()))
        for record in group_records:
            assignment[record.image_path] = target_split
        counts[target_split] += len(group_records)
    return assignment


def _safe_stem(record: ImageRecord, images_root: Path) -> str:
    return record.image_path.relative_to(images_root).with_suffix("").as_posix().replace("/", "__")


def _yolo_line(box: tuple[float, float, float, float], width: int, height: int) -> str:
    xmin, ymin, xmax, ymax = box
    center_x = ((xmin + xmax) / 2.0) / width
    center_y = ((ymin + ymax) / 2.0) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height
    return f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"


def prepare_dataset(images_root: Path, annotations_root: Path, output: Path,
                    seed: int = 42, group_block_size: int = 500,
                    link_images: bool = False) -> dict[str, Any]:
    records, audit = collect_records(images_root, annotations_root)
    if not records:
        raise ValueError("No valid image/XML pairs found; check the input directories and file layout.")

    output.mkdir(parents=True, exist_ok=True)
    assignments = _assign_splits(records, seed, group_block_size, images_root)
    seen_names: set[str] = set()
    split_counts: Counter[str] = Counter()
    split_potholes: Counter[str] = Counter()
    split_groups: dict[str, set[str]] = {name: set() for name in ("train", "val", "test")}
    copied_images = 0
    manifest_rows: list[dict[str, Any]] = []

    for record in records:
        split = assignments[record.image_path]
        split_groups[split].add(_group_key(record.image_path, images_root, group_block_size))
        stem = _safe_stem(record, images_root)
        if stem.casefold() in seen_names:
            raise ValueError(f"Flattened image name collision for {record.image_path}: {stem}")
        seen_names.add(stem.casefold())
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        destination_image = image_dir / f"{stem}{record.image_path.suffix.lower()}"
        if destination_image.exists() or destination_image.is_symlink():
            destination_image.unlink()
        if link_images:
            try:
                destination_image.symlink_to(record.image_path.resolve())
            except OSError:
                shutil.copy2(record.image_path, destination_image)
        else:
            shutil.copy2(record.image_path, destination_image)
        potholes = [obj for obj in record.objects if obj.name == POTHOLE_CLASS]
        label_text = "\n".join(_yolo_line(obj.box, record.width, record.height) for obj in potholes)
        (label_dir / f"{stem}.txt").write_text(label_text + ("\n" if label_text else ""), encoding="utf-8")
        split_counts[split] += 1
        split_potholes[split] += len(potholes)
        copied_images += 1
        manifest_rows.append({
            "image_id": record.image_path.stem,
            "source_image": str(record.image_path.resolve()),
            "processed_image": str(destination_image),
            "split": split,
            "group_key": _group_key(record.image_path, images_root, group_block_size),
            "width": record.width,
            "height": record.height,
            "pothole_count": len(potholes),
            "label_path": str(label_dir / f"{stem}.txt"),
        })

    yaml_data = {
        "path": str(output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": ["pothole"],
    }
    (output / "data.yaml").write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    manifest_path = output / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    report = {
        "source_images": str(images_root),
        "source_annotations": str(annotations_root),
        "output": str(output),
        "seed": seed,
        "group_block_size": group_block_size,
        "image_storage": "symlink (copy fallback)" if link_images else "copy",
        "split_method": "parent directory + numeric filename blocks; approximate 70/20/10",
        "audit": audit,
        "split_image_counts": {name: split_counts[name] for name in ("train", "val", "test")},
        "split_D40_box_counts": {name: split_potholes[name] for name in ("train", "val", "test")},
        "split_group_counts": {name: len(split_groups[name]) for name in ("train", "val", "test")},
        "empty_splits": [name for name in ("train", "val", "test") if not split_counts[name]],
        "images_written": copied_images,
        "split_manifest": str(manifest_path),
    }
    (output / "preparation_report.json").write_text(
        json.dumps(_to_json_safe(report), indent=2) + "\n", encoding="utf-8"
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare", "visualize"):
        command = commands.add_parser(name)
        command.add_argument("--images", type=Path, required=True, help="Directory containing source images")
        command.add_argument("--annotations", type=Path, required=True, help="Directory containing VOC XML files")
        command.add_argument("--output", type=Path, required=True, help="Report path (inspect) or dataset directory (prepare)")
        if name == "prepare":
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--group-block-size", type=int, default=500,
                                 help="Number of consecutive numeric filenames grouped for splitting")
            command.add_argument("--link-images", action="store_true",
                                 help="Symlink source images to avoid duplicating image data")
        elif name == "visualize":
            command.add_argument("--count", type=int, default=9)
            command.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "inspect":
            report = inspect_dataset(args.images, args.annotations, args.output)
            print(json.dumps(report, indent=2))
        elif args.command == "visualize":
            path = visualize_samples(args.images, args.annotations, args.output,
                                     count=args.count, seed=args.seed)
            print(path)
        else:
            report = prepare_dataset(args.images, args.annotations, args.output,
                                     seed=args.seed, group_block_size=args.group_block_size,
                                     link_images=args.link_images)
            print(json.dumps(report, indent=2))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
