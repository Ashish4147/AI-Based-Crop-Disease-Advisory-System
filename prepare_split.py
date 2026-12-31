from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import split_utils


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = Path(r"F:\Capstone Project\New_Data")
OUTPUT_DIR = Path(r"F:\Capstone Project\New_Data_split")
KB_PATH = PROJECT_DIR / "Full_KB_Dataset.csv"
TEST_UTILS = PROJECT_DIR / "test_split_utils.py"
REPORT_TXT = PROJECT_DIR / "analysis_report.txt"
REPORT_JSON = PROJECT_DIR / "analysis_report.json"
CACHE_PATH = PROJECT_DIR / "hash_cache.csv"
SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TF_DECODE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}
PHASH_DISTANCE = 5
TIMESTAMP_GAP_SECONDS = 60
GIANT_GROUP_LIMIT = 0.05
EXIF_ORIENTATION_TAG = 274


def norm_text(value: str) -> str:
    value = value.strip().lower().replace("_", " ").replace("-", " ")
    value = re.sub(r"\s+", " ", value)
    return value


def source_path(path: Path) -> str:
    return path.relative_to(SOURCE_DIR).as_posix()


def output_class_name(value: str) -> str:
    return re.sub(r"\s+", "_", value.strip())


def md5_bytes(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_worker(task: tuple[str, str, dict[str, str] | None]) -> dict[str, Any]:
    """Verify one image and compute cached MD5/pHash values when needed."""
    absolute, relative, cached = task
    path = Path(absolute)
    result: dict[str, Any] = {
        "path": relative,
        "absolute_path": absolute,
        "extension": path.suffix.lower() or "<no extension>",
        "readable": False,
        "md5": "",
        "phash_8": [],
        "width": None,
        "height": None,
        "mode": "",
        "exif_orientation": "",
        "error": "",
    }
    try:
        stat = path.stat()
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            result["width"], result["height"] = image.size
            result["mode"] = image.mode
            orientation = image.getexif().get(EXIF_ORIENTATION_TAG)
            result["exif_orientation"] = "" if orientation is None else str(orientation)

        cache_valid = bool(
            cached
            and cached.get("size") == str(stat.st_size)
            and cached.get("mtime_ns") == str(stat.st_mtime_ns)
            and cached.get("md5")
            and cached.get("phash_8")
        )
        if cache_valid:
            result["md5"] = cached["md5"]
            result["phash_8"] = cached["phash_8"].split("|")
        else:
            result["md5"] = md5_bytes(path)
            hashes = split_utils.phash_8_orientations(str(path))
            result["phash_8"] = [f"{int(value):016x}" for value in hashes.tolist()]
        result["readable"] = True
    except Exception as exc:
        try:
            result["md5"] = md5_bytes(path)
        except Exception:
            pass
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def load_hash_cache() -> dict[str, dict[str, str]]:
    if not CACHE_PATH.is_file():
        return {}
    cache: dict[str, dict[str, str]] = {}
    with CACHE_PATH.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("path"):
                cache[row["path"]] = row
    return cache


def save_hash_cache(cache: dict[str, dict[str, str]]) -> None:
    fields = ["path", "size", "mtime_ns", "md5", "phash_8"]
    with CACHE_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in sorted(cache):
            writer.writerow({field: cache[key].get(field, "") for field in fields})


def run_hashing(paths: list[Path], skip_cache: bool = False) -> list[dict[str, Any]]:
    cache = {} if skip_cache else load_hash_cache()
    tasks: list[tuple[str, str, dict[str, str] | None]] = []
    for path in paths:
        relative = source_path(path)
        tasks.append((str(path), relative, cache.get(relative)))

    records: list[dict[str, Any]] = []
    workers = max(1, min(8, os.cpu_count() or 2))
    total = len(tasks)
    print(f"Hashing/verifying {total} images with {workers} processes")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for index, result in enumerate(executor.map(hash_worker, tasks, chunksize=16), start=1):
            records.append(result)
            if index % 1000 == 0 or index == total:
                print(f"Progress: {index}/{total} images")
            if result["readable"]:
                stat = Path(result["absolute_path"]).stat()
                cache[result["path"]] = {
                    "path": result["path"],
                    "size": str(stat.st_size),
                    "mtime_ns": str(stat.st_mtime_ns),
                    "md5": result["md5"],
                    "phash_8": "|".join(result["phash_8"]),
                }
            elif result["md5"]:
                try:
                    stat = Path(result["absolute_path"]).stat()
                    cache[result["path"]] = {
                        "path": result["path"],
                        "size": str(stat.st_size),
                        "mtime_ns": str(stat.st_mtime_ns),
                        "md5": result["md5"],
                        "phash_8": "",
                    }
                except OSError:
                    pass
    save_hash_cache(cache)
    records.sort(key=lambda row: row["path"])
    return records


def read_kb() -> tuple[list[str], dict[str, dict[str, str]], list[dict[str, str]]]:
    if not KB_PATH.is_file():
        raise RuntimeError(f"Required KB file is missing: {KB_PATH}")
    rows: list[dict[str, str]] = []
    with KB_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Crop" not in reader.fieldnames or "Disease" not in reader.fieldnames:
            raise RuntimeError("Full_KB_Dataset.csv must have Crop and Disease columns")
        for row in reader:
            crop = (row.get("Crop") or "").strip()
            disease = (row.get("Disease") or "").strip()
            if crop and disease:
                rows.append({"Crop": crop, "Disease": disease})
    crops = sorted({row["Crop"] for row in rows}, key=lambda value: (norm_text(value), value))
    diseases: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        diseases[row["Crop"]][norm_text(row["Disease"])] = row["Disease"]
    return crops, dict(diseases), rows


def find_crop_candidates(relative_folder: str, crops: list[str]) -> list[str]:
    candidates: list[str] = []
    for component in Path(relative_folder).parts:
        normalized = norm_text(component)
        for crop in crops:
            pattern = rf"(?<![a-z]){re.escape(norm_text(crop))}(?![a-z])"
            if re.search(pattern, normalized):
                candidates.append(crop)
    return sorted(set(candidates), key=lambda value: (norm_text(value), value))


def remove_crop_word(value: str, crop: str, count: int = 0) -> str:
    pattern = rf"(?<![a-z]){re.escape(norm_text(crop))}(?![a-z])"
    return re.sub(pattern, " ", value, count=count).strip()


def map_folder(relative_folder: str, raw_name: str, crops: list[str], diseases: dict[str, dict[str, str]]) -> dict[str, Any]:
    crop_candidates = find_crop_candidates(relative_folder, crops)
    result: dict[str, Any] = {
        "relative_path": relative_folder,
        "raw_name": raw_name,
        "status": "UNMAPPED",
        "class": None,
        "crop": None,
        "disease": None,
        "normalized": norm_text(raw_name),
        "reason": "",
    }
    if len(crop_candidates) == 0:
        result["reason"] = "no crop in folder name or parent"
        return result
    if len(crop_candidates) > 1:
        result["reason"] = "more than one crop in folder name or parent"
        return result
    crop = crop_candidates[0]
    result["crop"] = crop
    raw_norm = norm_text(raw_name)
    cleaned_once = remove_crop_word(raw_norm, crop, count=1)
    cleaned_all = remove_crop_word(raw_norm, crop, count=0)
    candidates = []
    for candidate in (raw_norm, cleaned_once, cleaned_all):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    direct_aliases = {
        "rice healthy": ("Rice", "Healthy"),
        "healthy rice leaf": ("Rice", "Healthy"),
        "tomato leaf": ("Tomato", "Healthy"),
    }
    disease_aliases = {
        "verticulium": "Verticillium Wilt",
        "verticulium wilt": "Verticillium Wilt",
        "verticillium": "Verticillium Wilt",
        "verticillium wilt": "Verticillium Wilt",
        "spider mites two spotted spider mite": "Spider Mites",
        "tomato mosaic virus": "Mosaic Virus",
        "mosaic virus": "Mosaic Virus",
        "tomato yellow leaf curl virus": "Yellow Leaf Curl Virus",
        "yellow leaf curl virus": "Yellow Leaf Curl Virus",
        "septoria leaf spot": "Septoria",
        "septoria": "Septoria",
    }

    if any(candidate == "bacterial spot" for candidate in candidates):
        result["status"] = "EXCLUDED_NOT_IN_KB"
        result["reason"] = "Bacterial Spot is explicitly excluded"
        result["normalized"] = cleaned_all
        return result

    if raw_norm in direct_aliases:
        alias_crop, alias_disease = direct_aliases[raw_norm]
        if alias_crop == crop:
            result["status"] = "MAPPED"
            result["disease"] = alias_disease
            result["class"] = f"{crop} {alias_disease}"
            result["normalized"] = cleaned_all
            return result

    # Potato Fungi is the explicit broad-class exception in the task.
    if crop == "Potato" and any(candidate == "potato fungi" or candidate == "fungi" for candidate in candidates):
        result["status"] = "MAPPED"
        result["disease"] = "Fungi"
        result["class"] = "Potato Fungi"
        result["normalized"] = cleaned_all
        return result

    lookup_candidates = list(candidates)
    # The task explicitly treats a trailing/leading generic “leaf” descriptor as
    # the same class when the resulting value exactly matches a target disease.
    for candidate in candidates:
        without_generic_leaf = re.sub(r"\bleaf\b", " ", candidate)
        without_generic_leaf = re.sub(r"\s+", " ", without_generic_leaf).strip()
        if without_generic_leaf and without_generic_leaf not in lookup_candidates:
            lookup_candidates.append(without_generic_leaf)

    for candidate in lookup_candidates:
        if candidate in disease_aliases:
            disease = disease_aliases[candidate]
            if norm_text(disease) in diseases.get(crop, {}):
                result["status"] = "MAPPED"
                result["disease"] = diseases[crop][norm_text(disease)]
                result["class"] = f"{crop} {result['disease']}"
                result["normalized"] = candidate
                return result
        if candidate == "healthy":
            result["status"] = "MAPPED"
            result["disease"] = "Healthy"
            result["class"] = f"{crop} Healthy"
            result["normalized"] = candidate
            return result
        if candidate in diseases.get(crop, {}):
            result["status"] = "MAPPED"
            result["disease"] = diseases[crop][candidate]
            result["class"] = f"{crop} {result['disease']}"
            result["normalized"] = candidate
            return result

    result["normalized"] = cleaned_all
    result["reason"] = "no exact KB disease or explicit alias match"
    return result


def image_paths_and_folders() -> tuple[list[Path], list[Path], dict[Path, Path], list[dict[str, Any]], list[dict[str, Any]]]:
    image_paths = sorted(
        [path for path in SOURCE_DIR.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS],
        key=lambda path: source_path(path),
    )
    all_dirs = sorted([path for path in SOURCE_DIR.rglob("*") if path.is_dir()], key=lambda path: source_path(path))
    candidates = []
    direct_counts: dict[Path, int] = {}
    for directory in all_dirs:
        count = sum(1 for child in directory.iterdir() if child.is_file() and child.suffix.lower() in IMAGE_EXTS)
        direct_counts[directory] = count
        if count:
            candidates.append(directory)
    assignment: dict[Path, Path] = {}
    for image in image_paths:
        ancestors = [directory for directory in candidates if directory in image.parents]
        if ancestors:
            assignment[image] = max(ancestors, key=lambda path: len(path.parts))
    folder_infos: list[dict[str, Any]] = []
    for directory in candidates:
        assigned = [image for image, folder in assignment.items() if folder == directory]
        folder_infos.append(
            {
                "absolute_path": str(directory),
                "relative_path": directory.relative_to(SOURCE_DIR).as_posix(),
                "raw_name": directory.name,
                "nested": directory.parent != SOURCE_DIR,
                "image_count": len(assigned),
                "direct_image_count": direct_counts[directory],
            }
        )
    first_level: list[dict[str, Any]] = []
    for directory in sorted([path for path in SOURCE_DIR.iterdir() if path.is_dir()], key=lambda path: path.name):
        count = sum(1 for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS)
        first_level.append({"raw_name": directory.name, "image_count": count})
    return image_paths, candidates, assignment, folder_infos, first_level


def read_csv_rows(path: Path, fields: list[str]) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{field: row.get(field, "") for field in fields} for row in reader]


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_groups(records: list[dict[str, Any]], crops: list[str]) -> dict[str, Any]:
    n = len(records)
    exact_by_md5: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        exact_by_md5[record["md5"]].append(index)
    exact_groups = [indices for indices in exact_by_md5.values() if len(indices) > 1]

    readable_indices = [index for index, record in enumerate(records) if record["readable"] and record["phash_8"]]
    near_pairs: list[tuple[int, int, int]] = []
    near_uf = split_utils.UnionFind(n)
    if readable_indices:
        H = np.asarray(
            [[int(value, 16) for value in records[index]["phash_8"]] for index in readable_indices],
            dtype=np.uint64,
        )
        local_pairs = split_utils.near_duplicate_pairs(H, max_dist=PHASH_DISTANCE)
        near_pairs = [(readable_indices[a], readable_indices[b], distance) for a, b, distance in local_pairs]
        for first, second, _ in near_pairs:
            near_uf.union(first, second)

    timestamp_items = [
        (
            Path(record["path"]).name,
            record["class"] or f"{record['status']}:{record['folder']}",
        )
        for record in records
    ]
    timestamp_groups = split_utils.timestamp_groups(timestamp_items, max_gap_seconds=TIMESTAMP_GAP_SECONDS)

    final_uf = split_utils.UnionFind(n)
    for indices in exact_groups:
        for index in indices[1:]:
            final_uf.union(indices[0], index)
    for first, second, _ in near_pairs:
        final_uf.union(first, second)
    for indices in timestamp_groups:
        for index in indices[1:]:
            final_uf.union(indices[0], index)

    def grouped(uf: split_utils.UnionFind) -> list[list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        for index in range(n):
            groups[uf.find(index)].append(index)
        return sorted(groups.values(), key=lambda indices: min(records[i]["path"] for i in indices))

    near_groups = [indices for indices in grouped(near_uf) if len(indices) > 1]
    final_groups = grouped(final_uf)
    group_id_by_index: dict[int, str] = {}
    final_group_rows: list[dict[str, Any]] = []
    for counter, indices in enumerate(final_groups, start=1):
        group_id = f"G{counter:06d}"
        for index in indices:
            group_id_by_index[index] = group_id
        labels = sorted({records[index]["class"] or records[index]["status"] for index in indices})
        final_group_rows.append(
            {
                "group_id": group_id,
                "size": len(indices),
                "classes": labels,
                "class": labels[0] if len(labels) == 1 else "MULTI: " + " | ".join(labels),
                "first_file": min(records[index]["path"] for index in indices),
                "members": [records[index]["path"] for index in sorted(indices, key=lambda i: records[i]["path"])],
            }
        )

    return {
        "exact_by_md5": exact_by_md5,
        "exact_groups": exact_groups,
        "near_pairs": near_pairs,
        "near_groups": near_groups,
        "timestamp_groups": timestamp_groups,
        "timestamp_affected": sorted({index for group in timestamp_groups for index in group}),
        "final_groups": final_groups,
        "final_group_rows": final_group_rows,
        "group_id_by_index": group_id_by_index,
    }


def class_label(record: dict[str, Any]) -> str:
    return record["class"] or f"{record['status']}:{record['folder']}"


def conflict_groups(records: list[dict[str, Any]], groups: dict[str, Any]) -> tuple[list[dict[str, Any]], set[str]]:
    events: list[dict[str, Any]] = []
    conflict_paths: set[str] = set()

    for md5, indices in sorted(groups["exact_by_md5"].items()):
        classes = sorted({records[index]["class"] for index in indices if records[index]["class"]})
        if len(classes) > 1:
            paths = sorted(records[index]["path"] for index in indices)
            group_id = f"exact_{md5}"
            events.append({"type": "exact", "group_id": group_id, "classes": classes, "paths": paths})
            conflict_paths.update(paths)

    for group_number, indices in enumerate(groups["near_groups"], start=1):
        classes = sorted({records[index]["class"] for index in indices if records[index]["class"]})
        if len(classes) > 1:
            group_id = f"near_{group_number:06d}"
            paths = sorted(records[index]["path"] for index in indices)
            events.append({"type": "near", "group_id": group_id, "classes": classes, "paths": paths})
            conflict_paths.update(paths)

    # A timestamp group is class-aware, so a multi-class final component can
    # only be connected through an exact/near relationship.  Exclude the
    # complete final component, including any same-class timestamp members
    # attached to that relationship.
    for item in groups["final_group_rows"]:
        classes = item.get("classes", [])
        if len(classes) > 1:
            paths = sorted(item["members"])
            events.append(
                {
                    "type": "final_union",
                    "group_id": item["group_id"],
                    "classes": classes,
                    "paths": paths,
                }
            )
            conflict_paths.update(paths)
    return events, conflict_paths


def enrich_records(records: list[dict[str, Any]], folder_by_path: dict[str, dict[str, Any]], groups: dict[str, Any]) -> None:
    for index, record in enumerate(records):
        folder_info = folder_by_path[record["folder"]]
        record["mapping"] = folder_info
        record["class"] = folder_info["class"]
        record["crop"] = folder_info["crop"]
        record["group_id"] = groups["group_id_by_index"].get(index, "")
        if record["readable"]:
            name = Path(record["path"]).name
            if name.startswith("aug_"):
                style = "aug"
            elif split_utils.parse_phone_timestamp(name) is not None:
                style = "phone"
            else:
                style = "other"
            ratio = record["width"] / record["height"]
            if 0.9 <= ratio <= 1.1:
                aspect = "square"
            elif ratio > 1.1:
                aspect = "landscape"
            else:
                aspect = "portrait"
            short_side = min(record["width"], record["height"])
            resolution = "<300" if short_side < 300 else ("300-800" if short_side <= 800 else ">800")
            record["variant_key"] = f"{style}|{aspect}|{resolution}"
            record["phash_canonical"] = record["phash_8"][0] if record["phash_8"] else ""
        else:
            record["variant_key"] = ""
            record["phash_canonical"] = ""


def report_data_base(
    start_time: str,
    prechecks: dict[str, Any],
    folder_infos: list[dict[str, Any]],
    first_level: list[dict[str, Any]],
    mappings: list[dict[str, Any]],
    records: list[dict[str, Any]],
    groups: dict[str, Any],
    conflicts: list[dict[str, Any]],
    class_counts: list[dict[str, Any]],
    variants: list[dict[str, Any]],
    exif_counts: list[dict[str, Any]],
    giant_groups: list[dict[str, Any]],
) -> dict[str, Any]:
    extension_counts = Counter(record["extension"] for record in records)
    mode_counts = Counter(record["mode"] for record in records if record["readable"])
    corrupt = [record["path"] for record in records if not record["readable"]]
    return {
        "start_time": start_time,
        "source_absolute_path": str(SOURCE_DIR),
        "output_absolute_path": str(OUTPUT_DIR),
        "fixed_seed": SEED,
        "prechecks": prechecks,
        "first_level_subfolders": first_level,
        "folder_inventory": folder_infos,
        "folder_mappings": mappings,
        "unmapped_folders": [item["relative_path"] for item in mappings if item["status"] == "UNMAPPED"],
        "excluded_not_in_kb": [item["relative_path"] for item in mappings if item["status"] == "EXCLUDED_NOT_IN_KB"],
        "potato_fungi_present": any(item["class"] == "Potato Fungi" for item in mappings),
        "raw_image_total": len(records),
        "readable_total": sum(1 for record in records if record["readable"]),
        "corrupt_total": len(corrupt),
        "corrupt_files": corrupt,
        "extension_counts": dict(sorted(extension_counts.items())),
        "color_mode_counts": dict(sorted(mode_counts.items())),
        "tensorflow_unsupported_extensions": dict(
            sorted((extension, count) for extension, count in extension_counts.items() if extension not in TF_DECODE_EXTS)
        ),
        "exact_duplicate_groups": [
            {
                "md5": md5,
                "members": [
                    {"path": records[index]["path"], "class": class_label(records[index])}
                    for index in sorted(indices, key=lambda i: records[i]["path"])
                ],
            }
            for md5, indices in sorted(groups["exact_by_md5"].items())
            if len(indices) > 1
        ],
        "near_duplicate_pairs": len(groups["near_pairs"]),
        "near_duplicate_group_count": len(groups["near_groups"]),
        "near_duplicate_group_size_distribution": dict(
            sorted(Counter(len(indices) for indices in groups["near_groups"]).items())
        ),
        "near_duplicate_groups": [
            {
                "size": len(indices),
                "classes": sorted({class_label(records[index]) for index in indices}),
                "members": [records[index]["path"] for index in sorted(indices, key=lambda i: records[i]["path"])],
            }
            for indices in groups["near_groups"]
        ],
        "timestamp_group_count": len(groups["timestamp_groups"]),
        "timestamp_affected_images": len(groups["timestamp_affected"]),
        "timestamp_groups": [
            [records[index]["path"] for index in sorted(indices, key=lambda i: records[i]["path"])]
            for indices in groups["timestamp_groups"]
        ],
        "cross_class_conflicts": conflicts,
        "class_counts": class_counts,
        "variants": variants,
        "exif_orientation_counts": exif_counts,
        "giant_group_limit": GIANT_GROUP_LIMIT,
        "twenty_largest_groups": giant_groups,
        "perceptual_hash_limitations": (
            "Perceptual hashing and timestamps cannot catch heavy crops, colour changes, "
            "aug_ copies that were altered a lot, or different shots of the same leaf."
        ),
        "phase2_ran": False,
        "phase2_stop_reason": "",
        "verification": {},
    }


def text_report(data: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("IMAGE DATASET ANALYSIS REPORT")
    lines.append("=" * 100)
    lines.append(f"Source absolute path: {data['source_absolute_path']}")
    lines.append(f"Output absolute path: {data['output_absolute_path']}")
    lines.append(f"Fixed random seed: {SEED}")
    lines.append(f"Run start time: {data['start_time']}")
    lines.append("")
    lines.append("STEP 0 - PRE-CHECKS")
    lines.append("-" * 100)
    for key, value in data["prechecks"].items():
        lines.append(f"{key}: {value}")
    lines.append("")

    lines.append("1. FOLDER INVENTORY")
    lines.append("-" * 100)
    lines.append("First-level subfolders:")
    for item in data["first_level_subfolders"]:
        lines.append(f"  {item['raw_name']} | {item['image_count']} images")
    lines.append(f"Raw image total: {data['raw_image_total']}")
    lines.append("Class folders:")
    for item in data["folder_inventory"]:
        lines.append(
            f"  {item['relative_path']} | raw={item['raw_name']} | nested={item['nested']} | "
            f"images={item['image_count']} | direct={item['direct_image_count']}"
        )
    lines.append("")

    lines.append("2. FOLDER -> CLASS MAPPING")
    lines.append("-" * 100)
    lines.append("relative folder | raw folder name | crop | normalized disease | status | class | reason")
    for item in data["folder_mappings"]:
        lines.append(
            f"{item['relative_path']} | {item['raw_name']} | {item['crop'] or ''} | {item['normalized']} | "
            f"{item['status']} | {item['class'] or ''} | {item['reason']}"
        )
    lines.append(f"UNMAPPED ({len(data['unmapped_folders'])}):")
    for item in data["unmapped_folders"]:
        lines.append(f"  {item}")
    lines.append(f"EXCLUDED_NOT_IN_KB ({len(data['excluded_not_in_kb'])}):")
    for item in data["excluded_not_in_kb"]:
        lines.append(f"  {item}")
    lines.append(f"Potato Fungi present: {data['potato_fungi_present']}")
    lines.append("")

    lines.append("3. FILE INTEGRITY")
    lines.append("-" * 100)
    lines.append(f"Readable: {data['readable_total']}")
    lines.append(f"Unreadable/corrupt: {data['corrupt_total']}")
    lines.append("Extension counts:")
    for key, value in data["extension_counts"].items():
        lines.append(f"  {key}: {value}")
    lines.append("Color mode counts:")
    for key, value in data["color_mode_counts"].items():
        lines.append(f"  {key}: {value}")
    lines.append("TensorFlow decode_image unsupported extensions:")
    if data["tensorflow_unsupported_extensions"]:
        for key, value in data["tensorflow_unsupported_extensions"].items():
            lines.append(f"  {key}: {value}")
    else:
        lines.append("  none")
    lines.append("Corrupt files:")
    lines.extend(f"  {item}" for item in data["corrupt_files"]) if data["corrupt_files"] else lines.append("  none")
    lines.append("")

    lines.append("4. DUPLICATES, TIMESTAMPS AND CONFLICTS")
    lines.append("-" * 100)
    lines.append(f"Exact duplicate groups: {len(data['exact_duplicate_groups'])}")
    for number, group in enumerate(data["exact_duplicate_groups"], 1):
        lines.append(f"  Exact {number}: md5={group['md5']}")
        for member in group["members"]:
            lines.append(f"    {member['path']} [{member['class']}]" )
    lines.append(f"Near-duplicate pairs (split_utils): {data['near_duplicate_pairs']}")
    lines.append(f"Near-duplicate groups: {data['near_duplicate_group_count']}")
    lines.append(f"Near group-size distribution: {data['near_duplicate_group_size_distribution']}")
    for number, group in enumerate(data["near_duplicate_groups"], 1):
        lines.append(f"  Near {number}: size={group['size']} classes={', '.join(group['classes'])}")
        lines.extend(f"    {path}" for path in group["members"])
    lines.append(f"Timestamp groups: {data['timestamp_group_count']}")
    lines.append(f"Timestamp-affected images: {data['timestamp_affected_images']}")
    for number, group in enumerate(data["timestamp_groups"], 1):
        lines.append(f"  Timestamp {number}: {len(group)} images")
        lines.extend(f"    {path}" for path in group)
    lines.append(f"Cross-class conflict groups: {len(data['cross_class_conflicts'])}")
    for group in data["cross_class_conflicts"]:
        lines.append(f"  {group['type']} {group['group_id']}: {', '.join(group['classes'])}")
        lines.extend(f"    {path}" for path in group["paths"])
    lines.append(data["perceptual_hash_limitations"])
    lines.append("")

    lines.append("5. CLASS COUNTS")
    lines.append("-" * 100)
    lines.append("class | raw | unreadable | exact duplicates removed | near groups | final unique | flag")
    for item in data["class_counts"]:
        lines.append(
            f"{item['class']} | {item['raw_count']} | {item['unreadable']} | {item['exact_duplicates_removed']} | "
            f"{item['near_duplicate_groups']} | {item['final_unique']} | {item['flag']}"
        )
    lines.append(f"LOW COUNT classes ({len(data.get('low_count_classes', []))}):")
    lines.extend(f"  {item}" for item in data.get("low_count_classes", []))
    lines.append(f"TOO FEW, excluded ({len(data.get('too_few_classes', []))}):")
    lines.extend(f"  {item}" for item in data.get("too_few_classes", []))
    lines.append("")

    lines.append("6. VARIETY ATTRIBUTES")
    lines.append("-" * 100)
    lines.append("class | variant key | count")
    for item in data["variants"]:
        lines.append(f"{item['class']} | {item['variant_key']} | {item['count']}")
    lines.append("EXIF orientation counts:")
    for item in data["exif_orientation_counts"]:
        lines.append(f"  {item['class']} | {item['orientation']} | {item['count']}")
    lines.append("")

    lines.append("7. 20 LARGEST FINAL GROUPS")
    lines.append("-" * 100)
    lines.append("size | class | first file | group_id")
    for item in data["twenty_largest_groups"]:
        lines.append(f"{item['size']} | {item['class']} | {item['first_file']} | {item['group_id']}")
    lines.append("")

    lines.append("8. PHASE 2 / VERIFICATION")
    lines.append("-" * 100)
    lines.append(f"Phase 2 ran: {data['phase2_ran']}")
    if data.get("phase2_stop_reason"):
        lines.append(f"Phase 2 stop reason: {data['phase2_stop_reason']}")
    for key, value in data.get("verification", {}).items():
        if key not in {"per_class", "leakage_summary"}:
            lines.append(f"{key}: {value}")
    if data.get("verification", {}).get("per_class"):
        lines.append("Per-class verification:")
        lines.append("class | unique | train | inner_val | validation | validation % | train variants | validation variants")
        for item in data["verification"]["per_class"]:
            lines.append(
                f"{item['class']} | {item['unique_images']} | {item['train']} | {item['inner_val']} | "
                f"{item['validation']} | {item['actual_validation_pct']:.2f} | {item['train_variant_keys']} | "
                f"{item['validation_variant_keys']}"
            )
    lines.append(f"Leakage audit summary: {data.get('verification', {}).get('leakage_summary', 'not run')}")
    return "\n".join(lines) + "\n"


def class_statistics(
    records: list[dict[str, Any]],
    groups: dict[str, Any],
    conflict_paths: set[str],
) -> tuple[list[dict[str, Any]], list[str], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    dropped_paths: set[str] = set()
    kept_paths: set[str] = set()
    for indices in groups["exact_groups"]:
        ordered = sorted(indices, key=lambda index: records[index]["path"])
        if any(records[index]["path"] in conflict_paths for index in ordered):
            continue
        keeper = ordered[0]
        kept_paths.add(records[keeper]["path"])
        for index in ordered[1:]:
            dropped_paths.add(records[index]["path"])
    for record in records:
        if record["readable"] and record["status"] == "MAPPED" and record["path"] not in conflict_paths:
            if record["md5"] not in groups["exact_by_md5"] or len(groups["exact_by_md5"][record["md5"]]) == 1:
                kept_paths.add(record["path"])

    classes = sorted({record["class"] for record in records if record["class"]})
    low_count: list[str] = []
    too_few: list[str] = []
    class_rows: list[dict[str, Any]] = []
    variant_counts: Counter[tuple[str, str]] = Counter()
    exif_counts: Counter[tuple[str, str]] = Counter()
    for class_name in classes:
        class_records = [record for record in records if record["class"] == class_name]
        class_working = [record for record in records if record["path"] in kept_paths and record["class"] == class_name]
        near_count = sum(
            1
            for indices in groups["near_groups"]
            if any(records[index]["class"] == class_name for index in indices)
        )
        final_unique = len(class_working)
        if final_unique < 2:
            flag = "TOO FEW, excluded"
            too_few.append(class_name)
            low_count.append(class_name)
        elif final_unique < 20:
            flag = "LOW COUNT (validation statistically weak)"
            low_count.append(class_name)
        else:
            flag = ""
        class_rows.append(
            {
                "class": class_name,
                "raw_count": len(class_records),
                "unreadable": sum(1 for record in class_records if not record["readable"]),
                "exact_duplicates_removed": sum(1 for record in records if record["path"] in dropped_paths and record["class"] == class_name),
                "near_duplicate_groups": near_count,
                "final_unique": final_unique,
                "flag": flag,
            }
        )
        for record in class_records:
            if record["readable"]:
                variant_counts[(class_name, record["variant_key"])] += 1
                exif_counts[(class_name, record["exif_orientation"] or "<absent>")] += 1

    variants = [
        {"class": class_name, "variant_key": variant, "count": count}
        for (class_name, variant), count in sorted(variant_counts.items())
    ]
    exif = [
        {"class": class_name, "orientation": orientation, "count": count}
        for (class_name, orientation), count in sorted(exif_counts.items())
    ]
    return class_rows, low_count, too_few, variants, exif


def split_class_groups(
    working_records: list[dict[str, Any]],
    too_few: set[str],
) -> tuple[dict[str, str], list[str], dict[str, dict[str, dict[str, Any]]]]:
    by_class: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    members: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in working_records:
        if record["class"] in too_few:
            continue
        members[(record["class"], record["group_id"])].append(record)
    for (class_name, group_id), rows in members.items():
        first = min(rows, key=lambda row: row["path"])
        by_class[class_name][group_id] = {
            "size": len(rows),
            "stratum": first["variant_key"],
            "members": rows,
        }

    assignments: dict[str, str] = {}
    notes: list[str] = []
    for class_name in sorted(by_class):
        original = {
            group_id: {"size": value["size"], "stratum": value["stratum"]}
            for group_id, value in by_class[class_name].items()
        }
        outer = split_utils.split_groups(original, 0.30, SEED, class_name)
        validation_groups = {group_id for group_id, side in outer.items() if side == "b"}
        train_pool = {group_id: original[group_id] for group_id, side in outer.items() if side == "a"}
        if not validation_groups or not train_pool:
            fallback = {group_id: {"size": value["size"], "stratum": "all"} for group_id, value in original.items()}
            outer = split_utils.split_groups(fallback, 0.30, SEED, class_name)
            validation_groups = {group_id for group_id, side in outer.items() if side == "b"}
            train_pool = {group_id: fallback[group_id] for group_id, side in outer.items() if side == "a"}
            notes.append(f"{class_name}: outer split fell back to single stratum all")

        inner = split_utils.split_groups(train_pool, 0.15, SEED, class_name) if train_pool else {}
        inner_groups = {group_id for group_id, side in inner.items() if side == "b"}
        train_groups = {group_id for group_id, side in inner.items() if side == "a"}
        if train_pool and (not inner_groups or not train_groups):
            fallback = {group_id: {"size": value["size"], "stratum": "all"} for group_id, value in train_pool.items()}
            inner = split_utils.split_groups(fallback, 0.15, SEED, class_name)
            inner_groups = {group_id for group_id, side in inner.items() if side == "b"}
            train_groups = {group_id for group_id, side in inner.items() if side == "a"}
            notes.append(f"{class_name}: inner split fell back to single stratum all")
        if not validation_groups or not inner_groups or not train_groups:
            notes.append(f"{class_name}: LOW COUNT; one or more split sides has no group")
        for group_id in train_groups:
            assignments[group_id] = "train"
        for group_id in inner_groups:
            assignments[group_id] = "inner_val"
        for group_id in validation_groups:
            assignments[group_id] = "validation"
    return assignments, notes, by_class


def safe_copy(record: dict[str, Any], destination: Path, used: set[str]) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    original_name = Path(record["absolute_path"]).name
    name = original_name
    if name in used:
        name = f"{record['md5'][:8]}_{original_name}"
    counter = 1
    while name in used:
        name = f"{record['md5'][:8]}_{counter}_{original_name}"
        counter += 1
    target = destination / name
    shutil.copy2(record["absolute_path"], target)
    used.add(name)
    return target


def write_split_outputs(
    output_root: Path,
    working_records: list[dict[str, Any]],
    assignments: dict[str, str],
) -> list[dict[str, Any]]:
    output_root.mkdir(parents=True, exist_ok=True)
    used: dict[tuple[str, str], set[str]] = defaultdict(set)
    rows: list[dict[str, Any]] = []
    for record in sorted(working_records, key=lambda row: (row["class"], row["path"])):
        split = assignments.get(record["group_id"])
        if not split:
            continue
        class_out = output_class_name(record["class"])
        target_dir = output_root / split / class_out
        target = safe_copy(record, target_dir, used[(split, class_out)])
        rows.append(
            {
                "new_path": target.relative_to(output_root).as_posix(),
                "original_path": record["path"],
                "split": split,
                "class": class_out,
                "crop": record["crop"],
                "md5": record["md5"],
                "phash_canonical": record["phash_canonical"],
                "group_id": record["group_id"],
                "variant_key": record["variant_key"],
                "width": record["width"],
                "height": record["height"],
                "exif_orientation": record["exif_orientation"],
            }
        )
    rows.sort(key=lambda row: (row["split"], row["class"], row["original_path"]))
    return rows


def manifest_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def leakage_audit(records: list[dict[str, Any]], manifest_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        import tensorflow as tf
        from PIL import Image
    except Exception as exc:
        return {"status": "SKIPPED", "reason": f"TensorFlow unavailable: {type(exc).__name__}: {exc}"}, []
    try:
        model = tf.keras.applications.MobileNetV3Small(
            include_top=False,
            weights="imagenet",
            pooling="avg",
            input_shape=(224, 224, 3),
        )
    except Exception as exc:
        return {"status": "SKIPPED", "reason": f"ImageNet weights/model unavailable: {type(exc).__name__}: {exc}"}, []

    path_to_record = {record["path"]: record for record in records}
    train_paths = [row["original_path"] for row in manifest_rows if row["split"] == "train"]
    validation_paths = [row["original_path"] for row in manifest_rows if row["split"] == "validation"]

    def batch(paths: list[str]) -> np.ndarray:
        arrays = []
        for path in paths:
            with Image.open(path_to_record[path]["absolute_path"]) as image:
                arrays.append(np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32))
        return np.stack(arrays)

    def embed(paths: list[str]) -> np.ndarray:
        outputs = []
        for start in range(0, len(paths), 64):
            values = model.predict(batch(paths[start : start + 64]), verbose=0)
            values = np.asarray(values, dtype=np.float32)
            values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
            outputs.append(values)
        return np.concatenate(outputs, axis=0) if outputs else np.empty((0, 0), dtype=np.float32)

    train_embeddings = embed(train_paths)
    similarities: list[dict[str, Any]] = []
    for start in range(0, len(validation_paths), 64):
        validation_embeddings = embed(validation_paths[start : start + 64])
        scores = validation_embeddings @ train_embeddings.T
        best = np.argmax(scores, axis=1)
        for offset, train_index in enumerate(best.tolist()):
            similarities.append(
                {
                    "validation_path": validation_paths[start + offset],
                    "train_path": train_paths[train_index],
                    "cosine_similarity": float(scores[offset, train_index]),
                }
            )
    values = np.asarray([item["cosine_similarity"] for item in similarities], dtype=np.float64)
    summary = {
        "status": "COMPLETED",
        "count": int(values.size),
        "min": float(np.min(values)) if values.size else None,
        "median": float(np.median(values)) if values.size else None,
        "p95": float(np.percentile(values, 95)) if values.size else None,
        "p99": float(np.percentile(values, 99)) if values.size else None,
        "max": float(np.max(values)) if values.size else None,
    }
    similarities.sort(key=lambda item: item["cosine_similarity"], reverse=True)
    return summary, similarities[:50]


def verify_outputs(
    records: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
    dropped_paths: set[str],
    conflict_paths: set[str],
    too_few: set[str],
    corrupt_paths: set[str],
    reproducible: bool | None,
    leakage_summary: dict[str, Any],
) -> dict[str, Any]:
    split_names = ["train", "inner_val", "validation"]
    rows_by_split = {name: [row for row in manifest_rows if row["split"] == name] for name in split_names}
    md5_sets = {name: {row["md5"] for row in rows} for name, rows in rows_by_split.items()}
    group_sets = {name: {row["group_id"] for row in rows} for name, rows in rows_by_split.items()}
    md5_overlap = any(md5_sets[a] & md5_sets[b] for index, a in enumerate(split_names) for b in split_names[index + 1 :])
    group_overlap = any(group_sets[a] & group_sets[b] for index, a in enumerate(split_names) for b in split_names[index + 1 :])
    kept_classes = sorted({row["class"] for row in manifest_rows})
    class_exceptions = []
    for class_name in kept_classes:
        present = {row["split"] for row in manifest_rows if row["class"] == class_name}
        if present != set(split_names):
            class_exceptions.append({"class": class_name, "present": sorted(present)})
    manifest_paths = {row["original_path"] for row in manifest_rows}
    excluded_paths = {
        record["path"]
        for record in records
        if record["status"] != "MAPPED" or record["class"] in too_few or record["path"] in conflict_paths
    }
    excluded_paths -= dropped_paths
    excluded_paths -= corrupt_paths
    accounting = {
        "raw_total": len(records),
        "train": len(rows_by_split["train"]),
        "inner_val": len(rows_by_split["inner_val"]),
        "validation": len(rows_by_split["validation"]),
        "dropped": len(dropped_paths),
        "excluded": len(excluded_paths),
        "corrupt": len(corrupt_paths),
    }
    accounting["sum"] = sum(accounting[key] for key in ("train", "inner_val", "validation", "dropped", "excluded", "corrupt"))
    per_class = []
    for class_name in kept_classes:
        class_rows = [row for row in manifest_rows if row["class"] == class_name]
        train = [row for row in class_rows if row["split"] == "train"]
        inner = [row for row in class_rows if row["split"] == "inner_val"]
        validation = [row for row in class_rows if row["split"] == "validation"]
        per_class.append(
            {
                "class": class_name,
                "unique_images": len(class_rows),
                "train": len(train),
                "inner_val": len(inner),
                "validation": len(validation),
                "actual_validation_pct": 100 * len(validation) / len(class_rows) if class_rows else 0.0,
                "train_variant_keys": len({row["variant_key"] for row in train}),
                "validation_variant_keys": len({row["variant_key"] for row in validation}),
            }
        )
    return {
        "phase2_ran": True,
        "no_md5_across_splits": not md5_overlap,
        "no_group_id_across_splits": not group_overlap,
        "class_exceptions": class_exceptions,
        "every_kept_class_in_all_three_splits": not class_exceptions,
        "accounting": accounting,
        "accounting_ok": accounting["sum"] == accounting["raw_total"],
        "reproducible_manifest": reproducible,
        "leakage_summary": leakage_summary,
        "per_class": per_class,
    }


def write_run_info(output_root: Path, prechecks: dict[str, Any], start_time: str) -> None:
    try:
        import importlib.metadata as metadata
        tensorflow_version = metadata.version("tensorflow")
    except Exception:
        tensorflow_version = "unavailable"
    lines = [
        f"python={sys.version}",
        f"numpy={np.__version__}",
        f"Pillow={Image.__version__}",
        f"imagehash={prechecks.get('imagehash', 'unavailable')}",
        f"tensorflow={tensorflow_version}",
        f"seed={SEED}",
        f"start_time={start_time}",
        f"phash_distance={PHASH_DISTANCE}",
        f"timestamp_gap_seconds={TIMESTAMP_GAP_SECONDS}",
        f"giant_group_limit={GIANT_GROUP_LIMIT}",
        "outer_validation_fraction=0.30",
        "inner_validation_fraction=0.15",
        f"prechecks={json.dumps(prechecks, ensure_ascii=False)}",
    ]
    (output_root / "run_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis(output_root: Path, internal_rerun: bool = False, skip_prechecks: bool = False) -> tuple[int, dict[str, Any]]:
    start_time = datetime.now().isoformat(timespec="seconds")
    if not SOURCE_DIR.is_dir():
        message = f"STOP: exact source path does not exist: {SOURCE_DIR}"
        print(message)
        return 1, {"error": message}
    if not internal_rerun and OUTPUT_DIR.exists():
        message = f"STOP: output folder already exists and will not be overwritten: {OUTPUT_DIR}"
        print(message)
        return 1, {"error": message}
    if output_root.exists() and not internal_rerun:
        message = f"STOP: output folder already exists and will not be overwritten: {output_root}"
        print(message)
        return 1, {"error": message}

    prechecks: dict[str, Any] = {
        "exact_source_exists": True,
        "source_absolute_path": str(SOURCE_DIR),
        "output_absent_at_start": not OUTPUT_DIR.exists(),
    }
    if not skip_prechecks:
        test_result = subprocess.run(
            [sys.executable, str(TEST_UTILS)],
            cwd=str(PROJECT_DIR),
            capture_output=True,
            text=True,
        )
        prechecks["test_split_utils_returncode"] = test_result.returncode
        prechecks["test_split_utils_output"] = test_result.stdout + test_result.stderr
        print(test_result.stdout, end="")
        print(test_result.stderr, end="", file=sys.stderr)
        if test_result.returncode != 0:
            message = "STOP: test_split_utils.py failed"
            print(message)
            return 1, {"error": message, "prechecks": prechecks}
    else:
        prechecks["test_split_utils"] = "skipped for internal reproducibility rerun; passed before first run"

    prechecks["numpy"] = np.__version__
    prechecks["Pillow"] = Image.__version__
    try:
        import imagehash
        prechecks["imagehash"] = getattr(imagehash, "__version__", "unknown")
    except Exception as exc:
        message = f"STOP: imagehash is not importable: {type(exc).__name__}: {exc}"
        print(message)
        return 1, {"error": message, "prechecks": prechecks}
    try:
        import importlib.metadata as metadata
        prechecks["tensorflow"] = metadata.version("tensorflow")
    except Exception:
        prechecks["tensorflow"] = "unavailable"
    source_bytes = sum(path.stat().st_size for path in SOURCE_DIR.rglob("*") if path.is_file())
    try:
        free_bytes = shutil.disk_usage(SOURCE_DIR.anchor).free
    except Exception as exc:
        message = f"STOP: could not read free disk space for {SOURCE_DIR.anchor}: {type(exc).__name__}: {exc}"
        print(message)
        return 1, {"error": message, "prechecks": prechecks}
    prechecks["source_bytes_all_files"] = source_bytes
    prechecks["required_bytes_1.1x"] = int(np.ceil(source_bytes * 1.1))
    prechecks["free_bytes_on_F"] = free_bytes
    prechecks["free_space_ok"] = free_bytes >= prechecks["required_bytes_1.1x"]
    print(f"Source: {SOURCE_DIR}")
    print(f"Free space check: {free_bytes} >= {prechecks['required_bytes_1.1x']} -> {prechecks['free_space_ok']}")
    if not prechecks["free_space_ok"]:
        message = "STOP: insufficient free disk space"
        print(message)
        return 1, {"error": message, "prechecks": prechecks}

    crops, diseases, kb_rows = read_kb()
    image_paths, class_folders, assignment, folder_infos, first_level = image_paths_and_folders()
    folder_mappings: list[dict[str, Any]] = []
    folder_by_path: dict[str, dict[str, Any]] = {}
    for item in folder_infos:
        mapping = map_folder(item["relative_path"], item["raw_name"], crops, diseases)
        mapping.update(item)
        folder_mappings.append(mapping)
        folder_by_path[item["relative_path"]] = mapping
    records = run_hashing(image_paths, skip_cache=False)
    for record in records:
        assigned_folder = assignment[Path(record["absolute_path"])]
        record["folder"] = assigned_folder.relative_to(SOURCE_DIR).as_posix()
        record["status"] = folder_by_path[record["folder"]]["status"]
        record["class"] = folder_by_path[record["folder"]]["class"]
        record["crop"] = folder_by_path[record["folder"]]["crop"]
    groups = build_groups(records, crops)
    enrich_records(records, folder_by_path, groups)
    conflicts, conflict_paths = conflict_groups(records, groups)
    class_rows, low_count, too_few, variants, exif_counts = class_statistics(records, groups, conflict_paths)
    low_count_set = set(low_count)
    too_few_set = set(too_few)

    # Build the actual phase-2 working set before applying the giant-group
    # gate. Exact duplicates, cross-class conflict components, corrupt files,
    # and too-few classes are not part of the final split and must not inflate
    # that gate.
    corrupt_paths = {record["path"] for record in records if not record["readable"]}
    dropped_paths: set[str] = set()
    dropped_rows: list[dict[str, Any]] = []
    for md5, indices in sorted(groups["exact_by_md5"].items()):
        ordered = sorted(indices, key=lambda index: records[index]["path"])
        if any(records[index]["path"] in conflict_paths for index in ordered):
            continue
        if len(ordered) > 1 and records[ordered[0]]["class"]:
            keeper = records[ordered[0]]
            for index in ordered[1:]:
                dropped_paths.add(records[index]["path"])
                dropped_rows.append(
                    {
                        "original_path": records[index]["path"],
                        "kept_path": keeper["path"],
                        "class": records[index]["class"] or "",
                        "md5": md5,
                        "group_id": records[index]["group_id"],
                        "reason": "exact duplicate; lexicographically first path kept",
                    }
                )
    working_records = [
        record
        for record in records
        if record["readable"]
        and record["status"] == "MAPPED"
        and record["path"] not in conflict_paths
        and record["path"] not in dropped_paths
        and record["class"] not in too_few_set
    ]
    working_paths = {record["path"] for record in working_records}
    working_group_rows: list[dict[str, Any]] = []
    for indices in groups["final_groups"]:
        kept = [index for index in indices if records[index]["path"] in working_paths]
        if not kept:
            continue
        labels = sorted({records[index]["class"] for index in kept if records[index]["class"]})
        paths = sorted(records[index]["path"] for index in kept)
        working_group_rows.append(
            {
                "group_id": groups["group_id_by_index"][kept[0]],
                "size": len(kept),
                "classes": labels,
                "class": labels[0] if len(labels) == 1 else "MULTI: " + " | ".join(labels),
                "first_file": paths[0],
                "members": paths,
            }
        )

    giant_groups = sorted(working_group_rows, key=lambda item: (-item["size"], item["first_file"]))[:20]
    class_final_counts = {item["class"]: item["final_unique"] for item in class_rows}
    giant_violations: list[dict[str, Any]] = []
    for item in working_group_rows:
        for class_name in item["classes"]:
            threshold = GIANT_GROUP_LIMIT * class_final_counts.get(class_name, 0)
            if threshold and item["size"] > threshold:
                giant_violations.append(
                    {
                        "group_id": item["group_id"],
                        "size": item["size"],
                        "class": class_name,
                        "group_class": item["class"],
                        "threshold_images": threshold,
                        "first_file": item["first_file"],
                    }
                )

    data = report_data_base(
        start_time,
        prechecks,
        folder_infos,
        first_level,
        folder_mappings,
        records,
        groups,
        conflicts,
        class_rows,
        variants,
        exif_counts,
        giant_groups,
    )
    data["kb_rows"] = kb_rows
    data["low_count_classes"] = low_count
    data["too_few_classes"] = too_few
    data["giant_group_violations"] = giant_violations

    if data["unmapped_folders"]:
        data["phase2_stop_reason"] = "UNMAPPED folders present"
        REPORT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        REPORT_TXT.write_text(text_report(data), encoding="utf-8")
        print(REPORT_TXT.read_text(encoding="utf-8"), end="")
        print("VERIFICATION OUTPUT")
        print(json.dumps({"phase2_ran": False, "stop_reason": data["phase2_stop_reason"]}, indent=2))
        return 1, data
    if giant_violations:
        data["phase2_stop_reason"] = "GIANT_GROUP_LIMIT exceeded"
        REPORT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        REPORT_TXT.write_text(text_report(data), encoding="utf-8")
        print(REPORT_TXT.read_text(encoding="utf-8"), end="")
        print("VERIFICATION OUTPUT")
        print(json.dumps({"phase2_ran": False, "stop_reason": data["phase2_stop_reason"], "violations": giant_violations}, indent=2))
        return 1, data

    assignments, split_notes, by_class = split_class_groups(working_records, too_few_set)
    manifest_rows = write_split_outputs(output_root, working_records, assignments)
    manifest_fields = [
        "new_path", "original_path", "split", "class", "crop", "md5", "phash_canonical",
        "group_id", "variant_key", "width", "height", "exif_orientation",
    ]
    write_csv(output_root / "split_manifest.csv", manifest_fields, manifest_rows)
    write_csv(output_root / "dropped_duplicates.csv", ["original_path", "kept_path", "class", "md5", "group_id", "reason"], sorted(dropped_rows, key=lambda row: row["original_path"]))
    conflict_rows = []
    for event in conflicts:
        for path in event["paths"]:
            record = next(record for record in records if record["path"] == path)
            conflict_rows.append(
                {
                    "original_path": path,
                    "class": record["class"] or "",
                    "md5": record["md5"],
                    "phash_canonical": record["phash_canonical"],
                    "conflict_group_id": event["group_id"],
                    "conflict_type": event["type"],
                    "conflicting_classes": "|".join(event["classes"]),
                }
            )
    write_csv(
        output_root / "excluded_conflicts.csv",
        ["original_path", "class", "md5", "phash_canonical", "conflict_group_id", "conflict_type", "conflicting_classes"],
        sorted(conflict_rows, key=lambda row: (row["original_path"], row["conflict_group_id"])),
    )
    write_run_info(output_root, prechecks, start_time)

    leakage_summary, top_pairs = leakage_audit(records, manifest_rows)
    if top_pairs:
        write_csv(output_root / "leakage_audit_top50.csv", ["validation_path", "train_path", "cosine_similarity"], top_pairs)
    first_manifest_hash = manifest_sha(output_root / "split_manifest.csv")
    reproducible: bool | None = True if internal_rerun else None
    temp_root: Path | None = None
    if not internal_rerun:
        try:
            temp_root = Path(tempfile.mkdtemp(prefix="New_Data_split_rerun_", dir=str(SOURCE_DIR.parent)))
            rerun = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--internal-rerun", "--skip-prechecks", "--output-root", str(temp_root)],
                cwd=str(PROJECT_DIR),
                capture_output=True,
                text=True,
            )
            rerun_manifest = temp_root / "split_manifest.csv"
            reproducible = rerun.returncode == 0 and rerun_manifest.is_file() and manifest_sha(rerun_manifest) == first_manifest_hash
            print(rerun.stdout, end="")
            print(rerun.stderr, end="", file=sys.stderr)
        finally:
            if temp_root and temp_root.exists():
                shutil.rmtree(temp_root)

    verification = verify_outputs(
        records,
        manifest_rows,
        dropped_paths,
        conflict_paths,
        too_few_set,
        corrupt_paths,
        reproducible,
        leakage_summary,
    )
    verification["split_notes"] = split_notes
    verification["manifest_sha256"] = first_manifest_hash
    data["phase2_ran"] = True
    data["verification"] = verification
    data["split_notes"] = split_notes
    REPORT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_TXT.write_text(text_report(data), encoding="utf-8")
    print(REPORT_TXT.read_text(encoding="utf-8"), end="")
    print("VERIFICATION OUTPUT")
    print(json.dumps(verification, indent=2, ensure_ascii=False))
    return 0, data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=str(OUTPUT_DIR))
    parser.add_argument("--internal-rerun", action="store_true")
    parser.add_argument("--skip-prechecks", action="store_true")
    args = parser.parse_args()
    code, _ = run_analysis(Path(args.output_root), args.internal_rerun, args.skip_prechecks)
    return code


if __name__ == "__main__":
    sys.exit(main())
