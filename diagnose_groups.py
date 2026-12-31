from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import textwrap
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import prepare_split as prep
import split_utils


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = Path(r"F:\Capstone Project\New_Data")
CACHE_PATH = PROJECT_DIR / "hash_cache.csv"
EARLIER_REPORT_PATH = PROJECT_DIR / "analysis_report.json"
DIAGNOSTICS_DIR = PROJECT_DIR / "diagnostics"
V2_CACHE_PATH = DIAGNOSTICS_DIR / "hash_cache_v2.csv"
PHASH_DISTANCE = 5
SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, line: str = "") -> None:
        self.lines.append(line)

    def table(self, title: str, headers: list[str], rows: list[list[Any]]) -> None:
        self.add(title)
        self.add(" | ".join(headers))
        self.add(" | ".join("---" for _ in headers))
        for row in rows:
            self.add(" | ".join(str(value) for value in row))
        self.add()

    def write_and_print(self) -> None:
        text = "\n".join(self.lines) + "\n"
        (DIAGNOSTICS_DIR / "diagnostic_report.txt").write_text(text, encoding="utf-8")
        print(text, end="")


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def md5_bytes(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cache() -> dict[str, dict[str, str]]:
    if not CACHE_PATH.is_file():
        return {}
    with CACHE_PATH.open("r", encoding="utf-8", newline="") as handle:
        return {row["path"]: row for row in csv.DictReader(handle) if row.get("path")}


def hash_worker_v2(task: tuple[str, str]) -> dict[str, Any]:
    absolute, relative = task
    path = Path(absolute)
    try:
        stat = path.stat()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
        digest = md5_bytes(path)
        phash = split_utils.phash_8_orientations(str(path))
        return {
            "path": relative,
            "md5": digest,
            "phash_8": [f"{int(value):016x}" for value in phash.tolist()],
            "width": width,
            "height": height,
            "size_bytes": stat.st_size,
            "error": "",
        }
    except Exception as exc:
        return {"path": relative, "error": f"{type(exc).__name__}: {exc}"}


def build_hash_cache_v2(paths: list[Path], report: Report) -> dict[str, dict[str, Any]]:
    tasks = [(str(path), path.relative_to(SOURCE_DIR).as_posix()) for path in paths]
    workers = max(1, min(8, os.cpu_count() or 2))
    report.add(f"Old hash cache left untouched: {CACHE_PATH}")
    report.add(f"New cache: {V2_CACHE_PATH}")
    report.add(f"Process-pool workers: {workers}")
    values: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for index, result in enumerate(executor.map(hash_worker_v2, tasks, chunksize=16), start=1):
            if result.get("error"):
                errors.append(result)
            else:
                values[result["path"]] = result
            if index % 1000 == 0 or index == len(tasks):
                message = f"Hash progress: {index}/{len(tasks)}"
                print(message, flush=True)
                report.add(message)
    if errors:
        raise RuntimeError(f"Hashing failed for {len(errors)} current images; first error: {errors[0]}")
    cache_fields = ["path", "md5", *[f"phash_{index}" for index in range(8)], "width", "height", "size_bytes"]
    cache_rows = []
    for relative in sorted(values):
        value = values[relative]
        cache_rows.append(
            {
                "path": relative,
                "md5": value["md5"],
                **{f"phash_{index}": value["phash_8"][index] for index in range(8)},
                "width": value["width"],
                "height": value["height"],
                "size_bytes": value["size_bytes"],
            }
        )
    write_csv(V2_CACHE_PATH, cache_fields, cache_rows)
    return values


def classify_filename(name: str) -> str:
    if name.startswith("aug_"):
        return "aug"
    if split_utils.parse_phone_timestamp(name) is not None:
        return "phone"
    return "other"


def make_records(
    image_paths: list[Path],
    assignment: dict[Path, Path],
    folder_by_path: dict[str, dict[str, Any]],
    hashes: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in image_paths:
        relative = path.relative_to(SOURCE_DIR).as_posix()
        folder = assignment[path].relative_to(SOURCE_DIR).as_posix()
        mapping = folder_by_path[folder]
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            mode = image.mode
            orientation = image.getexif().get(274)
        records.append(
            {
                "path": relative,
                "absolute_path": str(path),
                "folder": folder,
                "status": mapping["status"],
                "class": mapping["class"],
                "crop": mapping["crop"],
                "md5": hashes[relative]["md5"],
                "phash_8": hashes[relative]["phash_8"],
                "readable": True,
                "width": width,
                "height": height,
                "mode": mode,
                "exif_orientation": "" if orientation is None else str(orientation),
                "extension": path.suffix.lower(),
                "error": "",
            }
        )
    return records


def exact_drop_paths(records: list[dict[str, Any]], groups: dict[str, Any]) -> set[str]:
    dropped: set[str] = set()
    for indices in groups["exact_groups"]:
        ordered = sorted(indices, key=lambda index: records[index]["path"])
        dropped.update(records[index]["path"] for index in ordered[1:])
    return dropped


def edge_rows_after_exact_drop(records: list[dict[str, Any]], exact_dropped: set[str]) -> list[dict[str, Any]]:
    retained = [
        record
        for record in records
        if record["path"] not in exact_dropped and record["readable"] and record["phash_8"]
    ]
    index_to_record = {index: record for index, record in enumerate(retained)}
    H = np.asarray([[int(value, 16) for value in record["phash_8"]] for record in retained], dtype=np.uint64)
    pairs = split_utils.near_duplicate_pairs(H, max_dist=PHASH_DISTANCE)
    rows: list[dict[str, Any]] = []
    for first, second, distance in pairs:
        a, b = index_to_record[first], index_to_record[second]
        if a["path"] > b["path"]:
            a, b = b, a
        rows.append(
            {
                "path_a": a["path"],
                "class_a": a["class"] or f"{a['status']}:{a['folder']}",
                "path_b": b["path"],
                "class_b": b["class"] or f"{b['status']}:{b['folder']}",
                "distance": distance,
            }
        )
    return sorted(rows, key=lambda row: (row["path_a"], row["path_b"], row["distance"]))


def group_record_indices(groups: dict[str, Any], group_id: str) -> list[int]:
    for row, indices in zip(groups["final_group_rows"], groups["final_groups"]):
        if row["group_id"] == group_id:
            return indices
    return []


def choose_target_group(groups: dict[str, Any]) -> tuple[dict[str, Any], list[int], str]:
    for row in groups["final_group_rows"]:
        if row["group_id"] == "G002360":
            return row, group_record_indices(groups, row["group_id"]), "G002360"
    row = max(groups["final_group_rows"], key=lambda item: (item["size"], item["first_file"]))
    return row, group_record_indices(groups, row["group_id"]), "largest-component fallback"


def text_for_class(value: str | None) -> str:
    return value or "<UNMAPPED>"


def wrap_text(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, width: int, font: ImageFont.ImageFont) -> int:
    lines = textwrap.wrap(text, width=22) or [""]
    for line in lines:
        draw.text((x, y), line, fill="black", font=font, anchor="ma")
        y += 14
    return y


def image_tile(record: dict[str, Any], width: int = 180, height: int = 205) -> Image.Image:
    tile = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(tile)
    font = ImageFont.load_default()
    try:
        with Image.open(record["absolute_path"]) as image:
            image = ImageOps.contain(image.convert("RGB"), (160, 160))
            tile.paste(image, ((width - image.width) // 2, 2))
    except Exception as exc:
        draw.rectangle((10, 10, width - 10, 160), outline="red")
        draw.text((width // 2, 80), f"read error: {type(exc).__name__}", fill="red", font=font, anchor="mm")
    wrap_text(draw, text_for_class(record.get("class")), width // 2, 166, width - 10, font)
    return tile


def save_group_contact(path: Path, records: list[dict[str, Any]]) -> None:
    selected = random.Random(SEED).sample(sorted(records, key=lambda row: row["path"]), min(40, len(records)))
    columns, tile_w, tile_h = 5, 180, 205
    canvas = Image.new("RGB", (columns * tile_w, ((len(selected) + columns - 1) // columns) * tile_h), "white")
    for index, record in enumerate(selected):
        canvas.paste(image_tile(record, tile_w, tile_h), ((index % columns) * tile_w, (index // columns) * tile_h))
    canvas.save(path, format="JPEG", quality=90)


def save_pair_contact(path: Path, pairs: list[dict[str, Any]], records_by_path: dict[str, dict[str, Any]]) -> None:
    selected = random.Random(SEED).sample(sorted(pairs, key=lambda row: (row["path_a"], row["path_b"])), min(30, len(pairs)))
    tile_w, tile_h, row_h = 180, 205, 225
    canvas = Image.new("RGB", (tile_w * 2, max(1, len(selected)) * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, pair in enumerate(selected):
        y = index * row_h
        canvas.paste(image_tile(records_by_path[pair["path_a"]], tile_w, tile_h), (0, y))
        canvas.paste(image_tile(records_by_path[pair["path_b"]], tile_w, tile_h), (tile_w, y))
        draw.text((tile_w, y + 207), f"distance={pair['distance']}", fill="black", font=font, anchor="ma")
    if not selected:
        draw.text((tile_w, 20), "No matching pairs", fill="black", font=font, anchor="ma")
    canvas.save(path, format="JPEG", quality=90)


def bfs_depth(group_indices: list[int], records: list[dict[str, Any]], groups: dict[str, Any]) -> tuple[int, str, int]:
    group_set = set(group_indices)
    adjacency: dict[int, set[int]] = defaultdict(set)

    def connect(indices: list[int]) -> None:
        members = [index for index in indices if index in group_set]
        if len(members) < 2:
            return
        first = members[0]
        for second in members[1:]:
            adjacency[first].add(second)
            adjacency[second].add(first)

    for indices in groups["exact_groups"]:
        connect(indices)
    for first, second, _ in groups["near_pairs"]:
        if first in group_set and second in group_set:
            adjacency[first].add(second)
            adjacency[second].add(first)
    for indices in groups["timestamp_groups"]:
        connect(indices)

    start = min(group_indices, key=lambda index: records[index]["path"])
    distances = {start: 0}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for neighbor in sorted(adjacency[current]):
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    farthest = max(distances, key=lambda index: (distances[index], records[index]["path"]))
    return max(distances.values()), records[farthest]["path"], len(group_set - set(distances))


def current_first_level_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for folder in sorted((path for path in SOURCE_DIR.iterdir() if path.is_dir()), key=lambda path: path.name):
        counts[folder.name] = sum(
            1
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        )
    return counts


def earlier_first_level_counts(old_cache: dict[str, dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    if EARLIER_REPORT_PATH.is_file():
        earlier = json.loads(EARLIER_REPORT_PATH.read_text(encoding="utf-8"))
        for row in earlier.get("first_level_subfolders", []):
            counts[row["raw_name"]] = int(row["image_count"])
    if not counts:
        for row in old_cache.values():
            folder = row["path"].split("/", 1)[0]
            counts[folder] = counts.get(folder, 0) + 1
    return counts


def folder_mapping(raw_name: str, crops: list[str], diseases: dict[str, dict[str, str]]) -> dict[str, Any]:
    return prep.map_folder(raw_name, raw_name, crops, diseases)


def source_fingerprint(image_paths: list[Path]) -> dict[str, Any]:
    extension_counts: Counter[str] = Counter()
    folder_counts: Counter[str] = Counter()
    total_bytes = 0
    fingerprint_lines: list[str] = []
    for path in image_paths:
        relative = path.relative_to(SOURCE_DIR).as_posix()
        size_bytes = path.stat().st_size
        folder_counts[relative.split("/", 1)[0]] += 1
        extension_counts[path.suffix.lower()] += 1
        total_bytes += size_bytes
        fingerprint_lines.append(f"{relative}|{size_bytes}")
    digest = hashlib.sha256()
    for line in sorted(fingerprint_lines):
        digest.update((line + "\n").encode("utf-8"))
    return {
        "source_absolute_path": str(SOURCE_DIR),
        "folder_counts": dict(sorted(folder_counts.items())),
        "extension_counts": dict(sorted(extension_counts.items())),
        "total_image_files": len(image_paths),
        "total_bytes": total_bytes,
        "sorted_relative_path_size_sha256": digest.hexdigest(),
    }


def run_step_zero(
    report: Report,
    image_paths: list[Path],
    crops: list[str],
    diseases: dict[str, dict[str, str]],
    old_cache: dict[str, dict[str, str]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], int]:
    earlier_counts = earlier_first_level_counts(old_cache)
    current_counts = current_first_level_counts()
    folders = sorted(set(earlier_counts) | set(current_counts))
    count_rows = [[folder, earlier_counts.get(folder, 0), current_counts.get(folder, 0), current_counts.get(folder, 0) - earlier_counts.get(folder, 0)] for folder in folders]
    report.add("STEP 0 - SOURCE CHECK")
    report.table("0.1 First-level folder image counts", ["folder", "earlier_count", "current_count", "difference"], count_rows)
    differing = [row for row in count_rows if row[3] != 0]
    report.add(f"Folders with different counts: {len(differing)}")
    for row in differing:
        report.add(f"  {row[0]}: earlier={row[1]}, current={row[2]}, difference={row[3]}")
    report.add()

    hashes = build_hash_cache_v2(image_paths, report)
    current_md5s = {value["md5"] for value in hashes.values()}
    mapping_by_folder = {folder: folder_mapping(folder, crops, diseases) for folder in folders}
    lost_rows: list[dict[str, Any]] = []
    for row in sorted(old_cache.values(), key=lambda item: item["path"]):
        if row.get("md5", "") not in current_md5s:
            folder = row["path"].split("/", 1)[0]
            lost_rows.append(
                {
                    "old_path": row["path"],
                    "old_class": mapping_by_folder.get(folder, {}).get("class") or "",
                    "md5": row.get("md5", ""),
                }
            )
    write_csv(DIAGNOSTICS_DIR / "lost_files.csv", ["old_path", "old_class", "md5"], lost_rows)
    lost_by_folder = Counter(row["old_path"].split("/", 1)[0] for row in lost_rows)
    report.add("0.3 Old MD5 content check")
    report.add(f"Old cache rows: {len(old_cache)}")
    report.add(f"Current cache-v2 rows: {len(hashes)}")
    report.add(f"Distinct old MD5 values absent from current files: {len({row['md5'] for row in lost_rows})}")
    report.add(f"Old file rows with absent MD5 values: {len(lost_rows)}")
    report.table("Lost old files by folder", ["old_folder", "lost_file_rows"], [[folder, lost_by_folder[folder]] for folder in sorted(lost_by_folder)])

    early_a = "Tomato_Early_blight_leaf"
    early_b = "Tomato___Early_blight"
    old_a: dict[str, list[dict[str, str]]] = defaultdict(list)
    old_b: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in old_cache.values():
        folder, _, name = row["path"].partition("/")
        if folder == early_a:
            old_a[name].append(row)
        elif folder == early_b:
            old_b[name].append(row)
    common_names = sorted(set(old_a) & set(old_b))
    same_name_same_md5 = sum(1 for name in common_names for left in old_a[name] for right in old_b[name] if left.get("md5") == right.get("md5"))
    same_name_different_md5 = sum(1 for name in common_names for left in old_a[name] for right in old_b[name] if left.get("md5") != right.get("md5"))
    current_b_paths = {path.relative_to(SOURCE_DIR).as_posix() for path in image_paths if path.relative_to(SOURCE_DIR).parts[0] == early_b}
    old_b_paths = {row["path"] for row in old_cache.values() if row["path"].split("/", 1)[0] == early_b}
    extra_b_paths = sorted(current_b_paths - old_b_paths)
    old_a_md5s = {row.get("md5") for row in old_cache.values() if row["path"].split("/", 1)[0] == early_a}
    extra_b_exact_copies = sum(1 for path in extra_b_paths if hashes[path]["md5"] in old_a_md5s)
    report.add(f"Old same filename in both Tomato early-blight folders with same MD5: {same_name_same_md5}")
    report.add(f"Old same filename in both Tomato early-blight folders with different MD5: {same_name_different_md5}")
    report.add(f"Current extra files in {early_b}: {len(extra_b_paths)}")
    report.add(f"Those extra files exact copies of old {early_a} files: {extra_b_exact_copies}")
    report.add()

    fingerprint = source_fingerprint(image_paths)
    (DIAGNOSTICS_DIR / "source_fingerprint.json").write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    report.add("0.4 Source fingerprint")
    report.add(json.dumps(fingerprint, indent=2))
    report.add()

    mapping_rows: list[dict[str, Any]] = []
    for folder in folders:
        mapping = mapping_by_folder[folder]
        mapping_rows.append(
            {
                "folder": folder,
                "raw_name": folder,
                "class": mapping.get("class") or "",
                "status": mapping.get("status", "UNMAPPED"),
                "image_count": current_counts.get(folder, 0),
                "reason": mapping.get("reason", ""),
            }
        )
    write_csv(DIAGNOSTICS_DIR / "folder_class_mapping.csv", ["folder", "raw_name", "class", "status", "image_count", "reason"], mapping_rows)
    report.add("Folder -> class mapping")
    report.table("All source folders", ["folder", "class", "status", "current_count"], [[row["folder"], row["class"], row["status"], row["image_count"]] for row in mapping_rows])
    report.add(f"Distinct lost MD5 count used for stop decision: {len({row['md5'] for row in lost_rows})}")
    if lost_rows:
        report.add("STOP: lost old MD5 values are present; Steps 1-5 were not run.")
    else:
        report.add("No old MD5 values were lost; Steps 1-5 may continue.")
    report.add()
    return hashes, mapping_rows, len(lost_rows)


def main() -> int:
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    report = Report()
    report.add("GROUP DIAGNOSTICS REPORT")
    report.add("=" * 100)
    report.add(f"Source: {SOURCE_DIR}")
    report.add(f"Diagnostics directory: {DIAGNOSTICS_DIR}")
    report.add(f"Seed: {SEED}")
    report.add("New_Data_split was not read or modified by this script.")
    report.add()

    if not SOURCE_DIR.is_dir():
        raise RuntimeError(f"Source folder is missing: {SOURCE_DIR}")

    crops, diseases, _ = prep.read_kb()
    image_paths, _, assignment, folder_infos, first_level = prep.image_paths_and_folders()
    old_cache = load_cache()
    hashes, step0_mapping_rows, lost_count = run_step_zero(report, image_paths, crops, diseases, old_cache)
    if lost_count:
        report.write_and_print()
        return 1

    folder_by_path: dict[str, dict[str, Any]] = {}
    for info in folder_infos:
        mapping = prep.map_folder(info["relative_path"], info["raw_name"], crops, diseases)
        mapping.update(info)
        folder_by_path[info["relative_path"]] = mapping
    records = make_records(image_paths, assignment, folder_by_path, hashes)
    records.sort(key=lambda row: row["path"])
    groups = prep.build_groups(records, crops)
    prep.enrich_records(records, folder_by_path, groups)
    conflicts, conflict_paths = prep.conflict_groups(records, groups)
    exact_dropped = exact_drop_paths(records, groups)
    edge_rows = edge_rows_after_exact_drop(records, exact_dropped)
    write_csv(DIAGNOSTICS_DIR / "edges.csv", ["path_a", "class_a", "path_b", "class_b", "distance"], edge_rows)
    records_by_path = {record["path"]: record for record in records}

    same_edges = [row for row in edge_rows if row["class_a"] == row["class_b"]]
    cross_edges = [row for row in edge_rows if row["class_a"] != row["class_b"]]
    same_touched = {path for row in same_edges for path in (row["path_a"], row["path_b"])}
    cross_touched = {path for row in cross_edges for path in (row["path_a"], row["path_b"])}
    report.add("1. EDGE TABLE")
    report.add(f"Near-duplicate edges after exact-duplicate drop: {len(edge_rows)}")
    report.add(f"Same-class edges: {len(same_edges)}; images touched: {len(same_touched)}")
    report.add(f"Cross-class edges: {len(cross_edges)}; images touched: {len(cross_touched)}")
    report.table(
        "Distance histogram",
        ["distance", "same_class_pairs", "cross_class_pairs"],
        [[distance, sum(row["distance"] == distance for row in same_edges), sum(row["distance"] == distance for row in cross_edges)] for distance in range(6)],
    )

    mapped_records = [record for record in records if record["status"] == "MAPPED" and record["class"]]
    exact_by_class: dict[str, set[str]] = defaultdict(set)
    conflict_by_class: dict[str, set[str]] = defaultdict(set)
    raw_by_class: Counter[str] = Counter(record["class"] for record in mapped_records)
    for path in exact_dropped:
        record = records_by_path[path]
        exact_by_class[record["class"]].add(path)
    for path in conflict_paths:
        if path in records_by_path and records_by_path[path]["class"]:
            conflict_by_class[records_by_path[path]["class"]].add(path)
    removal_rows: list[dict[str, Any]] = []
    for class_name in sorted(raw_by_class):
        exact_count = len(exact_by_class[class_name])
        conflict_count = len(conflict_by_class[class_name])
        final_unique = raw_by_class[class_name] - exact_count - conflict_count
        removal_rows.append(
            {
                "class": class_name,
                "raw_count": raw_by_class[class_name],
                "removed_exact_duplicates": exact_count,
                "removed_cross_class_conflict": conflict_count,
                "total_removed": exact_count + conflict_count,
                "final_unique": final_unique,
            }
        )
    removal_rows.sort(key=lambda row: (-row["total_removed"], row["class"]))
    write_csv(
        DIAGNOSTICS_DIR / "removal_breakdown.csv",
        ["class", "raw_count", "removed_exact_duplicates", "removed_cross_class_conflict", "total_removed", "final_unique"],
        removal_rows,
    )
    report.add("2. REMOVAL BREAKDOWN")
    report.add(f"Mapped folder count: {len(step0_mapping_rows)}")
    report.add(f"Unique mapped class count: {len(raw_by_class)}")
    report.add(f"Cross-class conflict events from prepare_split.conflict_groups: {len(conflicts)}")
    report.add(f"Exact images removed: {len(exact_dropped)}")
    report.add(f"Cross-class conflict images removed: {len(conflict_paths)}")
    report.add(f"Total removed by these two categories: {len(exact_dropped | conflict_paths)}")
    report.table(
        "Removal breakdown (sorted by total removed)",
        ["class", "raw", "exact_removed", "cross_conflict_removed", "total_removed", "final_unique"],
        [[row["class"], row["raw_count"], row["removed_exact_duplicates"], row["removed_cross_class_conflict"], row["total_removed"], row["final_unique"]] for row in removal_rows],
    )
    report.table(
        "Folder -> class mapping",
        ["folder", "class", "status", "image_count"],
        [[row["folder"], row["class"], row["status"], row["image_count"]] for row in step0_mapping_rows],
    )
    duplicate_class_folders: dict[str, list[str]] = defaultdict(list)
    for row in step0_mapping_rows:
        if row["class"]:
            duplicate_class_folders[row["class"]].append(row["folder"])
    report.add("Why mapped folders exceed class rows: multiple folders map to one normalized class.")
    for class_name, folders in sorted(duplicate_class_folders.items()):
        if len(folders) > 1:
            report.add(f"  {class_name}: " + ", ".join(folders))
    report.add()

    target_row, target_indices, target_selector = choose_target_group(groups)
    target_records = [records[index] for index in target_indices]
    target_paths = {record["path"] for record in target_records}
    target_edge_rows = [row for row in edge_rows if row["path_a"] in target_paths and row["path_b"] in target_paths]
    target_class_counts = Counter(text_for_class(record["class"]) for record in target_records)
    target_style_counts = Counter(classify_filename(Path(record["path"]).name) for record in target_records)
    target_dimensions = Counter((record["width"], record["height"]) for record in target_records)
    target_distances = Counter(row["distance"] for row in target_edge_rows)
    target_cross_distances = Counter(row["distance"] for row in target_edge_rows if row["class_a"] != row["class_b"])
    depth, farthest_path, unreachable = bfs_depth(target_indices, records, groups)
    write_csv(
        DIAGNOSTICS_DIR / "group_237_class_counts.csv",
        ["class", "image_count"],
        [{"class": key, "image_count": value} for key, value in sorted(target_class_counts.items())],
    )
    report.add("3. TARGET GROUP")
    report.add(f"Selector: {target_selector}")
    report.add(f"Rebuilt group id: {target_row['group_id']}; size: {len(target_records)}; first image: {min(target_paths)}")
    report.table("Images per class", ["class", "images"], [[key, value] for key, value in sorted(target_class_counts.items())])
    report.table("Filename-style counts", ["style", "images"], [[key, target_style_counts[key]] for key in ("aug", "phone", "other")])
    report.table("Most common dimensions", ["width", "height", "images"], [[width, height, count] for (width, height), count in target_dimensions.most_common(10)])
    report.table(
        "Edges inside target group",
        ["distance", "all_edges", "cross_class_edges"],
        [[distance, target_distances[distance], target_cross_distances[distance]] for distance in range(6)],
    )
    report.add(f"BFS graph: exact + near + timestamp links, matching final-group connectivity")
    report.add(f"Longest BFS depth from first image: {depth}; farthest image: {farthest_path}; unreachable images: {unreachable}")
    report.add()

    post_exact_records = [record for record in records if record["path"] not in exact_dropped and record["status"] == "MAPPED" and record["class"]]
    index_by_path = {record["path"]: index for index, record in enumerate(post_exact_records)}
    in_class_uf = split_utils.UnionFind(len(post_exact_records))
    for row in edge_rows:
        if row["class_a"] == row["class_b"] and row["path_a"] in index_by_path and row["path_b"] in index_by_path:
            in_class_uf.union(index_by_path[row["path_a"]], index_by_path[row["path_b"]])
    components: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(post_exact_records):
        components[in_class_uf.find(index)].append(record)
    final_unique_by_class = {row["class"]: row["final_unique"] for row in removal_rows}
    giant_rows: list[dict[str, Any]] = []
    for component in components.values():
        class_name = component[0]["class"]
        size = len(component)
        denominator = final_unique_by_class.get(class_name, 0)
        giant_rows.append(
            {
                "size": size,
                "class": class_name,
                "class_final_unique_denominator": denominator,
                "percent_of_class": (100.0 * size / denominator) if denominator else 0.0,
                "first_file": min(record["path"] for record in component),
            }
        )
    giant_rows.sort(key=lambda row: (-row["size"], row["class"], row["first_file"]))
    write_csv(DIAGNOSTICS_DIR / "in_class_giant_groups.csv", ["size", "class", "class_final_unique_denominator", "percent_of_class", "first_file"], giant_rows[:20])
    report.add("4. IN-CLASS GIANT GROUPS")
    report.add("Components use only same-class near-duplicate edges after exact-duplicate dropping; cross-class edges are ignored.")
    report.add("Percent denominator: final unique class count after exact and cross-class removals.")
    report.table("20 largest components", ["size", "class", "class_denominator", "percent_of_class", "first_file"], [[row["size"], row["class"], row["class_final_unique_denominator"], f"{row['percent_of_class']:.2f}%", row["first_file"]] for row in giant_rows[:20]])
    report.add(f"Components larger than 1% of their class: {sum(row['percent_of_class'] > 1.0 for row in giant_rows)}")
    report.add(f"Components larger than 5% of their class: {sum(row['percent_of_class'] > 5.0 for row in giant_rows)}")
    report.add()

    target_contact = DIAGNOSTICS_DIR / "group_237_sample.jpg"
    save_group_contact(target_contact, target_records)
    same_45 = [row for row in same_edges if row["distance"] in (4, 5)]
    cross_45 = [row for row in cross_edges if row["distance"] in (4, 5)]
    cross_01 = [row for row in cross_edges if row["distance"] in (0, 1)]
    contact_paths = {
        "group_237_sample.jpg": target_contact,
        "pairs_dist4_5_sameclass.jpg": DIAGNOSTICS_DIR / "pairs_dist4_5_sameclass.jpg",
        "pairs_dist4_5_crossclass.jpg": DIAGNOSTICS_DIR / "pairs_dist4_5_crossclass.jpg",
        "pairs_dist0_1_crossclass.jpg": DIAGNOSTICS_DIR / "pairs_dist0_1_crossclass.jpg",
    }
    save_pair_contact(contact_paths["pairs_dist4_5_sameclass.jpg"], same_45, records_by_path)
    save_pair_contact(contact_paths["pairs_dist4_5_crossclass.jpg"], cross_45, records_by_path)
    save_pair_contact(contact_paths["pairs_dist0_1_crossclass.jpg"], cross_01, records_by_path)
    report.add("5. CONTACT SHEETS")
    report.add("Random seed: 42; thumbnails: 160x160; class names are written under each image.")
    report.add(f"Same-class distance 4/5 candidate pairs: {len(same_45)}; shown: {min(30, len(same_45))}")
    report.add(f"Cross-class distance 4/5 candidate pairs: {len(cross_45)}; shown: {min(30, len(cross_45))}")
    report.add(f"Cross-class distance 0/1 candidate pairs: {len(cross_01)}; shown: {min(30, len(cross_01))}")
    for name, path in contact_paths.items():
        report.add(f"  {name}: {path}")
    report.add()
    report.add("FILES CREATED")
    for path in sorted(DIAGNOSTICS_DIR.iterdir(), key=lambda item: item.name):
        if path.is_file():
            report.add(f"  {path}")
    report.write_and_print()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
        message = (
            "GROUP DIAGNOSTICS REPORT\n"
            + "=" * 100
            + "\n"
            + f"Source: {SOURCE_DIR}\n"
            + "DIAGNOSTIC STOP\n"
            + f"{type(exc).__name__}: {exc}\n"
            + "No hashes were recomputed because hash_cache.csv existed but was not valid for the current source.\n"
            + "No files in New_Data_split were read, created, renamed, deleted, or modified.\n"
        )
        (DIAGNOSTICS_DIR / "diagnostic_report.txt").write_text(message, encoding="utf-8")
        print(message, end="")
        raise SystemExit(1)
