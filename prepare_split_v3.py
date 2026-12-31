from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from split_utils import (
    UnionFind,
    near_duplicate_pairs,
    parse_phone_timestamp,
    split_groups,
    timestamp_groups,
)


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = Path(r"F:\Capstone Project\New_Data")
OUTPUT_DIR = Path(r"F:\Capstone Project\New_Data_split_v3")
DIAGNOSTICS_DIR = PROJECT_DIR / "diagnostics"
FINGERPRINT_PATH = DIAGNOSTICS_DIR / "source_fingerprint.json"
CACHE_PATH = DIAGNOSTICS_DIR / "hash_cache_v2.csv"
MAPPING_PATH = DIAGNOSTICS_DIR / "folder_class_mapping.csv"
SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EXPECTED_IMAGE_COUNT = 26484
ORIENTATION_NAMES = [
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "flip",
    "flip_rot90",
    "flip_rot180",
    "flip_rot270",
]


def die(message: str) -> None:
    print(f"STOP: {message}")
    raise SystemExit(1)


def rel_path(path: Path) -> str:
    return path.relative_to(SOURCE_DIR).as_posix()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def image_paths() -> list[Path]:
    return sorted(
        [p for p in SOURCE_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=rel_path,
    )


def source_fingerprint(paths: list[Path]) -> dict[str, Any]:
    folder_counts: Counter[str] = Counter()
    extension_counts: Counter[str] = Counter()
    total_bytes = 0
    lines: list[str] = []
    for path in paths:
        relative = rel_path(path)
        size = path.stat().st_size
        folder_counts[relative.split("/", 1)[0]] += 1
        extension_counts[path.suffix.lower()] += 1
        total_bytes += size
        lines.append(f"{relative}|{size}")
    digest = hashlib.sha256()
    for line in sorted(lines):
        digest.update((line + "\n").encode("utf-8"))
    return {
        "source_absolute_path": str(SOURCE_DIR),
        "folder_counts": dict(sorted(folder_counts.items())),
        "extension_counts": dict(sorted(extension_counts.items())),
        "total_image_files": len(paths),
        "total_bytes": total_bytes,
        "sorted_relative_path_size_sha256": digest.hexdigest(),
    }


def load_mapping(paths: list[Path]) -> tuple[dict[str, str], list[dict[str, str]]]:
    if not MAPPING_PATH.is_file():
        die(f"missing mapping: {MAPPING_PATH}")
    rows = read_csv(MAPPING_PATH)
    required = {"folder", "class", "status"}
    if not rows or not required.issubset(rows[0]):
        die("folder_class_mapping.csv has unexpected columns")
    mapping_rows = sorted(rows, key=lambda row: row.get("folder", ""))
    by_folder: dict[str, str] = {}
    for row in mapping_rows:
        folder = row.get("folder", "")
        cls = row.get("class", "")
        if not folder or not cls or row.get("status") != "MAPPED":
            die(f"mapping contains an unmapped/invalid folder row: {row}")
        if folder in by_folder and by_folder[folder] != cls:
            die(f"folder has conflicting class mappings: {folder}")
        by_folder[folder] = cls
    source_folders = sorted({rel_path(p).split("/", 1)[0] for p in paths})
    missing = sorted(set(source_folders) - set(by_folder))
    extra = sorted(set(by_folder) - set(source_folders))
    nonzero_extra = [
        folder for folder in extra
        if int(next(row.get("image_count") or 0 for row in mapping_rows if row["folder"] == folder)) != 0
    ]
    if missing or nonzero_extra:
        die(f"mapping/source folders differ; missing={missing}, extra_nonzero={nonzero_extra}")

    # The mapping key is (crop, disease); enforce that a merged class never
    # combines folder names whose first crop token differs.
    crop_by_class: dict[str, str] = {}
    for folder, cls in by_folder.items():
        crop = re.split(r"[_ ]+", folder.strip(), maxsplit=1)[0].casefold()
        prior = crop_by_class.setdefault(cls, crop)
        if prior != crop:
            die(f"class mapping would merge crops: {cls}: {prior} and {crop}")
    return by_folder, mapping_rows


def load_cache(paths: list[Path]) -> dict[str, dict[str, Any]]:
    if not CACHE_PATH.is_file():
        die(f"missing cache: {CACHE_PATH}")
    rows = read_csv(CACHE_PATH)
    expected_fields = {
        "path", "md5", "phash_0", "phash_1", "phash_2", "phash_3",
        "phash_4", "phash_5", "phash_6", "phash_7", "width", "height", "size_bytes",
    }
    if len(rows) != EXPECTED_IMAGE_COUNT:
        die(f"hash_cache_v2.csv has {len(rows)} rows; expected {EXPECTED_IMAGE_COUNT}")
    if not rows or not expected_fields.issubset(rows[0]):
        die("hash_cache_v2.csv is missing required columns")
    current_by_path = {rel_path(p): p for p in paths}
    if len(current_by_path) != len(paths):
        die("source relative paths are not unique")
    cache_paths = [row.get("path", "") for row in rows]
    if len(set(cache_paths)) != len(cache_paths):
        die("hash_cache_v2.csv contains duplicate paths")
    current_paths = set(current_by_path)
    if set(cache_paths) != current_paths:
        die(
            f"hash cache paths differ from source; missing={len(current_paths - set(cache_paths))}, "
            f"extra={len(set(cache_paths) - current_paths)}"
        )
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        path_text = row["path"]
        path = current_by_path[path_text]
        actual_size = path.stat().st_size
        if str(actual_size) != row.get("size_bytes", ""):
            die(f"cache size mismatch for {path_text}: cache={row.get('size_bytes')} disk={actual_size}")
        try:
            hashes = [int(row[f"phash_{i}"], 16) for i in range(8)]
            width = int(row["width"])
            height = int(row["height"])
            size = int(row["size_bytes"])
        except Exception as exc:
            die(f"invalid cache row for {path_text}: {exc}")
        out[path_text] = {
            "path": path_text,
            "absolute_path": path,
            "md5": row.get("md5", "").strip().lower(),
            "phash": hashes,
            "width": width,
            "height": height,
            "size_bytes": size,
        }
    return out


def pearson(first: np.ndarray, second: np.ndarray) -> float:
    left = first.astype(np.float64) - float(first.mean())
    right = second.astype(np.float64) - float(second.mean())
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def gray_orientations(path: Path) -> tuple[np.ndarray, ...]:
    with Image.open(path) as image:
        try:
            image.draft("L", (256, 256))
        except Exception:
            pass
        image = ImageOps.exif_transpose(image).convert("L")
        image.load()
        image = image.resize((32, 32), Image.Resampling.LANCZOS)
        transpose = Image.Transpose
        variants = [
            image,
            image.transpose(transpose.ROTATE_90),
            image.transpose(transpose.ROTATE_180),
            image.transpose(transpose.ROTATE_270),
            image.transpose(transpose.FLIP_LEFT_RIGHT),
            image.transpose(transpose.FLIP_LEFT_RIGHT).transpose(transpose.ROTATE_90),
            image.transpose(transpose.FLIP_LEFT_RIGHT).transpose(transpose.ROTATE_180),
            image.transpose(transpose.FLIP_LEFT_RIGHT).transpose(transpose.ROTATE_270),
        ]
        return tuple(np.asarray(variant, dtype=np.float32).reshape(-1) for variant in variants)


def verify_candidate(pair: tuple[str, str, int], records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    path_a, path_b, distance = pair
    first = gray_orientations(records[path_a]["absolute_path"])[0]
    second = gray_orientations(records[path_b]["absolute_path"])
    correlations = [pearson(first, candidate) for candidate in second]
    best = int(np.argmax(correlations))
    return {
        "path_a": path_a,
        "class_a": records[path_a]["class"],
        "path_b": path_b,
        "class_b": records[path_b]["class"],
        "distance": int(distance),
        "max_corr": float(correlations[best]),
        "best_orientation": ORIENTATION_NAMES[best],
    }


def variant_key(record: dict[str, Any]) -> str:
    name = Path(record["path"]).name
    if name.startswith("aug_"):
        style = "aug"
    elif parse_phone_timestamp(name) is not None:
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
    return f"{style}|{aspect}|{resolution}"


def initial_records(cache: dict[str, dict[str, Any]], mapping: dict[str, str]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path, cached in sorted(cache.items()):
        folder = path.split("/", 1)[0]
        record = dict(cached)
        record["class"] = mapping[folder]
        record["variant_key"] = variant_key(record)
        records[path] = record
    return records


def exact_dedup(
    records: dict[str, dict[str, Any]],
) -> tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]]:
    by_md5: dict[str, list[str]] = defaultdict(list)
    for path, record in records.items():
        by_md5[record["md5"]].append(path)
    conflict_drop: set[str] = set()
    exact_drop: set[str] = set()
    conflict_rows: list[dict[str, Any]] = []
    exact_rows: list[dict[str, Any]] = []
    for md5, paths in sorted(by_md5.items()):
        ordered = sorted(paths)
        classes = sorted({records[path]["class"] for path in ordered})
        if len(classes) > 1:
            conflict_drop.update(ordered)
            details = "|".join(classes)
            for path in ordered:
                conflict_rows.append({
                    "relative_source_path": path,
                    "class": records[path]["class"],
                    "md5": md5,
                    "conflict_type": "exact_md5_label_conflict",
                    "detail": details,
                })
        elif len(ordered) > 1:
            keep = ordered[0]
            for path in ordered[1:]:
                exact_drop.add(path)
                exact_rows.append({
                    "relative_source_path": path,
                    "class": records[path]["class"],
                    "md5": md5,
                    "kept_path": keep,
                })
    return exact_drop, conflict_drop, exact_rows, conflict_rows


def build_groups_and_split(
    records: dict[str, dict[str, Any]],
    mapping: dict[str, str],
    write_drop_logs: bool = False,
) -> dict[str, Any]:
    exact_drop, exact_conflicts, exact_rows, conflict_rows = exact_dedup(records)
    remaining = sorted(set(records) - exact_drop - exact_conflicts)
    H = np.asarray([records[path]["phash"] for path in remaining], dtype=np.uint64)
    candidates_local = near_duplicate_pairs(H, max_dist=4) if remaining else []
    candidates = [(remaining[a], remaining[b], distance) for a, b, distance in candidates_local]
    print(f"Verifying {len(candidates)} candidate pairs")
    with ThreadPoolExecutor(max_workers=min(8, max(1, os.cpu_count() or 2))) as executor:
        verified = list(executor.map(lambda pair: verify_candidate(pair, records), candidates))
    verified.sort(key=lambda row: (row["path_a"], row["path_b"]))

    cross_conflict_paths: set[str] = set()
    cross_rows: list[dict[str, Any]] = []
    dropped_conflict_pairs: list[dict[str, Any]] = []

    exact_by_md5: dict[str, list[str]] = defaultdict(list)
    for path in sorted(exact_conflicts):
        exact_by_md5[records[path]["md5"]].append(path)
    for md5, md5_paths in sorted(exact_by_md5.items()):
        for first_number, first_path in enumerate(md5_paths):
            for second_path in md5_paths[first_number + 1:]:
                if records[first_path]["class"] == records[second_path]["class"]:
                    continue
                dropped_conflict_pairs.append({
                    "path_a": first_path,
                    "class_a": records[first_path]["class"],
                    "path_b": second_path,
                    "class_b": records[second_path]["class"],
                    "phash_dist": "",
                    "max_corr": "",
                    "conflict_type": "exact_md5_cross_class",
                    "md5": md5,
                })
    for row in verified:
        if row["class_a"] != row["class_b"] and row["max_corr"] >= 0.95:
            cross_conflict_paths.update((row["path_a"], row["path_b"]))
            dropped_conflict_pairs.append({
                "path_a": row["path_a"],
                "class_a": row["class_a"],
                "path_b": row["path_b"],
                "class_b": row["class_b"],
                "phash_dist": row["distance"],
                "max_corr": f"{row['max_corr']:.9f}",
                "conflict_type": "cross_class_verified_near_duplicate",
                "md5": "",
            })
            cross_rows.append({
                "relative_source_path": row["path_a"],
                "class": row["class_a"],
                "md5": records[row["path_a"]]["md5"],
                "conflict_type": "cross_class_verified_near_duplicate",
                "detail": f"pair={row['path_b']};distance={row['distance']};max_corr={row['max_corr']:.9f}",
            })
            cross_rows.append({
                "relative_source_path": row["path_b"],
                "class": row["class_b"],
                "md5": records[row["path_b"]]["md5"],
                "conflict_type": "cross_class_verified_near_duplicate",
                "detail": f"pair={row['path_a']};distance={row['distance']};max_corr={row['max_corr']:.9f}",
            })

    all_conflict_paths = exact_conflicts | cross_conflict_paths
    working_paths = sorted(set(records) - exact_drop - all_conflict_paths)
    index_by_path = {path: index for index, path in enumerate(working_paths)}
    uf = UnionFind(len(working_paths))
    pixel_uf = UnionFind(len(working_paths))
    for row in verified:
        if row["path_a"] not in index_by_path or row["path_b"] not in index_by_path:
            continue
        if row["class_a"] == row["class_b"] and row["max_corr"] >= 0.95:
            first_index = index_by_path[row["path_a"]]
            second_index = index_by_path[row["path_b"]]
            uf.union(first_index, second_index)
            pixel_uf.union(first_index, second_index)

    timestamp_items = [(Path(path).name, records[path]["class"]) for path in working_paths]
    timestamp_edges: list[tuple[int, int]] = []
    for group in timestamp_groups(timestamp_items, max_gap_seconds=60):
        for index in group[1:]:
            timestamp_edges.append((group[0], index))
            uf.union(group[0], index)

    by_root: dict[int, list[str]] = defaultdict(list)
    for index, path in enumerate(working_paths):
        by_root[uf.find(index)].append(path)
    members = sorted((sorted(paths) for paths in by_root.values()), key=lambda paths: paths[0])
    group_by_path: dict[str, str] = {}
    groups: dict[str, dict[str, Any]] = {}
    for number, group_paths in enumerate(members, start=1):
        gid = f"G{number:06d}"
        first = records[group_paths[0]]
        first_index = index_by_path[group_paths[0]]
        pixel_root = pixel_uf.find(first_index)
        pixel_members = sum(
            1 for path in group_paths if pixel_uf.find(index_by_path[path]) == pixel_root
        )
        timestamp_values = [
            parse_phone_timestamp(Path(path).name)
            for path in group_paths
        ]
        timestamp_values = [value for value in timestamp_values if value is not None]
        time_span = (
            int((max(timestamp_values) - min(timestamp_values)).total_seconds())
            if len(timestamp_values) >= 2 else ""
        )
        group = {
            "group_id": gid,
            "members": group_paths,
            "size": len(group_paths),
            "class": first["class"],
            "stratum": first["variant_key"],
            "first_path": group_paths[0],
            "timestamp_only_members": len(group_paths) - pixel_members,
            "verified_pixel_edge_members": max(0, pixel_members - 1),
            "timestamp_span_seconds": time_span,
        }
        groups[gid] = group
        for path in group_paths:
            group_by_path[path] = gid

    class_unique = Counter(records[path]["class"] for path in working_paths)
    large_group_rows = []
    for group in groups.values():
        percent = 100.0 * group["size"] / class_unique[group["class"]]
        if 2.0 <= percent <= 5.0 and group["size"] <= 60:
            large_group_rows.append({
                "class": group["class"],
                "size": group["size"],
                "percent_of_class": round(percent, 4),
                "timestamp_only_members": group["timestamp_only_members"],
                "verified_pixel_edge_members": group["verified_pixel_edge_members"],
                "timestamp_span_seconds": group["timestamp_span_seconds"],
                "sample_paths": " | ".join(group["members"][:5]),
            })
    large_group_rows.sort(key=lambda row: (-row["size"], row["class"], row["sample_paths"]))
    if large_group_rows:
        print("LARGE GROUPS 2%-5%")
        print(fmt_table(
            ["class", "size", "% of class", "timestamp-only members", "verified pixel-edge members", "timestamp span seconds", "5 sample paths"],
            [[
                row["class"], row["size"], row["percent_of_class"],
                row["timestamp_only_members"], row["verified_pixel_edge_members"],
                row["timestamp_span_seconds"], row["sample_paths"],
            ] for row in large_group_rows],
        ))
    giant = [
        group for group in groups.values()
        if group["size"] > 60 or group["size"] > 0.05 * class_unique[group["class"]]
    ]
    if giant:
        print("GIANT GROUP GUARD")
        print(fmt_table(
            ["class", "size", "% of class", "timestamp-only members", "verified pixel-edge members", "timestamp span seconds", "5 sample paths"],
            [[
                group["class"], group["size"],
                round(100.0 * group["size"] / class_unique[group["class"]], 4),
                group["timestamp_only_members"], group["verified_pixel_edge_members"],
                group["timestamp_span_seconds"], " | ".join(group["members"][:5]),
            ] for group in sorted(giant, key=lambda item: (-item["size"], item["class"], item["first_path"]))],
        ))
        die("a group exceeds 60 images or 5% of its class")

    assignments: dict[str, str] = {}
    for class_name in sorted(class_unique):
        class_groups = {
            gid: {"size": group["size"], "stratum": group["stratum"]}
            for gid, group in groups.items() if group["class"] == class_name
        }
        outer = split_groups(class_groups, 0.30, SEED, "outer")
        if len(class_groups) > 1 and (not any(side == "a" for side in outer.values()) or not any(side == "b" for side in outer.values())):
            fallback = {gid: {"size": value["size"], "stratum": "all"} for gid, value in class_groups.items()}
            outer = split_groups(fallback, 0.30, SEED, "outer")
        validation_groups = {gid for gid, side in outer.items() if side == "b"}
        pool = {gid: class_groups[gid] for gid, side in outer.items() if side == "a"}
        inner = split_groups(pool, 0.15, SEED, "inner") if pool else {}
        if len(pool) > 1 and (not any(side == "a" for side in inner.values()) or not any(side == "b" for side in inner.values())):
            fallback = {gid: {"size": value["size"], "stratum": "all"} for gid, value in pool.items()}
            inner = split_groups(fallback, 0.15, SEED, "inner")
        for gid, side in inner.items():
            assignments[gid] = "inner_val" if side == "b" else "train"
        for gid in validation_groups:
            assignments[gid] = "validation"

    plan_rows: list[dict[str, Any]] = []
    for path in sorted(working_paths):
        record = records[path]
        gid = group_by_path[path]
        plan_rows.append({
            "relative_source_path": path,
            "class": record["class"],
            "group_id": gid,
            "split": assignments[gid],
            "md5": record["md5"],
            "variant_key": record["variant_key"],
        })
    plan_rows.sort(key=lambda row: (row["split"], row["class"], row["relative_source_path"]))

    if write_drop_logs:
        write_csv(
            DIAGNOSTICS_DIR / "dropped_exact_duplicates_v2.csv",
            ["relative_source_path", "class", "md5", "kept_path"],
            sorted(exact_rows, key=lambda row: row["relative_source_path"]),
        )
        combined_conflicts = exact_rows_from_conflict(exact_rows, exact_conflicts, records) + conflict_rows + cross_rows
        unique_conflicts: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for row in combined_conflicts:
            key = (row["relative_source_path"], row["class"], row["md5"], row["conflict_type"])
            unique_conflicts[key] = row
        write_csv(
            DIAGNOSTICS_DIR / "dropped_label_conflicts_v2.csv",
            ["relative_source_path", "class", "md5", "conflict_type", "detail"],
            sorted(unique_conflicts.values(), key=lambda row: (row["relative_source_path"], row["conflict_type"])),
        )

    return {
        "records": records,
        "verified": verified,
        "exact_drop": exact_drop,
        "conflict_drop": all_conflict_paths,
        "working_paths": working_paths,
        "groups": groups,
        "group_by_path": group_by_path,
        "assignments": assignments,
        "plan_rows": plan_rows,
        "exact_rows": exact_rows,
        "cross_rows": cross_rows,
        "dropped_conflict_pairs": dropped_conflict_pairs,
        "raw_count": len(records),
        "large_groups_2_to_5pct": large_group_rows,
    }


def exact_rows_from_conflict(
    exact_rows: list[dict[str, Any]], exact_conflicts: set[str], records: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    # Exact label conflicts are already represented in the main conflict list
    # below; this helper intentionally returns no duplicate rows.
    del exact_rows, exact_conflicts, records
    return []


def manifest_bytes(rows: list[dict[str, Any]]) -> bytes:
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=["relative_source_path", "class", "group_id", "split", "md5", "variant_key"],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def copied_name(path: str) -> str:
    source_folder = path.split("/", 1)[0]
    return f"{source_folder}__{Path(path).name}"


def copy_and_verify(plan: dict[str, Any]) -> dict[str, int]:
    counts: Counter[tuple[str, str]] = Counter()
    used: set[tuple[str, str, str]] = set()
    for row in plan["plan_rows"]:
        path = row["relative_source_path"]
        split = row["split"]
        cls = row["class"]
        target_dir = OUTPUT_DIR / split / cls
        target_dir.mkdir(parents=True, exist_ok=True)
        name = copied_name(path)
        key = (split, cls, name)
        if key in used:
            die(f"copied filename collision: {split}/{cls}/{name}")
        used.add(key)
        source = SOURCE_DIR / Path(path)
        source_md5 = md5_file(source)
        if source_md5 != row["md5"]:
            die(f"source MD5 differs from cache for {path}")
        target = target_dir / name
        shutil.copy2(source, target)
        if md5_file(target) != source_md5:
            die(f"copied MD5 mismatch for {path}")
        counts[(split, cls)] += 1
    return {f"{split}|{cls}": count for (split, cls), count in sorted(counts.items())}


def fmt_table(headers: list[str], rows: list[list[Any]]) -> str:
    text_rows = [[str(value) for value in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in text_rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    sep = " | ".join("-" * width for width in widths)
    lines = [" | ".join(header.ljust(widths[i]) for i, header in enumerate(headers)), sep]
    lines += [" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) for row in text_rows]
    return "\n".join(lines)


def class_rows(plan: dict[str, Any], mapping_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    records = plan["records"]
    classes = sorted({row["class"] for row in mapping_rows})
    raw = Counter(record["class"] for record in records.values())
    exact = Counter(records[path]["class"] for path in plan["exact_drop"])
    conflict = Counter(records[path]["class"] for path in plan["conflict_drop"])
    split_counts = Counter((row["class"], row["split"]) for row in plan["plan_rows"])
    rows = []
    for cls in classes:
        unique = sum(split_counts[(cls, split)] for split in ("train", "inner_val", "validation"))
        val = split_counts[(cls, "validation")]
        pct = 100.0 * val / unique if unique else 0.0
        rows.append({
            "class": cls,
            "raw": raw[cls],
            "exact_removed": exact[cls],
            "conflict_removed": conflict[cls],
            "unique": unique,
            "train": split_counts[(cls, "train")],
            "inner_val": split_counts[(cls, "inner_val")],
            "validation": val,
            "realized_validation_pct": round(pct, 4),
            "flag": "WARNING" if pct < 27.0 or pct > 33.0 else "",
        })
    return rows


def variant_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str, str]] = Counter(
        (row["class"], row["variant_key"], row["split"]) for row in plan["plan_rows"]
    )
    keys = sorted({(row["class"], row["variant_key"]) for row in plan["plan_rows"]})
    rows = []
    for cls, key in keys:
        vals = {split: counts[(cls, key, split)] for split in ("train", "inner_val", "validation")}
        total = sum(vals.values())
        rows.append({
            "class": cls,
            "variant_key": key,
            "total": total,
            **vals,
            "flag": "WARNING" if total >= 3 and any(vals[split] == 0 for split in ("train", "inner_val", "validation")) else "",
        })
    return rows


def group_rows(plan: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group in plan["groups"].values():
        by_class[group["class"]].append(group)
    class_unique = Counter(records_class(plan, path) for path in plan["working_paths"])
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for cls in sorted(by_class):
        ordered = sorted(by_class[cls], key=lambda group: (-group["size"], group["first_path"]))
        for rank, group in enumerate(ordered[:10], start=1):
            rows.append({
                "class": cls,
                "rank": rank,
                "group_id": group["group_id"],
                "size": group["size"],
                "class_unique": class_unique[cls],
                "percent_of_class": round(100.0 * group["size"] / class_unique[cls], 4),
            })
        summary.append({
            "class": cls,
            "group_count": len(ordered),
            "groups_larger_than_1pct": sum(group["size"] > 0.01 * class_unique[cls] for group in ordered),
        })
    return rows, summary


def records_class(plan: dict[str, Any], path: str) -> str:
    return plan["records"][path]["class"]


def verify_outputs(plan: dict[str, Any], copy_counts: dict[str, int], manifest_path: Path, second_plan: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    rows = plan["plan_rows"]
    checks: list[dict[str, Any]] = []
    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        group_splits[row["group_id"]].add(row["split"])
    checks.append({"check": "No group appears in more than one split", "status": "PASS" if all(len(v) == 1 for v in group_splits.values()) else "FAIL"})

    md5_splits: dict[str, set[str]] = defaultdict(set)
    md5_classes: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        md5_splits[row["md5"]].add(row["split"])
        md5_classes[row["md5"]].add(row["class"])
    md5_ok = all(len(v) == 1 for v in md5_splits.values()) and all(len(v) == 1 for v in md5_classes.values())
    checks.append({"check": "No MD5 appears in more than one split or class", "status": "PASS" if md5_ok else "FAIL"})

    split_by_path = {row["relative_source_path"]: row["split"] for row in rows}
    leakage = 0
    residual = 0
    for edge in plan["verified"]:
        if edge["class_a"] != edge["class_b"] or edge["path_a"] not in split_by_path or edge["path_b"] not in split_by_path:
            continue
        sa, sb = split_by_path[edge["path_a"]], split_by_path[edge["path_b"]]
        if {sa, sb} == {"validation", "train"}:
            if edge["distance"] <= 4 and edge["max_corr"] >= 0.95:
                leakage += 1
            if edge["distance"] <= 4 and 0.90 <= edge["max_corr"] < 0.95:
                residual += 1
        if {sa, sb} == {"validation", "inner_val"} and edge["distance"] <= 4 and edge["max_corr"] >= 0.95:
            leakage += 1
    checks.append({"check": "Validation has no same-class train/inner_val pair with dist <=4 and corr >=0.95", "status": "PASS" if leakage == 0 else "FAIL"})

    second_bytes = manifest_bytes(second_plan["plan_rows"])
    first_bytes = manifest_path.read_bytes()
    checks.append({"check": "Second in-memory Steps 1-3 manifest is byte-identical", "status": "PASS" if first_bytes == second_bytes else "FAIL"})

    expected_counts = Counter((row["split"], row["class"]) for row in rows)
    filesystem_ok = True
    for (split, cls), expected in expected_counts.items():
        actual = len([p for p in (OUTPUT_DIR / split / cls).iterdir() if p.is_file()])
        if actual != expected or copy_counts.get(f"{split}|{cls}", 0) != expected:
            filesystem_ok = False
    checks.append({"check": "Copied file counts per split/class match manifest", "status": "PASS" if filesystem_ok else "FAIL"})
    if any(item["status"] == "FAIL" for item in checks):
        print("FAIL: one or more verification checks failed")
    return checks, residual


def report_data(plan: dict[str, Any], mapping_rows: list[dict[str, str]], checks: list[dict[str, Any]], residual: int) -> tuple[dict[str, Any], str]:
    cls_rows = class_rows(plan, mapping_rows)
    vars_rows = variant_rows(plan)
    grp_rows, grp_summary = group_rows(plan)
    raw = plan["raw_count"]
    kept = len(plan["working_paths"])
    exact_removed = len(plan["exact_drop"])
    conflict_removed = len(plan["conflict_drop"])
    total_data = {
        "raw": raw,
        "kept": kept,
        "exact_removed": exact_removed,
        "conflict_removed": conflict_removed,
        "raw_equals_kept_plus_removed": raw == kept + exact_removed + conflict_removed,
    }
    mapping_table = [
        {"folder": row["folder"], "class": row["class"], "image_count": int(row.get("image_count") or 0)}
        for row in sorted(mapping_rows, key=lambda row: row["folder"])
    ]
    data = {
        "source": str(SOURCE_DIR),
        "output": str(OUTPUT_DIR),
        "seed": SEED,
        "class_table": cls_rows,
        "variant_coverage": vars_rows,
        "group_size_distribution": grp_rows,
        "groups_over_1pct": grp_summary,
        "large_groups_2_to_5pct": plan["large_groups_2_to_5pct"],
        "totals": total_data,
        "folder_to_class_mapping": mapping_table,
        "verification": checks,
        "residual_risk_same_class_validation_train_dist_le4_corr_090_095": residual,
    }

    text: list[str] = []
    text.append("STEP 4.1 PER-CLASS TABLE")
    text.append(fmt_table(
        ["class", "raw", "exact_removed", "conflict_removed", "unique", "train", "inner_val", "validation", "validation_%", "flag"],
        [[row["class"], row["raw"], row["exact_removed"], row["conflict_removed"], row["unique"], row["train"], row["inner_val"], row["validation"], row["realized_validation_pct"], row["flag"]] for row in cls_rows],
    ))
    text.append("\nSTEP 4.2 VARIANT COVERAGE")
    text.append(fmt_table(
        ["class", "variant_key", "total", "train", "inner_val", "validation", "flag"],
        [[row["class"], row["variant_key"], row["total"], row["train"], row["inner_val"], row["validation"], row["flag"]] for row in vars_rows],
    ))
    text.append("\nSTEP 4.3 GROUP SIZE DISTRIBUTION (LARGEST 10 PER CLASS)")
    text.append(fmt_table(
        ["class", "rank", "group_id", "size", "class_unique", "percent_of_class"],
        [[row["class"], row["rank"], row["group_id"], row["size"], row["class_unique"], row["percent_of_class"]] for row in grp_rows],
    ))
    text.append("\nGroups larger than 1% of class")
    text.append(fmt_table(
        ["class", "group_count", "groups_larger_than_1pct"],
        [[row["class"], row["group_count"], row["groups_larger_than_1pct"]] for row in grp_summary],
    ))
    text.append("\nSTEP 4.4 TOTALS")
    text.append(fmt_table(
        ["raw", "kept", "exact_removed", "conflict_removed", "sum_check"],
        [[raw, kept, exact_removed, conflict_removed, total_data["raw_equals_kept_plus_removed"]]],
    ))
    text.append("\nLARGE GROUPS 2%-5%")
    text.append(fmt_table(
        ["class", "size", "% of class", "timestamp-only members", "verified pixel-edge members", "timestamp span seconds", "5 sample paths"],
        [[
            row["class"], row["size"], row["percent_of_class"],
            row["timestamp_only_members"], row["verified_pixel_edge_members"],
            row["timestamp_span_seconds"], row["sample_paths"],
        ] for row in plan["large_groups_2_to_5pct"]],
    ))
    text.append("\nFolder-to-class mapping")
    text.append(fmt_table(
        ["folder", "class", "image_count"],
        [[row["folder"], row["class"], row["image_count"]] for row in mapping_table],
    ))
    text.append("\nSTEP 5 PASS/FAIL")
    text.append(fmt_table(["check", "status"], [[row["check"], row["status"]] for row in checks]))
    text.append(f"\nResidual-risk number: {residual}")
    return data, "\n".join(text) + "\n"


def main() -> int:
    if OUTPUT_DIR.exists():
        die(f"output folder already exists: {OUTPUT_DIR}")
    if not SOURCE_DIR.is_dir():
        die(f"source folder missing: {SOURCE_DIR}")
    if not FINGERPRINT_PATH.is_file():
        die(f"missing source fingerprint: {FINGERPRINT_PATH}")

    paths = image_paths()
    expected_fingerprint = json.loads(FINGERPRINT_PATH.read_text(encoding="utf-8"))
    actual_fingerprint = source_fingerprint(paths)
    if actual_fingerprint != expected_fingerprint:
        print(json.dumps({"expected": expected_fingerprint, "actual": actual_fingerprint}, indent=2))
        die("source fingerprint mismatch")
    if len(paths) != EXPECTED_IMAGE_COUNT:
        die(f"source has {len(paths)} images; expected {EXPECTED_IMAGE_COUNT}")
    mapping, mapping_rows = load_mapping(paths)
    cache = load_cache(paths)
    records = initial_records(cache, mapping)
    first_plan = build_groups_and_split(records, mapping, write_drop_logs=False)
    second_plan = build_groups_and_split(records, mapping, write_drop_logs=False)

    # Do not create the output tree until all source checks, grouping, split
    # planning, giant-group guard, and deterministic second-run checks pass.
    output_manifest = manifest_bytes(first_plan["plan_rows"])
    if output_manifest != manifest_bytes(second_plan["plan_rows"]):
        die("in-memory Steps 1-3 plans differ before output creation")
    OUTPUT_DIR.mkdir(parents=False, exist_ok=False)
    manifest_path = OUTPUT_DIR / "split_manifest.csv"
    manifest_path.write_bytes(output_manifest)
    copy_counts = copy_and_verify(first_plan)

    conflict_fields = ["path_a", "class_a", "path_b", "class_b", "phash_dist", "max_corr", "conflict_type", "md5"]
    conflict_path = OUTPUT_DIR / "dropped_label_conflicts.csv"
    write_csv(conflict_path, conflict_fields, first_plan["dropped_conflict_pairs"])
    print("DROPPED_LABEL_CONFLICTS")
    print(fmt_table(
        conflict_fields,
        [[row[field] for field in conflict_fields] for row in first_plan["dropped_conflict_pairs"]],
    ))

    checks, residual = verify_outputs(first_plan, copy_counts, manifest_path, second_plan)
    data, report_text = report_data(first_plan, mapping_rows, checks, residual)
    (OUTPUT_DIR / "analysis_report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "analysis_report.txt").write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Created output: {OUTPUT_DIR}")
    if any(row["status"] == "FAIL" for row in checks):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


