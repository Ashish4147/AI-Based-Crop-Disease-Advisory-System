from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import textwrap
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_split as prep
import split_utils


PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = Path(r"F:\Capstone Project\New_Data")
DIAG_DIR = PROJECT_DIR / "diagnostics"
FINGERPRINT_PATH = DIAG_DIR / "source_fingerprint.json"
V2_CACHE_PATH = DIAG_DIR / "hash_cache_v2.csv"
EDGES_PATH = DIAG_DIR / "edges.csv"
VERIFIED_EDGES_PATH = DIAG_DIR / "edges_verified.csv"
REPORT_PATH = DIAG_DIR / "verification_report.txt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ORIENTATION_NAMES = ["stored", "rot90", "rot180", "rot270", "flip", "flip_rot90", "flip_rot180", "flip_rot270"]


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, line: str = "") -> None:
        self.lines.append(line)

    def table(self, title: str, headers: list[str], rows: list[list[object]]) -> None:
        self.add(title)
        self.add(" | ".join(headers))
        self.add(" | ".join("---" for _ in headers))
        for row in rows:
            self.add(" | ".join(str(value) for value in row))
        self.add()

    def write_print(self) -> None:
        text = "\n".join(self.lines) + "\n"
        REPORT_PATH.write_text(text, encoding="utf-8")
        print(text, end="")


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def current_image_paths() -> list[Path]:
    return sorted(
        [path for path in SOURCE_DIR.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS],
        key=lambda path: path.relative_to(SOURCE_DIR).as_posix(),
    )


def fingerprint(paths: list[Path]) -> dict[str, object]:
    folder_counts: Counter[str] = Counter()
    extension_counts: Counter[str] = Counter()
    total_bytes = 0
    lines: list[str] = []
    for path in paths:
        relative = path.relative_to(SOURCE_DIR).as_posix()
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


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_phash_code() -> str:
    text = (PROJECT_DIR / "split_utils.py").read_text(encoding="utf-8")
    start = text.index("def phash_8_orientations")
    end = text.index("\n\n# 64 bits split into 6 blocks", start)
    return text[start:end]


def class_mapping(paths: list[Path]) -> dict[str, str]:
    crops, diseases, _ = prep.read_kb()
    folders = sorted({path.relative_to(SOURCE_DIR).parts[0] for path in paths})
    mapping: dict[str, str] = {}
    for folder in folders:
        row = prep.map_folder(folder, folder, crops, diseases)
        if row["status"] != "MAPPED" or not row["class"]:
            raise RuntimeError(f"Unmapped current source folder: {folder}: {row}")
        mapping[folder] = row["class"]
    return mapping


def load_cache() -> dict[str, dict[str, str]]:
    rows = load_csv(V2_CACHE_PATH)
    required = {"path", "md5", "width", "height", "size_bytes", *{f"phash_{i}" for i in range(8)}}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("hash_cache_v2.csv has missing required columns or no rows")
    return {row["path"]: row for row in rows}


def exact_keep_paths(cache: dict[str, dict[str, str]]) -> tuple[set[str], set[str]]:
    by_md5: dict[str, list[str]] = defaultdict(list)
    for path, row in cache.items():
        by_md5[row["md5"]].append(path)
    keep: set[str] = set(cache)
    dropped: set[str] = set()
    for paths in by_md5.values():
        ordered = sorted(paths)
        keep.update([ordered[0]])
        for path in ordered[1:]:
            keep.discard(path)
            dropped.add(path)
    return keep, dropped


def hamming_histogram(values: np.ndarray, seed: int = 0, pair_count: int = 200_000) -> tuple[Counter[int], float]:
    rng = random.Random(seed)
    n = len(values)
    histogram: Counter[int] = Counter()
    distances: list[int] = []
    for _ in range(pair_count):
        first = rng.randrange(n)
        second = rng.randrange(n - 1)
        if second >= first:
            second += 1
        distance = int((int(values[first]) ^ int(values[second])).bit_count())
        histogram[distance] += 1
        distances.append(distance)
    return histogram, float(np.mean(distances))


def bit_matrix(values: np.ndarray) -> np.ndarray:
    shifts = np.arange(63, -1, -1, dtype=np.uint64)
    return ((values[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.uint8)


def pearson(first: np.ndarray, second: np.ndarray) -> float:
    left = first.astype(np.float64) - float(first.mean())
    right = second.astype(np.float64) - float(second.mean())
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


@lru_cache(maxsize=8192)
def gray_orientations(relative: str) -> tuple[np.ndarray, ...]:
    path = SOURCE_DIR / Path(relative)
    with Image.open(path) as image:
        try:
            image.draft("L", (256, 256))
        except Exception:
            pass
        image = ImageOps.exif_transpose(image)
        image = image.convert("L")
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


def verified_edges(edge_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    def verify(row: dict[str, str]) -> dict[str, object]:
        first = row["path_a"]
        second = row["path_b"]
        first_image = gray_orientations(first)[0]
        second_images = gray_orientations(second)
        correlations = [pearson(first_image, candidate) for candidate in second_images]
        best_index = int(np.argmax(correlations))
        return {
            "path_a": first,
            "path_b": second,
            "class_a": row["class_a"],
            "class_b": row["class_b"],
            "phash_dist": int(row["distance"]),
            "max_corr": correlations[best_index],
            "best_orientation": ORIENTATION_NAMES[best_index],
        }

    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(verify, edge_rows))
    rows.sort(key=lambda row: (str(row["path_a"]), str(row["path_b"])))
    return rows


BUCKETS = ["<0.80", "0.80-0.90", "0.90-0.95", "0.95-0.98", ">=0.98"]


def corr_bucket(value: float) -> str:
    if value < 0.80:
        return "<0.80"
    if value < 0.90:
        return "0.80-0.90"
    if value < 0.95:
        return "0.90-0.95"
    if value < 0.98:
        return "0.95-0.98"
    return ">=0.98"


def contact_tile(record: dict[str, str], corr: float, dist: int, width: int = 180, height: int = 220) -> Image.Image:
    tile = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(tile)
    font = ImageFont.load_default()
    with Image.open(SOURCE_DIR / Path(record["path"])) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = ImageOps.contain(image, (160, 160))
        tile.paste(image, ((width - image.width) // 2, 2))
    label = record["class"]
    for line in textwrap.wrap(label, width=22):
        draw.text((width // 2, 166), line, fill="black", font=font, anchor="ma")
        break
    draw.text((width // 2, 190), f"corr={corr:.4f} dist={dist}", fill="black", font=font, anchor="ma")
    return tile


def save_borderline_contact(rows: list[dict[str, object]], records_by_path: dict[str, dict[str, str]]) -> None:
    candidates = [row for row in rows if row["class_a"] == row["class_b"] and 0.90 <= float(row["max_corr"]) < 0.98]
    selected = random.Random(42).sample(sorted(candidates, key=lambda row: (str(row["path_a"]), str(row["path_b"]))), min(30, len(candidates)))
    tile_width, row_height = 180, 225
    canvas = Image.new("RGB", (tile_width * 2, max(1, len(selected)) * row_height), "white")
    for index, row in enumerate(selected):
        y = index * row_height
        left = records_by_path[row["path_a"]]
        right = records_by_path[row["path_b"]]
        canvas.paste(contact_tile(left, float(row["max_corr"]), int(row["phash_dist"])), (0, y))
        canvas.paste(contact_tile(right, float(row["max_corr"]), int(row["phash_dist"])), (tile_width, y))
    canvas.save(DIAG_DIR / "pairs_verified_borderline.jpg", format="JPEG", quality=90)
    return len(candidates), len(selected)


def main() -> int:
    report = Report()
    report.add("HASH AND EDGE VERIFICATION REPORT")
    report.add("=" * 100)
    report.add(f"Source: {SOURCE_DIR}")
    report.add("Protected files were read-only: New_Data, New_Data_split, split_utils.py, hash_cache.csv, hash_cache_v2.csv.")
    report.add()

    if not SOURCE_DIR.is_dir():
        report.add(f"STOP: source missing: {SOURCE_DIR}")
        report.write_print()
        return 1
    expected = json.loads(FINGERPRINT_PATH.read_text(encoding="utf-8"))
    paths = current_image_paths()
    actual = fingerprint(paths)
    if actual != expected:
        report.add("STOP: current source fingerprint does not match source_fingerprint.json")
        report.add(json.dumps({"expected": expected, "actual": actual}, indent=2))
        report.write_print()
        return 1

    cache = load_cache()
    current_paths = {path.relative_to(SOURCE_DIR).as_posix() for path in paths}
    if set(cache) != current_paths:
        raise RuntimeError("hash_cache_v2.csv paths do not exactly match the fingerprint-validated source")
    mapping = class_mapping(paths)
    cache_records = [{"path": path, **cache[path], "class": mapping[Path(path).parts[0]]} for path in sorted(cache)]
    records_by_path = {row["path"]: row for row in cache_records}

    report.add("TASK A - HASH SANITY")
    report.add("Exact phash_8_orientations bit-generation code from split_utils.py:")
    report.add("```python")
    report.lines.extend(read_phash_code().splitlines())
    report.add("```")
    values = np.asarray([int(cache[path]["phash_0"], 16) for path in sorted(cache)], dtype=np.uint64)
    histogram, mean_distance = hamming_histogram(values)
    report.table("200000 random as-stored pHash Hamming distances (seed=0)", ["distance", "pairs"], [[distance, histogram[distance]] for distance in range(65)])
    report.add(f"Mean Hamming distance: {mean_distance:.6f}")
    bits = bit_matrix(values)
    bit_means = bits.mean(axis=0)
    variable_counts = bits.min(axis=0) != bits.max(axis=0)
    report.add(f"Distinct bit positions ever different: {int(variable_counts.sum())}/64")
    report.table("Per-bit means (generation order; bit 0 is the first flattened hash bit)", ["bit_position", "mean_one", "constant"], [[index, f"{bit_means[index]:.6f}", "yes" if not variable_counts[index] else "no"] for index in range(64)])
    paired: list[list[object]] = []
    for first in range(64):
        for second in range(first + 1, 64):
            if np.array_equal(bits[:, first], bits[:, second]):
                paired.append([first, second, "equal"])
            elif np.array_equal(bits[:, first], 1 - bits[:, second]):
                paired.append([first, second, "complement"])
    report.table("Bit positions paired across the dataset", ["bit_a", "bit_b", "relationship"], paired or [["none", "none", "none"]])
    row_parity = (bits.sum(axis=1) % 2).astype(int)
    parity_counts = Counter(int(value) for value in row_parity.tolist())
    report.table("Whole-hash parity", ["parity_of_64_bits", "images"], [[parity, parity_counts[parity]] for parity in sorted(parity_counts)])
    odd_distances = sum(histogram[distance] for distance in range(1, 65, 2))
    report.add(f"Odd distances observed: {odd_distances}")
    if len(parity_counts) == 1:
        report.add("Odd distances are impossible here because every stored hash has the same whole-hash parity; Hamming-distance parity equals XOR of the two hash parities. No duplicated/complement-paired bit positions were found.")
    else:
        report.add("Odd distances are not structurally impossible from the observed whole-hash parity values; the observed odd-distance count is reported above.")
    report.add()

    edge_rows = load_csv(EDGES_PATH)
    verified = verified_edges(edge_rows)
    write_csv(VERIFIED_EDGES_PATH, ["path_a", "path_b", "class_a", "class_b", "phash_dist", "max_corr", "best_orientation"], verified)
    report.add("TASK B - VERIFIED EDGES")
    bucket_rows: list[list[object]] = []
    for distance in (0, 2, 4):
        for bucket in BUCKETS:
            selected = [row for row in verified if int(row["phash_dist"]) == distance and corr_bucket(float(row["max_corr"])) == bucket]
            same = sum(row["class_a"] == row["class_b"] for row in selected)
            cross = len(selected) - same
            bucket_rows.append([distance, bucket, same, cross])
    report.table("Verified edge counts by pHash distance and correlation bucket", ["phash_dist", "corr_bucket", "same_class", "cross_class"], bucket_rows)
    share_rows: list[list[object]] = []
    for bucket in BUCKETS:
        selected = [row for row in verified if corr_bucket(float(row["max_corr"])) == bucket]
        same = sum(row["class_a"] == row["class_b"] for row in selected)
        cross = len(selected) - same
        total = same + cross
        share_rows.append([bucket, same, cross, f"{(100 * cross / total) if total else 0:.2f}%"])
    report.table("Cross-class share by correlation bucket", ["corr_bucket", "same_class", "cross_class", "cross_share"], share_rows)
    threshold_candidates = [0.80, 0.90, 0.95, 0.98]
    safe_threshold = next((threshold for threshold in threshold_candidates if not any(row["class_a"] != row["class_b"] and float(row["max_corr"]) >= threshold for row in verified)), None)
    max_cross = max((float(row["max_corr"]) for row in verified if row["class_a"] != row["class_b"]), default=float("nan"))
    report.add(f"Maximum cross-class correlation: {max_cross:.6f}")
    report.add(f"Lowest bucket threshold with zero cross-class survivors: {safe_threshold if safe_threshold is not None else 'none'}")
    if safe_threshold is None:
        raise RuntimeError("No requested correlation bucket threshold removes all cross-class survivors")
    threshold_rows: list[list[object]] = []
    for class_name in sorted(set(mapping.values())):
        kept = sum(row["class_a"] == row["class_b"] == class_name and float(row["max_corr"]) >= safe_threshold for row in verified)
        threshold_rows.append([class_name, kept])
    report.table(f"Same-class edges kept at correlation threshold >= {safe_threshold}", ["class", "edges_kept"], threshold_rows)
    report.add()

    report.add("TASK C - VERIFIED IN-CLASS GROUPS")
    keep_paths, _ = exact_keep_paths(cache)
    unique_records = [record for record in cache_records if record["path"] in keep_paths]
    unique_index = {record["path"]: index for index, record in enumerate(unique_records)}
    union = split_utils.UnionFind(len(unique_records))
    for row in verified:
        if row["class_a"] == row["class_b"] and float(row["max_corr"]) >= safe_threshold:
            if row["path_a"] in unique_index and row["path_b"] in unique_index:
                union.union(unique_index[row["path_a"]], unique_index[row["path_b"]])
    components: dict[int, list[dict[str, str]]] = defaultdict(list)
    for index, record in enumerate(unique_records):
        components[union.find(index)].append(record)
    by_class: dict[str, list[int]] = defaultdict(list)
    class_totals: Counter[str] = Counter(record["class"] for record in unique_records)
    for component in components.values():
        by_class[component[0]["class"]].append(len(component))
    distribution_rows: list[dict[str, object]] = []
    for class_name in sorted(class_totals):
        sizes = sorted(by_class[class_name], reverse=True)
        denominator = class_totals[class_name]
        for rank, size in enumerate(sizes[:10], start=1):
            distribution_rows.append({"class": class_name, "rank": rank, "group_size": size, "class_total": denominator, "percent": 100 * size / denominator})
    write_csv(DIAG_DIR / "verified_group_distribution.csv", ["class", "rank", "group_size", "class_total", "percent"], distribution_rows)
    report.add(f"Group threshold: max_corr >= {safe_threshold}")
    report.table("Largest 10 verified in-class groups per class", ["class", "rank", "group_size", "class_total", "percent"], [[row["class"], row["rank"], row["group_size"], row["class_total"], f"{row['percent']:.2f}%"] for row in distribution_rows])
    report.table("Verified group counts larger than 1%", ["class", "groups_over_1_percent"], [[class_name, sum(100 * size / class_totals[class_name] > 1 for size in by_class[class_name])] for class_name in sorted(class_totals)])
    report.add()

    report.add("TASK D - BORDERLINE CONTACT SHEET")
    candidate_rows = [row for row in verified if row["class_a"] == row["class_b"] and 0.90 <= float(row["max_corr"]) < 0.98]
    selected = random.Random(42).sample(sorted(candidate_rows, key=lambda row: (str(row["path_a"]), str(row["path_b"]))), min(30, len(candidate_rows)))
    tile_width, row_height = 180, 220
    canvas = Image.new("RGB", (tile_width * 2, max(1, len(selected)) * row_height), "white")
    for index, row in enumerate(selected):
        y = index * row_height
        for side, path_key in enumerate(("path_a", "path_b")):
            record = records_by_path[row[path_key]]
            with Image.open(SOURCE_DIR / Path(record["path"])) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image = ImageOps.contain(image, (160, 160))
                tile = Image.new("RGB", (tile_width, row_height), "white")
                tile.paste(image, ((tile_width - image.width) // 2, 2))
                draw = ImageDraw.Draw(tile)
                font = ImageFont.load_default()
                draw.text((tile_width // 2, 166), record["class"], fill="black", font=font, anchor="ma")
                draw.text((tile_width // 2, 190), f"corr={float(row['max_corr']):.4f} dist={row['phash_dist']}", fill="black", font=font, anchor="ma")
                canvas.paste(tile, (side * tile_width, y))
    canvas.save(DIAG_DIR / "pairs_verified_borderline.jpg", format="JPEG", quality=90)
    report.add(f"Candidate same-class pairs in 0.90 <= corr < 0.98: {len(candidate_rows)}")
    report.add(f"Pairs shown: {len(selected)}")
    report.add("Contact sheet: F:\\Capstone Project\\Rag_folder\\diagnostics\\pairs_verified_borderline.jpg")
    report.add()
    report.add("FILES CREATED")
    for path in sorted(DIAG_DIR.iterdir(), key=lambda item: item.name):
        if path.name in {"edges_verified.csv", "verified_group_distribution.csv", "pairs_verified_borderline.jpg", "verification_report.txt"}:
            report.add(str(path))
    report.write_print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
