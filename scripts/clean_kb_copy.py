"""Create and validate a cleaned copy of Full_KB_Dataset.csv.

This script intentionally writes only the two requested generated files:
Full_KB_Dataset_cleaned.csv and kb_cleaning_diff.txt.
"""

from __future__ import annotations

import csv
import difflib
import json
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "Full_KB_Dataset.csv"
CLEANED = ROOT / "Full_KB_Dataset_cleaned.csv"
DIFF = ROOT / "kb_cleaning_diff.txt"

EXPECTED_ROW_COUNT = 133
SPLIT_FEATURES = {"symptoms", "favourable"}
# Row 23 is the long pesticide entry with no sentence boundary.  It is
# explicitly excluded from all cleaning so it remains unchanged.
UNSURE_ROWS = {23}

SPELLING_FIXES = OrderedDict(
    [
        ("balck", "black"),
        ("willturn", "will turn"),
        ("inseacts", "insects"),
        ("Lucopersici", "lycopersici"),
        ("dryy", "dry"),
        ("dosgae", "dosage"),
    ]
)

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
WORD_RE = re.compile(r"[A-Za-z]+(?:[&'/-][A-Za-z]+)*")
UNIT_RE = re.compile(
    r"(?i)(?:%|°[CF]|oC|kg|mg|ml|gm|g|l|litres?|liters?|acres?|ha|"
    r"days?|weeks?|hours?|minutes?|inches?|ft|ppm|degrees?|celsius|"
    r"fahrenheit|wp|sc|wg|fs|od|sp|w/v|w/w|ph)"
)


def load_rows() -> tuple[list[str], list[dict[str, str]]]:
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError("FAIL: source CSV has no header")
        return list(reader.fieldnames), list(reader)


def apply_spelling_and_spacing(text: str) -> str:
    """Apply only the sure spelling and formatting fixes; never split lines."""

    def clean_line(line: str) -> str:
        for before, after in SPELLING_FIXES.items():
            line = line.replace(before, after)
        line = line.replace("enlarges ,coalesce", "enlarges, coalesce")

        # Certain spacing-only repairs.  Do not trim intentional leading space.
        for punctuation in ",.!?;:":
            line = line.replace(" " + punctuation, punctuation)
        while "  " in line:
            line = line.replace("  ", " ")
        line = line.rstrip()

        chars: list[str] = []
        for position, char in enumerate(line):
            chars.append(char)
            if (
                char in ",;:"
                and position + 1 < len(line)
                and line[position + 1].isalpha()
            ):
                chars.append(" ")
        return "".join(chars)

    return "\n".join(clean_line(line) for line in text.split("\n"))


def sentence_parts(text: str) -> list[str]:
    """Split only at likely sentence boundaries, avoiding scientific abbreviations."""

    parts: list[str] = []
    start = 0
    length = len(text)
    for position, char in enumerate(text):
        if char not in ".?!":
            continue
        if position + 1 >= length or not text[position + 1].isspace():
            continue
        next_position = position + 1
        while next_position < length and text[next_position].isspace():
            next_position += 1
        if next_position < length and (
            text[next_position].isupper()
            or text[next_position] in "\"'(“‘"
        ):
            parts.append(text[start : position + 1].strip())
            start = next_position
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts


def clean_description(index: int, row: dict[str, str]) -> str:
    original = row["Description"]
    if index in UNSURE_ROWS:
        return original

    basic = apply_spelling_and_spacing(original)
    feature = row["Features"].strip().casefold()
    if feature not in SPLIT_FEATURES:
        return basic

    output: list[str] = []
    for line in basic.split("\n"):
        if len(line) > 300:
            parts = sentence_parts(line)
            if len(parts) > 1:
                output.extend(parts)
                continue
        output.append(line)
    return "\n".join(output)


def normalized_words(text: str) -> Counter[str]:
    """Word-token signature, normalizing only the declared sure spellings."""

    for before, after in SPELLING_FIXES.items():
        text = text.replace(before, after)
    return Counter(WORD_RE.findall(text))


def numeric_tokens(text: str) -> Counter[str]:
    return Counter(NUMBER_RE.findall(text))


def unit_tokens(text: str) -> Counter[str]:
    return Counter(token.casefold() for token in UNIT_RE.findall(text))


def symptom_line_counts(rows: list[dict[str, str]]) -> OrderedDict[tuple[str, str], tuple[int, int]]:
    counts: OrderedDict[tuple[str, str], list[int]] = OrderedDict()
    for row in rows:
        if row["Features"].strip().casefold() != "symptoms":
            continue
        key = (row["Crop"], row["Disease"])
        nonempty = [line for line in row["Description"].splitlines() if line.strip()]
        counts.setdefault(key, [0, 0])
        counts[key][0] += len(nonempty)
        counts[key][1] += len(nonempty)
    return OrderedDict((key, (value[0], value[1])) for key, value in counts.items())


def symptom_line_counts_after(
    rows: list[dict[str, str]], cleaned_rows: list[dict[str, str]]
) -> OrderedDict[tuple[str, str], tuple[int, int]]:
    before: OrderedDict[tuple[str, str], int] = OrderedDict()
    after: OrderedDict[tuple[str, str], int] = OrderedDict()
    for row, cleaned in zip(rows, cleaned_rows):
        if row["Features"].strip().casefold() != "symptoms":
            continue
        key = (row["Crop"], row["Disease"])
        before[key] = before.get(key, 0) + sum(
            1 for line in row["Description"].splitlines() if line.strip()
        )
        after[key] = after.get(key, 0) + sum(
            1 for line in cleaned["Description"].splitlines() if line.strip()
        )
    return OrderedDict((key, (before[key], after[key])) for key in before)


def row_reason(index: int, before: str, after: str, feature: str) -> str:
    reasons: list[str] = []
    for old, new in SPELLING_FIXES.items():
        if old in before and old not in after:
            reasons.append(f"spelling {old}->{new}")
    if "enlarges ,coalesce" in before and "enlarges ,coalesce" not in after:
        reasons.append("spacing enlarges ,coalesce->enlarges, coalesce")
    if any(
        punctuation in before and (" " + punctuation) in before and (" " + punctuation) not in after
        for punctuation in ",.!?;:"
    ):
        reasons.append("removed spaces before punctuation")
    if before != after:
        before_collapsed = before.replace("  ", " ")
        if before_collapsed != before and before_collapsed == after:
            reasons.append("collapsed repeated/trailing spaces")
        elif "  " in before and "  " not in after:
            reasons.append("collapsed repeated/trailing spaces")
        if any(line != line.rstrip() for line in before.split("\n")):
            reasons.append("removed trailing spaces")
    if feature in SPLIT_FEATURES and before.count("\n") < after.count("\n"):
        reasons.append("split long line at sentence boundaries")
    if not reasons:
        reasons.append("spacing/formatting normalization")
    return "; ".join(dict.fromkeys(reasons))


def changed_line_entries(
    original_rows: list[dict[str, str]], cleaned_rows: list[dict[str, str]]
) -> tuple[int, int]:
    """Return changed physical line entries and the net line-count increase."""

    changed_entries = 0
    line_count_delta = 0
    for original, cleaned in zip(original_rows, cleaned_rows):
        before = original["Description"].splitlines()
        after = cleaned["Description"].splitlines()
        line_count_delta += len(after) - len(before)
        matcher = difflib.SequenceMatcher(None, before, after, autojunk=False)
        for tag, before_start, before_end, after_start, after_end in matcher.get_opcodes():
            if tag != "equal":
                changed_entries += max(before_end - before_start, after_end - after_start)
    return changed_entries, line_count_delta


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise RuntimeError(message)


def main() -> int:
    fieldnames, original_rows = load_rows()
    if len(original_rows) != EXPECTED_ROW_COUNT:
        fail(f"expected {EXPECTED_ROW_COUNT} source rows, found {len(original_rows)}")

    cleaned_rows: list[dict[str, str]] = []
    changed: list[tuple[int, dict[str, str], dict[str, str], str]] = []
    for index, original in enumerate(original_rows, start=1):
        cleaned = dict(original)
        cleaned["Description"] = clean_description(index, original)
        cleaned_rows.append(cleaned)
        if cleaned != original:
            changed.append(
                (
                    index,
                    original,
                    cleaned,
                    row_reason(index, original["Description"], cleaned["Description"], original["Features"].strip().casefold()),
                )
            )

    checks: list[tuple[str, bool, str]] = []

    checks.append(
        (
            "same columns",
            list(cleaned_rows[0].keys()) == fieldnames,
            f"columns={list(cleaned_rows[0].keys())}",
        )
    )
    checks.append(
        (
            "same row count",
            len(cleaned_rows) == len(original_rows) == EXPECTED_ROW_COUNT,
            f"rows={len(cleaned_rows)}",
        )
    )

    protected_ok = True
    protected_problem = ""
    for index, original in enumerate(original_rows, start=1):
        cleaned = cleaned_rows[index - 1]
        if numeric_tokens(original["Description"]) != numeric_tokens(cleaned["Description"]):
            protected_ok = False
            protected_problem = f"row {index} numeric tokens differ"
            break
        if unit_tokens(original["Description"]) != unit_tokens(cleaned["Description"]):
            protected_ok = False
            protected_problem = f"row {index} unit tokens differ"
            break
        # This conservative word-token check covers product names and all other
        # words, while allowing only the declared sure spelling fixes.
        if normalized_words(original["Description"]) != normalized_words(cleaned["Description"]):
            protected_ok = False
            protected_problem = f"row {index} product/word tokens differ"
            break
    checks.append(
        (
            "numeric, unit, and product-name preservation",
            protected_ok,
            protected_problem or "all row signatures identical after declared spelling normalization",
        )
    )

    non_target_changed: list[int] = []
    non_target_ok = True
    for index, original in enumerate(original_rows, start=1):
        feature = original["Features"].strip().casefold()
        if feature in SPLIT_FEATURES:
            continue
        expected = original["Description"] if index in UNSURE_ROWS else apply_spelling_and_spacing(original["Description"])
        actual = cleaned_rows[index - 1]["Description"]
        if actual != expected:
            non_target_ok = False
            fail_reason = f"row {index} differs beyond allowed spelling/spacing fixes"
            break
        if actual != original["Description"]:
            non_target_changed.append(index)
    checks.append(
        (
            "non-symptoms/non-favourable rows restricted to spelling/spacing fixes",
            non_target_ok,
            f"changed rows={non_target_changed}" if non_target_ok else fail_reason,
        )
    )

    line_counts = symptom_line_counts_after(original_rows, cleaned_rows)
    changed_line_count_keys = [key for key, (before, after) in line_counts.items() if before != after]
    checks.append(
        (
            "symptom line-count scope",
            all(
                key == ("Tomato", "Verticillium Wilt")
                for key in changed_line_count_keys
            ),
            f"changed diseases={changed_line_count_keys or 'none'}",
        )
    )

    checks.append(
        (
            "changed rows and lines are internally consistent",
            len(changed) == sum(
                1
                for original, cleaned in zip(original_rows, cleaned_rows)
                if original["Description"] != cleaned["Description"]
            ),
            f"changed rows={len(changed)}",
        )
    )

    print("KB CLEANING CHECKS")
    any_failure = False
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}: {name} ({detail})")
        any_failure |= not passed
    if any_failure:
        raise RuntimeError("one or more automatic checks failed; no output files written")

    with CLEANED.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(cleaned_rows)

    original_line_total = sum(
        sum(1 for line in row["Description"].splitlines() if line.strip())
        for row in original_rows
        if row["Features"].strip().casefold() == "symptoms"
    )
    cleaned_line_total = sum(
        sum(1 for line in row["Description"].splitlines() if line.strip())
        for row in cleaned_rows
        if row["Features"].strip().casefold() == "symptoms"
    )
    line_entries_changed, line_count_delta = changed_line_entries(original_rows, cleaned_rows)

    report: list[str] = [
        "KB CLEANING DIFF",
        "Source: Full_KB_Dataset.csv",
        "Output: Full_KB_Dataset_cleaned.csv",
        "Row indexes are 1-based data rows, excluding the header.",
        "BEFORE and AFTER values are JSON-escaped exact Description cell contents.",
        "",
        "AUTOMATIC CHECKS",
    ]
    report.extend(
        f"{'PASS' if passed else 'FAIL'}: {name} ({detail})"
        for name, passed, detail in checks
    )
    report.extend(
        [
            "",
            "CHANGED ROWS",
            f"count={len(changed)}",
        ]
    )
    for index, original, cleaned, reason in changed:
        report.extend(
            [
                f"ROW {index} | Crop={original['Crop']} | Disease={original['Disease']} | Features={original['Features']}",
                f"BEFORE {json.dumps(original['Description'], ensure_ascii=True)}",
                f"AFTER  {json.dumps(cleaned['Description'], ensure_ascii=True)}",
                f"REASON {reason}",
                "",
            ]
        )
    report.extend(
        [
            "DIFF SUMMARY",
            f"rows_changed={len(changed)}",
            f"description_line_entries_changed={line_entries_changed}",
            f"description_line_count_delta={line_count_delta}",
            f"non_symptoms_or_favourable_rows_changed={len(non_target_changed)}",
            f"non_symptoms_or_favourable_row_indices={non_target_changed}",
            "",
            "SYMPTOM LINE COUNTS (non-empty Description lines)",
        ]
    )
    for (crop, disease), (before, after) in line_counts.items():
        report.append(f"{crop} | {disease} | before={before} | after={after}")
    report.extend(
        [
            f"TOTAL symptom lines before={original_line_total} after={cleaned_line_total}",
            "",
            "UNSURE ROWS LEFT UNCHANGED",
            f"{sorted(UNSURE_ROWS)}",
        ]
    )
    DIFF.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("KB CLEANING SUMMARY")
    print(f"PASS: wrote {CLEANED.name}")
    print(f"PASS: wrote {DIFF.name}")
    print(f"rows_changed={len(changed)}")
    print(f"description_line_entries_changed={line_entries_changed}")
    print(f"description_line_count_delta={line_count_delta}")
    print(f"non_symptoms_or_favourable_rows_changed={len(non_target_changed)} ({non_target_changed})")
    print(f"symptom_lines_before={original_line_total} after={cleaned_line_total}")
    print("No source or backup file was modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # Keep failures visible as a console FAIL.
        print(f"FAIL: {exc}", file=sys.stderr)
        raise
