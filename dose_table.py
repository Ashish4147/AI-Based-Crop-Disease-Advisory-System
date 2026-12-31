"""Load and format explicitly verified product-dose records."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DOSE_TABLE_PATH = ROOT / "dose_table.csv"
KB_PATH = ROOT / "Full_KB_Dataset.csv"
REQUIRED_FIELDS = (
    "crop",
    "disease",
    "active_ingredient_formulation",
    "dose_as_printed",
    "dose_unit_basis",
    "phi_days",
    "source_title",
    "source_url",
    "exact_quote",
    "verified_by",
    "verified_on",
)
DOSE_TABLE_NOTICE = (
    "The doses below apply only to the listed products. For any other product, "
    "follow its label."
)


def load_dose_table(path: str | Path | None = None) -> list[dict[str, str]]:
    """Read dose-table rows from a UTF-8 CSV file."""
    if path is None:
        path = DEFAULT_DOSE_TABLE_PATH
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _kb_crop_disease_pairs() -> set[tuple[str, str]]:
    with KB_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            (row["Crop"].strip(), row["Disease"].strip())
            for row in csv.DictReader(handle)
            if row.get("Crop") and row.get("Disease")
        }


def _row_problems(
    row: dict[str, str], known_pairs: set[tuple[str, str]]
) -> list[str]:
    if row.get("status") != "verified":
        return []

    row_id = row.get("row_id", "").strip() or "(missing row_id)"
    problems = [
        f"row {row_id}: required field '{field}' is empty"
        for field in REQUIRED_FIELDS
        if not (row.get(field) or "").strip()
    ]
    pair = ((row.get("crop") or "").strip(), (row.get("disease") or "").strip())
    if pair not in known_pairs:
        problems.append(
            f"row {row_id}: crop+disease pair {pair[0]!r}/{pair[1]!r} "
            "is not in Full_KB_Dataset.csv"
        )
    return problems


def validate_dose_table(
    path: str | Path | None = None,
) -> list[str]:
    """Return validation problems for rows marked verified."""
    known_pairs = _kb_crop_disease_pairs()
    return [
        problem
        for row in load_dose_table(path)
        for problem in _row_problems(row, known_pairs)
    ]


def verified_doses(
    crop: str,
    disease: str,
    path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return valid verified rows matching a KB crop and disease exactly."""
    known_pairs = _kb_crop_disease_pairs()
    pair = (str(crop).strip(), str(disease).strip())
    if pair not in known_pairs:
        return []
    return [
        row
        for row in load_dose_table(path)
        if row.get("status") == "verified"
        and ((row.get("crop") or "").strip(), (row.get("disease") or "").strip()) == pair
        and not _row_problems(row, known_pairs)
    ]


def format_verified_dose_block(
    rows: list[dict[str, str]],
    *,
    timing_advice: str = "",
    tamil: bool = False,
) -> str:
    """Format already validated rows without changing their source values."""
    if not rows:
        return ""

    if tamil:
        from tamil_glossary import DOSE_TABLE_TAMIL_STRINGS as labels
    else:
        labels = {
            "heading": "Verified dose (official source)",
            "product": "Product",
            "dose": "Dose",
            "spray_interval": "Spray interval",
            "maximum_sprays": "Maximum sprays",
            "waiting_period": "Waiting period before harvest",
            "days": "days",
            "no_waiting_period": "No waiting period is listed.",
            "note": "Note",
            "source": "Source",
            "checked_on": "checked on",
            "rain_delay": (
                "Do not spray now: rain is expected. Use this only when the weather is dry."
            ),
            "in": "in",
        }

    blocks = []
    if "DELAY" in str(timing_advice or "").upper():
        blocks.append(labels["rain_delay"])

    for row in rows:
        interval = row.get("spray_interval", "")
        maximum = row.get("max_sprays", "")
        phi = row.get("phi_days", "")
        water_volume = row.get("water_volume", "")
        if tamil:
            from tamil_glossary import FIXED_TAMIL_STRINGS

            if interval == "as per product label":
                interval = FIXED_TAMIL_STRINGS["as_per_product_label"]
            if maximum == "as per product label":
                maximum = FIXED_TAMIL_STRINGS["as_per_product_label"]
            phi_text = (
                labels["no_waiting_period"]
                if phi.casefold() == "nil"
                else f"{phi} {labels['days']}"
            )
            lines = [
                f"{labels['heading']}:",
                f"{labels['product']}: {row.get('active_ingredient_formulation', '')}",
                f"{labels['dose']}: {row.get('dose_as_printed', '')} "
                f"{row.get('dose_unit_basis', '')} {labels['in']} {water_volume} "
                f"({row.get('dose_per_acre_converted', '')})",
                f"{labels['spray_interval']}: {interval}   "
                f"{labels['maximum_sprays']}: {maximum}",
                f"{labels['waiting_period']}: {phi_text}",
            ]
            if (row.get("warning") or "").strip():
                lines.append(f"{labels['note']}: {row['warning']}")
            lines.append(
                f"{labels['source']}: {row.get('source_title', '')}, "
                f"{row.get('source_edition', '')}; {labels['checked_on']} "
                f"{row.get('verified_on', '')}"
            )
        else:
            phi_text = (
                labels["no_waiting_period"]
                if phi.casefold() == "nil"
                else f"{phi} {labels['days']}"
            )
            lines = [
                f"{labels['heading']}:",
                f"{labels['product']}: {row.get('active_ingredient_formulation', '')}",
                f"{labels['dose']}: {row.get('dose_as_printed', '')} "
                f"{row.get('dose_unit_basis', '')} {labels['in']} {water_volume} "
                f"({row.get('dose_per_acre_converted', '')})",
                f"{labels['spray_interval']}: {interval}   "
                f"{labels['maximum_sprays']}: {maximum}",
                f"{labels['waiting_period']}: {phi_text}",
            ]
            if (row.get("warning") or "").strip():
                lines.append(f"{labels['note']}: {row['warning']}")
            lines.append(
                f"{labels['source']}: {row.get('source_title', '')}, "
                f"{row.get('source_edition', '')}; {labels['checked_on']} "
                f"{row.get('verified_on', '')}"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
