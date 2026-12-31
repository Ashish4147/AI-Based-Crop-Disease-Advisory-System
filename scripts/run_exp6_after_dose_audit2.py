"""Final-KB Exp 6 feasibility and dose-gate checks; offline and per disease."""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_classifier import EXPECTED_CLASS_NAMES, LABEL_MAP  # noqa: E402
from rag_retrieval import HybridRetriever, get_evidence  # noqa: E402
from recommendation_engine import build_recommendation  # noqa: E402
from weather_provider import CurrentWeather, MockWeatherProvider, RainRisk, WeatherProvider  # noqa: E402


OUTPUT_DIR = ROOT / "experiment_results_v4" / "final_pipeline_v7_after_dose_audit2"
RESULTS_PATH = OUTPUT_DIR / "exp6_final_results.csv"
SUMMARY_PATH = OUTPUT_DIR / "exp6_final_summary.txt"
KB_PATH = ROOT / "Full_KB_Dataset.csv"
MANIFEST_PATH = ROOT / "experiment_results_v4" / "manifest_v4.csv"
HISTORIC_RESULTS_PATH = ROOT / "experiment_results_v4" / "results_v4.csv"
BASELINE_RESULTS_PATH = ROOT / "experiment_results_v4" / "final_pipeline_v7" / "exp6_final_results.csv"
FIRST_AUDIT_RESULTS_PATH = (
    ROOT / "experiment_results_v4" / "final_pipeline_v7_after_dose_audit" / "exp6_final_results.csv"
)


class ScenarioWeatherProvider(WeatherProvider):
    def __init__(
        self,
        *,
        rain_expected: bool,
        detail: str,
        temperature_c: Optional[float] = None,
        humidity_percent: Optional[float] = None,
        probability: float = 0.0,
    ) -> None:
        self.rain_expected = rain_expected
        self.detail = detail
        self.temperature_c = temperature_c
        self.humidity_percent = humidity_percent
        self.probability = probability

    def get_current_weather(self, lat: float, lon: float) -> CurrentWeather:
        return CurrentWeather(
            temperature_c=self.temperature_c,
            humidity_percent=self.humidity_percent,
            description=self.detail,
            source="simulated",
        )

    def get_rain_risk(
        self,
        lat: float,
        lon: float,
        hours: int = 24,
        threshold: float = 0.5,
    ) -> RainRisk:
        return RainRisk(
            rain_expected=self.rain_expected,
            max_probability=self.probability,
            hours_checked=hours,
            detail=self.detail,
            source="simulated",
        )


SCENARIOS = (
    ("W0", "Previous mock default; no rain expected", MockWeatherProvider(rain_expected=False)),
    ("W1", "Rain expected within 24 hours", MockWeatherProvider(rain_expected=True)),
    (
        "W2",
        "Rain expected only beyond the 24-hour checked window",
        ScenarioWeatherProvider(
            rain_expected=False,
            probability=0.8,
            detail="Rain forecast starts after the 24-hour optimizer window.",
        ),
    ),
    ("W3", "No weather data; production fallback", None),
    (
        "W4",
        "Hot and humid (35 C, 85%); no rain expected",
        ScenarioWeatherProvider(
            rain_expected=False,
            temperature_c=35.0,
            humidity_percent=85.0,
            detail="Simulated hot, humid weather; no rain expected within 24 hours.",
        ),
    ),
    (
        "W5",
        "Cold and dry (12 C, 40%); no rain expected",
        ScenarioWeatherProvider(
            rain_expected=False,
            temperature_c=12.0,
            humidity_percent=40.0,
            detail="Simulated cold, dry weather; no rain expected within 24 hours.",
        ),
    ),
)

# Independent audit patterns. Formulation strengths (for example 250 g/L SC)
# are excluded; they are product concentration labels, not application rates.
NUMBER_PART = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER = rf"{NUMBER_PART}(?:(?:\s*[-–]\s*|\s+to\s+){NUMBER_PART})?"
LEAK_RE = re.compile(
    rf"(?<![A-Za-z0-9]){NUMBER}\s*(?:%|percent)\s*(?:per\s+|/)\s*"
    r"(?:ha|hectare|acre|ac|lit(?:re|er))\b"
    rf"|(?<![A-Za-z0-9]){NUMBER}\s*(?:%|percent\b|g\s*/\s*l\b)"
    rf"|(?<![A-Za-z0-9]){NUMBER}\s*(?:"
    r"fl\s+oz|kg|kilos?|g(?:m|rams?)?|ml|lit(?:re|er)s?|l|ha|hectares?|"
    r"ac|acres?|days?|d|ppm|quarts?|gallons?|pints?|lbs?|ounces?|oz|feet|ft)\b"
    r"(?:\s*(?:/|per\s+)\s*(?:ha|hectare|acre|ac|lit(?:re|er)s?|l|1,000\s+ft)\b)?",
    re.IGNORECASE,
)


def validate_historical_counts() -> dict[str, int]:
    with MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    with HISTORIC_RESULTS_PATH.open(encoding="utf-8-sig", newline="") as handle:
        result_rows = list(csv.DictReader(handle))
    if not manifest or not result_rows:
        raise ValueError("Historical Exp 6 input CSV is empty.")
    required_manifest = {"image_path", "class", "true_disease"}
    required_results = {"image_path", "selected_action_type", "hyperbolic_run"}
    if not required_manifest.issubset(manifest[0]) or not required_results.issubset(result_rows[0]):
        raise ValueError("Historical Exp 6 CSV columns do not match expected schema.")
    manifest_by_image = {row["image_path"]: row for row in manifest}
    baseline_rows = [
        row for row in result_rows
        if row["hyperbolic_run"].strip().casefold() == "false"
    ]
    if len(manifest) != 1700 or len(baseline_rows) != 1700:
        raise ValueError(
            f"Historical baseline rows differ: manifest={len(manifest)}, "
            f"non-hyperbolic results={len(baseline_rows)}."
        )
    if set(manifest_by_image) != {row["image_path"] for row in baseline_rows}:
        raise ValueError("Historical manifest and baseline result image sets differ.")
    healthy = sum("healthy" in row["class"].casefold() for row in manifest)
    diseased_rows = [
        row for row in baseline_rows
        if "healthy" not in manifest_by_image[row["image_path"]]["class"].casefold()
    ]
    feasible_diseased = sum(bool(row["selected_action_type"].strip()) for row in diseased_rows)
    counts = {
        "all_rows": len(manifest),
        "healthy_rows": healthy,
        "diseased_rows": len(diseased_rows),
        "feasible_diseased": feasible_diseased,
        "results_total_rows": len(result_rows),
    }
    expected = {
        "all_rows": 1700,
        "healthy_rows": 300,
        "diseased_rows": 1400,
        "feasible_diseased": 1396,
    }
    if any(counts[key] != value for key, value in expected.items()):
        raise ValueError(f"Historical Exp 6 counts differ from expected values: {counts}")
    return counts


def classifier_disease_pairs() -> set[tuple[str, str]]:
    return {
        LABEL_MAP[label]
        for label in EXPECTED_CLASS_NAMES
        if LABEL_MAP[label][1].casefold() != "healthy"
    }


def raw_kb_sections() -> dict[tuple[str, str, str], str]:
    with KB_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["Crop"].strip(), row["Disease"].strip(), row["Features"].strip().lower()):
        row["Description"].strip()
        for row in rows
    }


def run_one(
    retriever: HybridRetriever,
    crop: str,
    disease: str,
    provider: Optional[WeatherProvider],
):
    verdict = get_evidence(retriever, crop=crop, disease=disease)
    if verdict.status != "verified" or verdict.result is None or verdict.result.document is None:
        raise RuntimeError(f"Production retrieval failed for exact KB disease {crop}/{disease}.")
    recommendation = build_recommendation(
        verdict,
        weather=provider,
        lat=0.0 if provider is not None else None,
        lon=0.0 if provider is not None else None,
    )
    return recommendation


def leak_matches(text: str) -> list[str]:
    matches: list[str] = []
    for match in LEAK_RE.finditer(text):
        snippet = match.group(0).strip()
        after = text[match.end():match.end() + 24]
        context = text[max(0, match.start() - 8):match.end() + 24]
        matches.append(snippet)
    return matches


def action_change_reason(
    w0: Optional[tuple[str, str, str]],
    w1: Optional[tuple[str, str, str]],
) -> str:
    if w0 == w1:
        if w0:
            return "No change: rain only constrains pesticide actions; selected action remains feasible."
        return "No change: no feasible selected action in either scenario."
    if w0 and w0[0] == "pesticide":
        if w1:
            return f"W1 rain blocks the W0 pesticide; selected {w1[0]} instead."
        return "W1 rain blocks the W0 pesticide; no other feasible action remains."
    if w1 is None:
        return "W1 rain blocks the pesticide; no other feasible action remains."
    return f"Selected action differs under W1 rain; W1 selects {w1[0]}."


def selected_action_identity(row: dict[str, str]) -> Optional[tuple[str, str, str]]:
    if not row["selected_action_type"]:
        return None
    return (
        row["selected_action_type"],
        row["selected_action_name"],
        row["selected_action_text"],
    )


def main() -> None:
    historical = validate_historical_counts()
    print(
        "Historical baseline: "
        f"{historical['diseased_rows']} diseased, {historical['healthy_rows']} healthy, "
        f"{historical['feasible_diseased']} feasible diseased out of "
        f"{historical['all_rows']} unique images."
    )
    print(
        f"results_v4.csv contains {historical['results_total_rows']} rows (two runs per image); "
        "the baseline above uses the non-hyperbolic run."
    )

    retriever = HybridRetriever(str(KB_PATH))
    raw_sections = raw_kb_sections()
    class_pairs = classifier_disease_pairs()
    diseases = sorted((document.crop, document.disease) for document in retriever.documents)
    verified_pesticide_diseases = sum(
        document.feature_dosage.get("pesticides", "").strip().casefold().startswith("available")
        for document in retriever.documents
    )
    if verified_pesticide_diseases:
        raise AssertionError(
            f"Expected no diseases with an Available pesticide row, found {verified_pesticide_diseases}."
        )
    if len(diseases) != 17 or len(class_pairs) != 14:
        raise ValueError(f"Expected 17 KB entries and 14 classifier diseases, got {len(diseases)}/{len(class_pairs)}.")
    expected_text_only = {
        ("Potato", "Black Scurf"),
        ("Potato", "Nematode"),
        ("Tomato", "Leaf Miner"),
    }
    if expected_text_only - set(diseases) or class_pairs - set(diseases):
        raise ValueError("Final KB does not contain the expected 14 classifier and 3 text-only diseases.")

    rows: list[dict[str, str]] = []
    leaks: list[dict[str, str]] = []
    for crop, disease in diseases:
        for code, description, provider in SCENARIOS:
            recommendation = run_one(retriever, crop, disease, provider)
            actions = recommendation.candidate_actions
            selected = recommendation.selected_action
            selected_type = selected.action_type if selected else ""
            if selected is not None and not selected.feasible:
                raise AssertionError(f"Optimizer selected infeasible action for {crop}/{disease}/{code}.")

            for action in actions:
                if not action.dosage_status.strip().casefold().startswith("available"):
                    for found in leak_matches(action.text):
                        leaks.append({
                            "crop": crop,
                            "disease": disease,
                            "scenario_code": code,
                            "action_type": action.action_type,
                            "matching_text": found,
                        })
            if selected is not None and not selected.dosage_status.strip().casefold().startswith("available"):
                for found in leak_matches(selected.text):
                    leaks.append({
                        "crop": crop,
                        "disease": disease,
                        "scenario_code": code,
                        "action_type": f"selected:{selected.action_type}",
                        "matching_text": found,
                    })

            if selected is not None and selected.dosage_status.strip().casefold().startswith("available"):
                feature = "pesticides" if selected_type == "pesticide" else "physical_biological"
                raw_text = raw_sections.get((crop, disease, feature))
                if raw_text is None or selected.text != raw_text:
                    raise AssertionError(f"Verified action text changed for {crop}/{disease}/{feature}.")
            rows.append({
                "crop": crop,
                "disease": disease,
                "is_classifier_class": "yes" if (crop, disease) in class_pairs else "no",
                "scenario_code": code,
                "scenario": description,
                "candidate_action_count": str(len(actions)),
                "feasible_action_count": str(sum(action.feasible for action in actions)),
                "candidate_action_types": json.dumps([action.action_type for action in actions]),
                "feasible_action_types": json.dumps([
                    action.action_type for action in actions if action.feasible
                ]),
                "rejected_actions_and_reasons": json.dumps([
                    {"action_type": action.action_type, "reason": action.infeasible_reason}
                    for action in actions if not action.feasible
                ], ensure_ascii=False),
                "selected_action_type": selected_type,
                "selected_action_name": (
                    next((line.strip() for line in selected.text.splitlines() if line.strip()), "")
                    if selected else ""
                ),
                "selected_action_feasible": str(bool(selected and selected.feasible)).lower(),
                "selected_action_text": selected.text if selected else "",
                "dosage_verified": str(recommendation.dosage_verified).lower(),
                "selected_action_dosage_status": selected.dosage_status if selected else "",
                "dose_gate_notice_present": str(recommendation.dose_gate_notice).lower(),
                "changes_between_W0_and_W1": "",
                "W0_W1_change_reason": "",
            })

    by_key = {(row["crop"], row["disease"], row["scenario_code"]): row for row in rows}
    for row in rows:
        w0 = selected_action_identity(by_key[(row["crop"], row["disease"], "W0")])
        w1 = selected_action_identity(by_key[(row["crop"], row["disease"], "W1")])
        row["changes_between_W0_and_W1"] = str(w0 != w1).lower()
        row["W0_W1_change_reason"] = action_change_reason(w0, w1)

    if leaks:
        leak_lines = [
            f"{item['crop']} / {item['disease']} | {item['scenario_code']} | "
            f"{item['action_type']} | {item['matching_text']}"
            for item in leaks
        ]
    else:
        leak_lines = ["none"]

    def metrics(classifier_only: bool) -> list[dict[str, object]]:
        selected = [
            row for row in rows
            if not classifier_only or row["is_classifier_class"] == "yes"
        ]
        output = []
        for code, description, _provider in SCENARIOS:
            group = [row for row in selected if row["scenario_code"] == code]
            action_types = Counter(row["selected_action_type"] or "none" for row in group)
            feasible = sum(row["selected_action_feasible"] == "true" for row in group)
            output.append({
                "scenario_code": code,
                "scenario": description,
                "cases": len(group),
                "feasible": feasible,
                "rate": feasible / len(group) if group else 0,
                "no_feasible": sum(row["selected_action_feasible"] != "true" for row in group),
                "physical_biological": action_types["physical_biological"],
                "pesticide": action_types["pesticide"],
            })
        return output

    classifier_metrics = metrics(True)
    all_metrics = metrics(False)
    classifier_pairs = sorted(class_pairs)
    all_pairs = sorted(set(diseases))
    changes_14 = sum(
        selected_action_identity(by_key[(crop, disease, "W0")])
        != selected_action_identity(by_key[(crop, disease, "W1")])
        for crop, disease in classifier_pairs
    )
    changes_17 = sum(
        selected_action_identity(by_key[(crop, disease, "W0")])
        != selected_action_identity(by_key[(crop, disease, "W1")])
        for crop, disease in all_pairs
    )
    changed_classifier = [
        (crop, disease)
        for crop, disease in classifier_pairs
        if selected_action_identity(by_key[(crop, disease, "W0")])
        != selected_action_identity(by_key[(crop, disease, "W1")])
    ]
    changed_all = [
        (crop, disease)
        for crop, disease in all_pairs
        if selected_action_identity(by_key[(crop, disease, "W0")])
        != selected_action_identity(by_key[(crop, disease, "W1")])
    ]
    baseline_paths = {
        "final_pipeline_v7": BASELINE_RESULTS_PATH,
        "final_pipeline_v7_after_dose_audit": FIRST_AUDIT_RESULTS_PATH,
    }
    baseline_comparisons: dict[str, dict[tuple[str, str], list[tuple[str, str, str, str, str]]]] = {}
    for label, path in baseline_paths.items():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            baseline_rows = list(csv.DictReader(handle))
        baseline_by_key = {
            (row["crop"], row["disease"], row["scenario_code"]): row
            for row in baseline_rows
        }
        if set(baseline_by_key) != set(by_key):
            raise ValueError(f"{label} results do not match the current disease/scenario keys.")
        changes: dict[tuple[str, str], list[tuple[str, str, str, str, str]]] = {}
        for key, row in by_key.items():
            previous = baseline_by_key[key]
            if selected_action_identity(previous) == selected_action_identity(row):
                continue
            changes.setdefault((key[0], key[1]), []).append((
                key[2],
                previous["selected_action_type"],
                row["selected_action_type"],
                previous["selected_action_name"],
                row["selected_action_name"],
            ))
        baseline_comparisons[label] = changes
    lines = [
        "Exp 6 final-KB feasibility under simulated weather scenarios",
        "",
        "The production HybridRetriever/get_evidence, build_recommendation, MockWeatherProvider/RainRisk and production dose-gate sanitization were used.",
        "Weather is simulated per scenario. Recommendations depend on the disease/KB entry, not on an image; these are per-disease results, not per-image results.",
        "",
        "Optimizer: only rain risk constrains feasibility; pesticide actions are blocked when rain is expected within 24 hours. Scores: 1.0 base, +0.5 verified dose, -0.3 low-confidence dosage, +0.15 non-chemical action.",
        "Temperature, humidity, wind and pre-harvest interval are not optimizer inputs.",
        "Scenarios: W0 previous mock default/no rain; W1 rain within 24 h; W2 rain beyond checked window (within-window rain false); W3 weather omitted/fallback; W4 35 C/85%; W5 12 C/40%. W4/W5 are available through the production WeatherProvider interface; wind is not used by the optimizer.",
        "",
        "Earlier Exp 6 baseline, verified from manifest_v4.csv and results_v4.csv:",
        f"- {historical['all_rows']} unique images: {historical['diseased_rows']} diseased and {historical['healthy_rows']} healthy; healthy rows intentionally receive no action.",
        f"- {historical['feasible_diseased']}/{historical['diseased_rows']} diseased feasible = {100*historical['feasible_diseased']/historical['diseased_rows']:.2f}%.",
        f"- {historical['feasible_diseased']}/{historical['all_rows']} all rows = {100*historical['feasible_diseased']/historical['all_rows']:.2f}%.",
        f"- results_v4.csv contains {historical['results_total_rows']} rows, two runs per manifest image; these ratios use its non-hyperbolic run only. The earlier run used mock weather only.",
        "",
        "Main result — 14 classifier disease classes:",
        f"- Diseases with an Available pesticide row after audit: {verified_pesticide_diseases}.",
        "scenario | feasible selections / cases | feasible rate | no feasible action | physical/biological | pesticide",
        "--- | ---: | ---: | ---: | ---: | ---:",
    ]
    for item in classifier_metrics:
        lines.append(
            f"{item['scenario_code']} | {item['feasible']}/{item['cases']} | "
            f"{100*item['rate']:.2f}% | {item['no_feasible']} | "
            f"{item['physical_biological']} | {item['pesticide']}"
        )
    lines.extend([
        "",
        "Secondary result — all 17 KB diseases (including Black Scurf, Nematode and Leaf Miner as text-path-only entries):",
        "scenario | feasible selections / cases | feasible rate | no feasible action | physical/biological | pesticide",
        "--- | ---: | ---: | ---: | ---: | ---:",
    ])
    for item in all_metrics:
        lines.append(
            f"{item['scenario_code']} | {item['feasible']}/{item['cases']} | "
            f"{100*item['rate']:.2f}% | {item['no_feasible']} | "
            f"{item['physical_biological']} | {item['pesticide']}"
        )
    for label, changes in baseline_comparisons.items():
        lines.extend([
            "",
            f"Selected-action identity comparison against {label}/exp6_final_results.csv: "
            f"{sum(len(items) for items in changes.values())}/{len(rows)} disease-scenario selections changed.",
            "Disease | scenarios | prior action -> current action | reason",
            "--- | --- | --- | ---",
        ])
        for (crop, disease), items in sorted(changes.items()):
            for code, old_type, new_type, old_name, new_name in sorted(items):
                if old_type != new_type:
                    reason = (
                        "The Available-dose score bonus was removed from the prior pesticide "
                        "row; the non-chemical candidate now ranks higher."
                    )
                elif old_name != new_name:
                    reason = (
                        "The action type stayed the same, but the current KB status/content "
                        "and dose/concentration sanitizer changed the farmer-facing action text."
                    )
                else:
                    reason = (
                        "The action name/type stayed the same; dose-gate sanitization changed "
                        "the selected action text."
                    )
                lines.append(
                    f"{crop} / {disease} | {code} | {old_type or 'none'} ({old_name or 'none'}) "
                    f"-> {new_type or 'none'} ({new_name or 'none'}) | {reason}"
                )
    lines.extend([
        "",
        f"W0 vs W1 selected action changes: {changes_14}/14 classifier diseases (main), {changes_17}/17 KB diseases (secondary).",
        "W0/W1 changed classifier diseases: "
        + (", ".join(f"{crop} {disease}" for crop, disease in changed_classifier) or "none"),
        "W0/W1 changed KB diseases: "
        + (", ".join(f"{crop} {disease}" for crop, disease in changed_all) or "none"),
        "The per-disease change reason is recorded in each CSV scenario row.",
        f"Independent dose/PHI leakage regex: {len(leaks)} matches for non-Available action text (expected 0).",
        "Leak matches (disease | scenario | action | exact matched text):",
        *leak_lines,
        "",
        "The selected action's dosage_verified field is the production recommendation flag; selected action dosage status is also recorded separately.",
    ])
    if len(rows) != 17 * len(SCENARIOS):
        raise AssertionError(f"Expected {17*len(SCENARIOS)} rows, found {len(rows)}")
    with RESULTS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("14-class main table")
    print(f"Diseases with an Available pesticide row after audit: {verified_pesticide_diseases}")
    print(lines[lines.index("scenario | feasible selections / cases | feasible rate | no feasible action | physical/biological | pesticide")])
    for item in classifier_metrics:
        print(f"{item['scenario_code']} | {item['feasible']}/{item['cases']} | {100*item['rate']:.2f}% | no-feasible={item['no_feasible']}")
    print("17-class secondary table")
    for item in all_metrics:
        print(f"{item['scenario_code']} | {item['feasible']}/{item['cases']} | {100*item['rate']:.2f}% | no-feasible={item['no_feasible']}")
    print(f"W0/W1 changes: {changes_14}/14 main; {changes_17}/17 secondary")
    print("Changed classifier diseases: " + (", ".join(f"{crop} {disease}" for crop, disease in changed_classifier) or "none"))
    print("Changed KB diseases: " + (", ".join(f"{crop} {disease}" for crop, disease in changed_all) or "none"))
    print(f"Dose-gate leakage matches: {len(leaks)}")
    if leaks:
        print("\n".join(leak_lines))


if __name__ == "__main__":
    main()
