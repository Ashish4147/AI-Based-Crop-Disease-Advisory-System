"""Run the production recommendation optimizer over final KB diseases/weather cases."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUTPUT_DIR / "exp6_final_results.csv"
SUMMARY_PATH = OUTPUT_DIR / "exp6_final_summary.txt"
HISTORIC_MANIFEST = ROOT / "experiment_results_v4" / "manifest_v4.csv"
HISTORIC_RESULTS = ROOT / "experiment_results_v4" / "results_v4.csv"
KB_PATH = ROOT / "Full_KB_Dataset.csv"

sys.path.insert(0, str(ROOT))

from dose_gate import _dose_matches
from image_classifier import EXPECTED_CLASS_NAMES, LABEL_MAP
from rag_retrieval import HybridRetriever, get_evidence
from recommendation_engine import build_recommendation
from weather_provider import (
    CurrentWeather,
    MockWeatherProvider,
    RainRisk,
    WeatherProvider,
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
    ("W3", "No weather data; optimizer fallback", None),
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


def _validate_historical_counts() -> dict[str, int]:
    if not HISTORIC_MANIFEST.is_file() or not HISTORIC_RESULTS.is_file():
        raise FileNotFoundError("Required read-only historical Exp 6 CSVs are missing.")
    with HISTORIC_MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    with HISTORIC_RESULTS.open(encoding="utf-8-sig", newline="") as handle:
        result_rows = list(csv.DictReader(handle))

    required_manifest = {"image_path", "true_disease"}
    required_results = {"image_path", "selected_action_type", "hyperbolic_run"}
    if (
        not manifest_rows
        or not required_manifest.issubset(manifest_rows[0])
        or not result_rows
        or not required_results.issubset(result_rows[0])
    ):
        raise ValueError("Historical Exp 6 CSV columns do not match the expected manifest/results schema.")

    manifest_by_image = {row["image_path"]: row for row in manifest_rows}
    baseline_rows = [row for row in result_rows if row["hyperbolic_run"].strip().casefold() == "false"]
    if (
        len(manifest_rows) != 1700
        or len(baseline_rows) != 1700
        or set(manifest_by_image) != {row["image_path"] for row in baseline_rows}
    ):
        raise ValueError(
            "Historical Exp 6 CSVs do not contain exactly 1,700 matching manifest/baseline rows."
        )

    healthy = sum(
        not manifest_by_image[row["image_path"]]["true_disease"].strip()
        for row in baseline_rows
    )
    diseased_rows = [
        row for row in baseline_rows
        if manifest_by_image[row["image_path"]]["true_disease"].strip()
    ]
    feasible_diseased = sum(bool(row["selected_action_type"].strip()) for row in diseased_rows)
    counts = {
        "all_rows": len(baseline_rows),
        "healthy_rows": healthy,
        "diseased_rows": len(diseased_rows),
        "feasible_diseased": feasible_diseased,
    }
    if counts != {
        "all_rows": 1700,
        "healthy_rows": 300,
        "diseased_rows": 1400,
        "feasible_diseased": 1396,
    }:
        raise ValueError(f"Historical Exp 6 counts differ from the expected values: {counts}")
    return counts


def _classifier_disease_pairs() -> set[tuple[str, str]]:
    return {
        LABEL_MAP[label]
        for label in EXPECTED_CLASS_NAMES
        if LABEL_MAP[label][1].casefold() != "healthy"
    }


def _load_raw_kb_sections() -> dict[tuple[str, str, str], str]:
    with KB_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["Crop"].strip(), row["Disease"].strip(), row["Features"].strip().lower()):
        row["Description"].strip()
        for row in rows
    }


def _scenario_result(
    retriever: HybridRetriever,
    crop: str,
    disease: str,
    provider: Optional[WeatherProvider],
) -> tuple[object, object]:
    verdict = get_evidence(retriever, crop=crop, disease=disease)
    if verdict.status != "verified" or verdict.result is None or verdict.result.document is None:
        raise RuntimeError(f"Production retrieval failed for exact KB disease {crop}/{disease}.")
    recommendation = build_recommendation(
        verdict,
        weather=provider,
        lat=0.0 if provider is not None else None,
        lon=0.0 if provider is not None else None,
    )
    return verdict, recommendation


def _action_change_reason(
    w0_action: Optional[str],
    w1_action: Optional[str],
) -> str:
    if w0_action == w1_action:
        if w0_action == "pesticide":
            return "No change is possible only if the recorded action types match; check optimizer output."
        if w0_action:
            return (
                "No change: the W0-selected action remains the best feasible choice; "
                "rain only constrains pesticide actions."
            )
        return (
            "No change: neither W0 nor W1 has a feasible selected action; "
            "rain does not create a new candidate."
        )
    if w0_action == "pesticide":
        if w1_action:
            return (
                "Changed because W1 rain within 24 hours makes the W0 pesticide infeasible; "
                f"the optimizer selects {w1_action} instead."
            )
        return (
            "Changed because W1 rain within 24 hours makes the W0 pesticide infeasible "
            "and no other feasible candidate remains."
        )
    if w1_action is None:
        return (
            "Changed to no action under W1; rain within 24 hours makes the pesticide infeasible "
            "and no other feasible candidate remains."
        )
    return (
        "Action type differs between W0 and W1; inspect candidate feasibility and scores "
        "in the result rows."
    )


def _build_results(
    retriever: HybridRetriever,
    raw_sections: dict[tuple[str, str, str], str],
) -> list[dict[str, str]]:
    classifier_pairs = _classifier_disease_pairs()
    diseases = sorted(
        (document.crop, document.disease)
        for document in retriever.documents
    )
    if len(diseases) != 17 or len(classifier_pairs) != 14:
        raise ValueError(
            f"Expected 17 KB disease pairs and 14 classifier disease pairs; "
            f"found {len(diseases)} and {len(classifier_pairs)}."
        )
    missing_classifier = classifier_pairs - set(diseases)
    missing_expected_text_only = {
        ("Potato", "Black Scurf"),
        ("Potato", "Nematode"),
        ("Tomato", "Leaf Miner"),
    } - set(diseases)
    if missing_classifier or missing_expected_text_only:
        raise ValueError(
            f"KB/classifier class mismatch: missing classifier pairs={sorted(missing_classifier)}; "
            f"missing stated text-only pairs={sorted(missing_expected_text_only)}."
        )

    result_rows: list[dict[str, str]] = []
    for crop, disease in diseases:
        for code, scenario_name, provider in SCENARIOS:
            verdict, recommendation = _scenario_result(retriever, crop, disease, provider)
            selected = recommendation.selected_action
            selected_type = selected.action_type if selected is not None else ""
            if selected is not None and not selected.feasible:
                raise AssertionError(f"Optimizer selected infeasible action for {crop}/{disease}/{code}.")
            rejected = [
                {
                    "action_type": action.action_type,
                    "reason": action.infeasible_reason,
                }
                for action in recommendation.candidate_actions
                if not action.feasible
            ]
            selected_text = selected.text if selected is not None else ""
            selected_dosage_status = selected.dosage_status if selected is not None else ""
            selected_feature = (
                "pesticides" if selected_type == "pesticide"
                else "physical_biological" if selected_type == "physical_biological"
                else ""
            )
            dosage_available = selected_dosage_status.strip().casefold().startswith("available")
            dose_match_count = len(_dose_matches(selected_text))
            unchanged = ""
            if selected is not None and dosage_available:
                raw_text = raw_sections.get((crop, disease, selected_feature))
                if raw_text is None:
                    raise RuntimeError(
                        f"Missing raw KB text for verified selected action {crop}/{disease}/{selected_feature}."
                    )
                unchanged = str(selected_text == raw_text).lower()
                if selected_text != raw_text:
                    raise AssertionError(
                        f"Verified selected action text changed for {crop}/{disease}/{selected_feature}."
                    )
            elif selected is not None:
                unchanged = "not_applicable"
                if dose_match_count:
                    raise AssertionError(
                        f"Dose gate leaked {dose_match_count} numeric dose-like value(s) "
                        f"for {crop}/{disease}/{code}/{selected_type}."
                    )
            result_rows.append({
                "crop": crop,
                "disease": disease,
                "is_classifier_class": "yes" if (crop, disease) in classifier_pairs else "no",
                "scenario_code": code,
                "scenario": scenario_name,
                "weather_rain_expected_within_24h": (
                    str(recommendation.rain_risk.rain_expected).lower()
                    if recommendation.rain_risk is not None else "no_weather_data"
                ),
                "weather_temperature_c": (
                    "" if provider is None
                    else str(getattr(provider, "temperature_c", None) or "")
                ),
                "weather_humidity_percent": (
                    "" if provider is None
                    else str(getattr(provider, "humidity_percent", None) or "")
                ),
                "candidate_action_types": json.dumps(
                    [action.action_type for action in recommendation.candidate_actions],
                    ensure_ascii=False,
                ),
                "feasible_action_types": json.dumps(
                    [action.action_type for action in recommendation.candidate_actions if action.feasible],
                    ensure_ascii=False,
                ),
                "rejected_actions_and_reasons": json.dumps(rejected, ensure_ascii=False),
                "selected_action_type": selected_type,
                "selected_action_feasible": str(selected is not None and selected.feasible).lower(),
                "selected_action_score": "" if selected is None else f"{selected.score:.2f}",
                "selected_action_text": selected_text,
                "selected_action_dosage_status": selected_dosage_status,
                "selected_action_dose_like_count": str(dose_match_count),
                "verified_action_text_unchanged": unchanged,
                "no_feasible_action": str(selected is None).lower(),
                "changes_between_W0_and_W1": "",
                "W0_W1_change_reason": "",
            })

    by_pair = {(row["crop"], row["disease"], row["scenario_code"]): row for row in result_rows}
    for row in result_rows:
        w0 = by_pair[(row["crop"], row["disease"], "W0")]["selected_action_type"] or None
        w1 = by_pair[(row["crop"], row["disease"], "W1")]["selected_action_type"] or None
        row["changes_between_W0_and_W1"] = str(w0 != w1).lower()
        row["W0_W1_change_reason"] = _action_change_reason(w0, w1)
    return result_rows


def _metric_rows(
    rows: list[dict[str, str]],
    classifier_only: bool,
) -> list[dict[str, object]]:
    chosen = [
        row for row in rows
        if not classifier_only or row["is_classifier_class"] == "yes"
    ]
    output = []
    for code, scenario_name, _provider in SCENARIOS:
        scenario_rows = [row for row in chosen if row["scenario_code"] == code]
        selected = [row for row in scenario_rows if row["selected_action_type"]]
        distribution = Counter(row["selected_action_type"] or "none" for row in scenario_rows)
        output.append({
            "scenario": code,
            "scenario_name": scenario_name,
            "cases": len(scenario_rows),
            "feasible_selections": len(selected),
            "feasible_rate_percent": 100 * len(selected) / len(scenario_rows) if scenario_rows else 0.0,
            "no_feasible_action": sum(row["no_feasible_action"] == "true" for row in scenario_rows),
            "physical_biological": distribution["physical_biological"],
            "pesticide": distribution["pesticide"],
        })
    return output


def _summary_text(
    rows: list[dict[str, str]],
    historical: dict[str, int],
) -> str:
    classifier_metrics = _metric_rows(rows, classifier_only=True)
    all_metrics = _metric_rows(rows, classifier_only=False)
    by_pair_scenario = {
        (row["crop"], row["disease"], row["scenario_code"]): row["selected_action_type"]
        for row in rows
    }

    def sensitivity(classifier_only: bool) -> dict[str, int]:
        pairs = sorted({
            (row["crop"], row["disease"])
            for row in rows
            if not classifier_only or row["is_classifier_class"] == "yes"
        })
        return {
            code: sum(
                by_pair_scenario[(crop, disease, "W0")]
                != by_pair_scenario[(crop, disease, code)]
                for crop, disease in pairs
            )
            for code, _name, _provider in SCENARIOS
            if code != "W0"
        }

    main_sensitivity = sensitivity(classifier_only=True)
    all_sensitivity = sensitivity(classifier_only=False)
    gated_selected = [
        row for row in rows
        if row["selected_action_type"]
        and not row["selected_action_dosage_status"].strip().casefold().startswith("available")
    ]
    leak_count = sum(int(row["selected_action_dose_like_count"]) for row in gated_selected)
    verified_selected = [row for row in rows if row["verified_action_text_unchanged"] == "true"]

    lines = [
        "Exp 6 final-KB feasibility under simulated weather scenarios",
        "",
        "The production recommendation function and production dose gate were used for every KB disease/scenario pair.",
        "Weather was simulated per scenario. Recommendations depend on the disease/KB entry, not on an image; these are per-disease results, not per-image results.",
        "",
        "Optimizer constraints and scores (as implemented):",
        "- The only optimizer feasibility constraint is rain risk: pesticide actions are infeasible when rain is expected within the checked 24-hour window; physical/biological actions are not rain-blocked.",
        "- Score terms are 1.0 base, +0.5 when that action's Dosage_Verified starts with Available, -0.3 when its dosage status contains low confidence, and +0.15 for a non-chemical physical/biological action.",
        "- Temperature, humidity, wind, and PHI are not optimizer inputs.",
        "",
        "Scenario definitions:",
        "- W0: previous mock default; no rain expected.",
        "- W1: rain expected within 24 hours.",
        "- W2: rain expected only beyond the checked window; within-window rain risk is false, so pesticides remain feasible.",
        "- W3: no weather data/provider; production fallback path leaves pesticide feasibility unconstrained.",
        "- W4: hot and humid, 35 C and 85%, with no rain expected within the checked window.",
        "- W5: cold and dry, 12 C and 40%, with no rain expected within the checked window.",
        "- Wind was skipped because the optimizer does not use wind.",
        "",
        "Main result: 14 classifier disease classes. Secondary result: all 17 KB diseases, including Black Scurf, Nematode, and Leaf Miner as text-path-only entries.",
        "",
        "14-class main metrics:",
        "scenario | feasible selections / cases | feasible rate | no feasible action | physical/biological | pesticide",
        "--- | ---: | ---: | ---: | ---: | ---:",
    ]
    for item in classifier_metrics:
        lines.append(
            f"{item['scenario']} | {item['feasible_selections']}/{item['cases']} | "
            f"{item['feasible_rate_percent']:.2f}% | {item['no_feasible_action']} | "
            f"{item['physical_biological']} | {item['pesticide']}"
        )
    lines.extend([
        "",
        "17-class secondary metrics:",
        "scenario | feasible selections / cases | feasible rate | no feasible action | physical/biological | pesticide",
        "--- | ---: | ---: | ---: | ---: | ---:",
    ])
    for item in all_metrics:
        lines.append(
            f"{item['scenario']} | {item['feasible_selections']}/{item['cases']} | "
            f"{item['feasible_rate_percent']:.2f}% | {item['no_feasible_action']} | "
            f"{item['physical_biological']} | {item['pesticide']}"
        )

    historical_diseased = historical["diseased_rows"]
    historical_all = historical["all_rows"]
    feasible_historical = historical["feasible_diseased"]
    lines.extend([
        "",
        "Earlier Exp 6 denominator verification from read-only experiment_results_v4/manifest_v4.csv and results_v4.csv:",
        f"- {historical['all_rows']} unique manifest images: {historical_diseased} diseased and {historical['healthy_rows']} healthy. Healthy rows intentionally received no action.",
        "- results_v4.csv contains two 1,700-row runs (hyperbolic_run False/True); both report the same selected-action feasibility count.",
        f"- Feasible/diseased: {feasible_historical}/{historical_diseased} = {100 * feasible_historical / historical_diseased:.2f}% (expected 1,396/1,400 = 99.71%).",
        f"- Feasible/all rows: {feasible_historical}/{historical_all} = {100 * feasible_historical / historical_all:.2f}% (expected 1,396/1,700 = 82.12%).",
        "- The earlier run used mock weather only; it is not directly comparable to these scenario results.",
        "",
        "W0-to-W1 selected action changes:",
        f"- 14-class main: {main_sensitivity['W1']} of 14 diseases changed.",
        f"- 17-class secondary: {all_sensitivity['W1']} of 17 diseases changed.",
        "- Per-disease change flag and reason are included on every scenario row in exp6_final_results.csv.",
        "",
        "Sensitivity versus W0 (number of diseases with a different selected action type):",
        "scenario | 14-class main | 17-class secondary",
        "--- | ---: | ---:",
        *(
            f"{code} | {main_sensitivity[code]} | {all_sensitivity[code]}"
            for code, _name, _provider in SCENARIOS
            if code != "W0"
        ),
        "",
        "Dose-gate integrity:",
        f"- Numeric dose-like matches in selected action text for non-Available selected action dosage rows: {leak_count} (required: 0).",
        f"- Verified selected action texts compared byte-for-byte with the raw KB description: {len(verified_selected)} checks passed.",
        "",
        "Action type distribution per scenario is shown above; no-feasible counts are explicitly reported.",
    ])
    if leak_count != 0:
        raise AssertionError(f"Dose-gate leakage count must be zero, found {leak_count}.")
    return "\n".join(lines) + "\n"


def main() -> None:
    if RESULTS_PATH.exists() or SUMMARY_PATH.exists():
        raise FileExistsError("Refusing to overwrite an existing Exp 6 output file.")
    historical = _validate_historical_counts()
    print(
        "Verified historical Exp 6: "
        f"{historical['healthy_rows']} healthy, {historical['diseased_rows']} diseased, "
        f"{historical['feasible_diseased']} feasible diseased."
    )
    print("Production optimizer constraints: pesticide is blocked by rain expected within 24h; physical/biological is not rain-blocked.")
    print("Production score terms: 1.0 base; +0.5 Available dosage; -0.3 low-confidence dosage; +0.15 physical/biological.")
    print("Temperature, humidity, wind, and PHI are not optimizer inputs.")

    retriever = HybridRetriever(str(KB_PATH))
    rows = _build_results(retriever, _load_raw_kb_sections())
    fields = list(rows[0])
    with RESULTS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = _summary_text(rows, historical)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    print("\n14-class main feasibility table")
    print("scenario | feasible/cases | rate | no feasible | physical/biological | pesticide")
    for item in _metric_rows(rows, classifier_only=True):
        print(
            f"{item['scenario']} | {item['feasible_selections']}/{item['cases']} | "
            f"{item['feasible_rate_percent']:.2f}% | {item['no_feasible_action']} | "
            f"{item['physical_biological']} | {item['pesticide']}"
        )
    print("\n17-class secondary feasibility table")
    print("scenario | feasible/cases | rate | no feasible | physical/biological | pesticide")
    for item in _metric_rows(rows, classifier_only=False):
        print(
            f"{item['scenario']} | {item['feasible_selections']}/{item['cases']} | "
            f"{item['feasible_rate_percent']:.2f}% | {item['no_feasible_action']} | "
            f"{item['physical_biological']} | {item['pesticide']}"
        )
    print("\nW0 vs W1 changes:")
    print(summary.split("W0-to-W1 selected action changes:", 1)[1].split("Dose-gate integrity:", 1)[0].strip())
    by_pair = {(row["crop"], row["disease"], row["scenario_code"]): row for row in rows}
    print("\nPer-disease W0-to-W1 action changes")
    print("crop/disease | classifier class | W0 action | W1 action | changed | reason")
    for crop, disease in sorted({(row["crop"], row["disease"]) for row in rows}):
        w0 = by_pair[(crop, disease, "W0")]
        w1 = by_pair[(crop, disease, "W1")]
        print(
            f"{crop} / {disease} | {w0['is_classifier_class']} | "
            f"{w0['selected_action_type'] or 'none'} | {w1['selected_action_type'] or 'none'} | "
            f"{w0['changes_between_W0_and_W1']} | {w0['W0_W1_change_reason']}"
        )
    print("\nVerdict: weather is simulated; the optimizer is per disease, not per image.")
    print(f"Results: {RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
