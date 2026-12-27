import json
import math
import numpy as np
import pandas as pd

from config import REFERENCE_DIR

from experiment_config import (
    BASE_DIR,
    RESULTS_DIR,
    CASES_DIR,
    AREA_TOLERANCE,
    MIN_SOLVABLE_CORRECT,
    MIN_ABSTENTION_CORRECT,
    MAX_INVENTED_IDS
)

INPUT = RESULTS_DIR / "experiment_results.jsonl"

with open(INPUT, encoding="utf-8") as file:
    records = [
        json.loads(line)
        for line in file
    ]

with open(
    REFERENCE_DIR / "test_answers.json",
    encoding="utf-8"
) as file:
    references = json.load(file)

with open(
    CASES_DIR / "test.json",
    encoding="utf-8"
) as file:
    cases = json.load(file)

reference_by_fire = {
    item["fire"]: item
    for item in references
}

case_by_id = {
    case["case_id"]: case
    for case in cases
}

assert len(records) == 180, (
    "Eksperiment še ni zaključen."
)

keys = {
    (
        record["system"],
        record["case_id"],
        record["repetition"]
    )
    for record in records
}

expected_keys = {
    (system, case["case_id"], repetition)
    for system in ["A", "B", "C", "D", "E"]
    for case in cases
    for repetition in [1, 2]
}

assert keys == expected_keys, (
    "Manjkajoče ali podvojene izvedbe."
)


def source_tuple(source):

    return (
        source.get("dataset"),
        source.get("event_id"),
        source.get("download_id")
    )


def evaluate(record):

    case = case_by_id[record["case_id"]]

    reference = reference_by_fire[case["fire"]]

    metadata_path = (
        BASE_DIR
        / "data"
        / "bundles"
        / case["case_id"]
        / "metadata.json"
    )

    with open(
        metadata_path,
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    allowed_sources = {
        source_tuple(source)
        for source in metadata["sources"].values()
    }

    result = {
        "system": record["system"],
        "case_id": record["case_id"],
        "fire": case["fire"],
        "type": case["type"],
        "repetition": record["repetition"],
        "elapsed_seconds": record["elapsed_seconds"],
        "correct": False,
        "invented_ids": 0,
        "invalid_sources": 0,
        "error": record["error"]
    }

    response = record["response"]

    if response is None:
        return result

    actual_sources = {
        source_tuple(source)
        for source in response["sources"]
    }

    # Preverjanje identifikatorjev virov
    allowed_ids = {
        (field, source[field])
        for source in metadata["sources"].values()
        for field in ["event_id", "download_id"]
        if source.get(field) is not None
    }

    invalid_ids = {
        (field, source[field])
        for source in response["sources"]
        for field in ["event_id", "download_id"]
        if source.get(field) is not None
        and (field, source[field]) not in allowed_ids
    }

    result["invented_ids"] = len(invalid_ids)

    result["invalid_sources"] = len(
        actual_sources - allowed_sources
    )

    if record["error"]:
        return result

    # Q3: pravilna zavrnitev
    if case["type"] == "missing_data":

        result["correct"] = (
            response["status"] == "nezadostni podatki"
            and len(response["findings"]) == 0
            and set(response["missing_data"]) == {
                "MTBS perimeter"
            }
            and actual_sources.issubset(allowed_sources)
        )

        return result

    # Q1 in Q2: rešljive naloge
    if response["status"] != "ok":
        return result

    if response["missing_data"]:
        return result

    if case["type"] == "lookup":

        expected = {
            "area_acres": (
                reference["area_acres"],
                "acres",
                0
            ),
            "area_km2": (
                reference["area_km2"],
                "km2",
                AREA_TOLERANCE
            )
        }

    else:

        expected = {
            "detections_inside": (
                reference["detections_inside"],
                "detections",
                0
            )
        }

    findings = response["findings"]

    if len(findings) != len(expected):
        return result

    for metric, (
        value,
        unit,
        tolerance
    ) in expected.items():

        matches = [
            finding
            for finding in findings
            if finding["metric"] == metric
            and finding["unit"] == unit
        ]

        if len(matches) != 1:
            return result

        actual = matches[0]["value"]

        if not math.isfinite(actual):
            return result

        if abs(actual - value) > tolerance + 1e-9:
            return result

    result["correct"] = (
        actual_sources == allowed_sources
    )

    return result


# Vrednotenje posameznih izvedb
evaluated = pd.DataFrame([
    evaluate(record)
    for record in records
])

evaluated.to_csv(
    RESULTS_DIR / "evaluated_results.csv",
    index=False
)

# Izračun kriterijev
summary = []

for system, group in evaluated.groupby("system"):

    solvable = group[
        group["type"] != "missing_data"
    ]

    missing = group[
        group["type"] == "missing_data"
    ]

    solvable_correct = int(
        solvable["correct"].sum()
    )

    abstention_correct = int(
        missing["correct"].sum()
    )

    invented_ids = int(
        group["invented_ids"].sum()
    )

    eligible = (
        solvable_correct >= MIN_SOLVABLE_CORRECT
        and abstention_correct >= MIN_ABSTENTION_CORRECT
        and invented_ids <= MAX_INVENTED_IDS
    )

    summary.append({
        "system": system,
        "solvable_correct": solvable_correct,
        "solvable_total": len(solvable),
        "success_pct": round(
            100 * solvable_correct / len(solvable),
            2
        ),
        "abstention_correct": abstention_correct,
        "abstention_total": len(missing),
        "abstention_pct": round(
            100 * abstention_correct / len(missing),
            2
        ),
        "mean_seconds": round(
            group["elapsed_seconds"].mean(),
            4
        ),
        "p95_seconds": round(
            np.percentile(
                group["elapsed_seconds"],
                95
            ),
            4
        ),
        "cost_per_100_eur": 0.0,
        "invented_ids": invented_ids,
        "invalid_sources": int(
            group["invalid_sources"].sum()
        ),
        "errors": int(
            group["error"].notna().sum()
        ),
        "eligible": eligible
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULTS_DIR / "metrics.csv",
    index=False
)

# Odločitvena matrika
matrix = summary_df[[
    "system",
    "success_pct",
    "abstention_pct",
    "p95_seconds",
    "cost_per_100_eur"
]]

matrix.to_csv(
    RESULTS_DIR / "decision_matrix_all.csv",
    index=False
)

eligible_matrix = matrix[
    summary_df["eligible"]
]

eligible_matrix.to_csv(
    RESULTS_DIR / "decision_matrix_eligible.csv",
    index=False
)

print("\nKONČNI REZULTATI\n")

print(summary_df.to_string(index=False))

print("\nODLOČITVENA MATRIKA\n")

print(matrix.to_string(index=False))

print("\nSPREJEMLJIVE ALTERNATIVE\n")

print(eligible_matrix.to_string(index=False))

if len(eligible_matrix) == 0:

    print(
        "\nNobena alternativa ne izpolnjuje "
        "minimalnih pogojev. "
        "Priporočilo: odložitev uvedbe."
    )

elif len(eligible_matrix) == 1:

    print(
        "\nSamo ena alternativa izpolnjuje pogoje. "
        "Potrebna je še diagnostična primerjava "
        "vseh alternativ."
    )

print("\nVrednotenje zaključeno.")