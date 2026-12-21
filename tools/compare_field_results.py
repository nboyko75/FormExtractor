"""Compare an OCR diagnostic run with an independent field/value reference.

Usage: python tools/compare_field_results.py EXPECTED READINGS OUTPUT_DIRECTORY
Expected lines use Area1: "value" or Table1Area3Row2: "value". READINGS is the
JSON list of {name, raw, options, data, error} records captured during recognition.
The reference is never supplied to the recognizer or to candidate generation.
"""

import argparse
import csv
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


def equivalent(expected, actual, kind):
    if actual is None:
        return False
    if kind in ("number", "integer"):
        try:
            return Decimal(expected.replace(",", ".")) == Decimal(actual.replace(",", "."))
        except InvalidOperation:
            return False
    # A decimal comma and point express the same value inside a text identifier.
    return re.sub(r"(?<=\d),(?=\d)", ".", expected) == re.sub(
        r"(?<=\d),(?=\d)", ".", actual,
    )


def compare(expected_path, readings_path, output):
    expected = {}
    for line in expected_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        name, value = line.split(":", 1)
        if name in expected:
            raise ValueError(f"Duplicate expected field: {name}")
        expected[name] = json.loads(value.strip())
    readings = json.loads(readings_path.read_text(encoding="utf-8"))
    actual = {item["name"]: item for item in readings}
    if len(actual) != len(readings):
        raise ValueError("Duplicate recognized field names")
    rows = []
    for name, target in expected.items():
        item = actual.get(name, {})
        value = item.get("raw") or None
        kind = item.get("options", {}).get("kind", "text")
        rows.append({
            "field": name, "expected": target, "actual": value,
            "matches": equivalent(target, value, kind),
            "confidence": item.get("data", {}).get("comparison_confidence"),
            "error": item.get("error", "" if name in actual else "Not evaluated"),
        })
    report = {
        "expected_fields": len(expected),
        "evaluated_fields": sum(name in actual for name in expected),
        "populated_fields": sum(row["actual"] is not None for row in rows),
        "matching_fields": sum(row["matches"] for row in rows),
        "unexpected_fields": sorted(actual.keys() - expected.keys()),
        "fields": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["field"])
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", type=Path)
    parser.add_argument("readings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = compare(args.expected, args.readings, args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "fields"}))
