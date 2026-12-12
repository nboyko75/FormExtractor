"""Repeatable field accuracy/timing comparison using manually labelled crops.

Run: python -m formextractor.benchmark manifest.json --output results.json
"""

import argparse
import json
import statistics
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

from PIL import Image

from .field_images import remove_area_borders
from .recognition import FieldRecognizer
from .trocr import TrOCRLayout


def benchmark(cases, base, *, engine="optimized", repeats=2, device="cpu"):
    readers = {}
    rows = []
    for iteration in range(repeats):
        for case in cases:
            language = case.get("language", "en")
            if language not in readers:
                factory = FieldRecognizer if engine == "optimized" else TrOCRLayout
                readers[language] = factory(lang=language, device=device)
            reader = readers[language]
            with Image.open(base / case["image"]) as source:
                image = source.convert("RGB")
            try:
                for variant in ("original", "borders_removed"):
                    crop = image.copy() if variant == "original" else remove_area_borders(image)
                    started = perf_counter()
                    value, error = None, None
                    try:
                        options = {"kind": case.get("kind", "text")}
                        if engine == "optimized":
                            options["source_type"] = case.get("source_type", "printed")
                            options["original_image"] = image
                        result = reader.analyze_area(crop, **options)
                        value = result.area_value(kind=options["kind"])
                    except Exception as exc:
                        error = str(exc)
                    finally:
                        crop.close()
                    expected = case.get("expected")
                    rows.append({
                        "image": case["image"], "language": language,
                        "source_type": case.get("source_type", "printed"),
                        "kind": case.get("kind", "text"), "variant": variant,
                        "iteration": iteration, "seconds": perf_counter() - started,
                        "expected": expected, "actual": value, "error": error,
                        "exact_match": value == expected if expected is not None else None,
                    })
            finally:
                image.close()
    summary = {}
    for variant in ("original", "borders_removed"):
        selected = [row for row in rows if row["variant"] == variant]
        warm = [row for row in selected if row["iteration"] > 0]
        labelled = [row for row in warm if row["expected"] is not None]
        successful = [row["seconds"] for row in warm if row["error"] is None]
        summary[variant] = {
            "first_pass_seconds": sum(r["seconds"] for r in selected if r["iteration"] == 0),
            "warm_median_seconds": statistics.median(successful) if successful else None,
            "warm_errors": sum(r["error"] is not None for r in warm),
            "exact_field_accuracy": (
                sum(r["exact_match"] for r in labelled) / len(labelled) if labelled else None
            ),
        }
    return {"engine": engine, "summary": summary, "readings": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON list of labelled field crops")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", choices=("optimized", "trocr"), default="optimized")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--device", default="cpu", help="Handwriting device: cpu or cuda:N")
    args = parser.parse_args(argv)
    if args.repeats < 2:
        parser.error("--repeats must be at least 2 to measure warm inference")
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        parser.error("manifest must contain a nonempty list of field crops")
    protected = [args.manifest, *(args.manifest.parent / c["image"] for c in cases)]
    if args.output.resolve() in {path.resolve() for path in protected}:
        parser.error("output must not overwrite the manifest or an input crop")
    with redirect_stdout(sys.stderr):
        result = benchmark(
            cases, args.manifest.parent, engine=args.engine,
            repeats=args.repeats, device=args.device,
        )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    return int(any(row["error"] for row in result["readings"]))


if __name__ == "__main__":
    raise SystemExit(main())
