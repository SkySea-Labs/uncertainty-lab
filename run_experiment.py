#!/usr/bin/env python3
"""Run from this directory: python3 run_experiment.py"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from uncertainty_lab.core import run_seed  # noqa: E402


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    output = []
    for split in ("id_test", "shifted_test"):
        for method in ("raw", "overconfident", "temperature_scaled"):
            selected = [row for row in rows if row["split"] == split and row["method"] == method]
            for metric in ("accuracy", "brier", "nll", "ece", "threshold_0.9_coverage", "threshold_0.9_risk"):
                values = [row[metric] for row in selected if row[metric] is not None]
                output.append({"split": split, "method": method, "metric": metric,
                               "mean": statistics.mean(values) if values else None,
                               "sd_across_seeds": statistics.stdev(values) if len(values) > 1 else None,
                               "seeds_with_defined_metric": len(values)})
    return output


def svg_plot(path, risk_rows):
    """Exact static plot from measured values; all three methods have the same ranks."""
    width, height = 760, 470
    x = lambda value: 80 + 620 * value
    y = lambda value: 370 - 300 * value
    chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
              '<rect width="760" height="470" fill="#fff"/>',
              '<g font-family="sans-serif" fill="#17243b">',
              '<text x="40" y="30" font-size="20" font-weight="bold">Confidence-based abstention under distribution shift</text>',
              '<text x="40" y="55" font-size="13">Binary synthetic data; means across seeds. Positive temperature scaling preserves the curve.</text>']
    for tick in range(6):
        risk = tick / 5
        chunks.extend([f'<line x1="80" y1="{y(risk)}" x2="700" y2="{y(risk)}" stroke="#e2e8f0"/>',
                       f'<text x="62" y="{y(risk)+4}" font-size="12" text-anchor="end">{risk:.1f}</text>'])
    for coverage in (0, 0.25, 0.5, 0.75, 1):
        chunks.append(f'<text x="{x(coverage)}" y="392" font-size="12" text-anchor="middle">{coverage:.0%}</text>')
    chunks.extend(['<line x1="80" y1="70" x2="80" y2="370" stroke="#17243b"/>',
                   '<line x1="80" y1="370" x2="700" y2="370" stroke="#17243b"/>',
                   '<text x="390" y="420" font-size="14" text-anchor="middle">Coverage: fraction of examples answered</text>',
                   '<text x="20" y="245" font-size="14" transform="rotate(-90 20 245)">Risk: error rate among answered examples</text>'])
    for offset, (split, color, label) in enumerate((("id_test", "#167d8d", "In-distribution test"), ("shifted_test", "#b7472a", "Shifted test"))):
        points = []
        for coverage in (0.1, 0.25, 0.5, 0.75, 1.0):
            selected = [row for row in risk_rows if row["split"] == split and row["method"] == "raw" and row["requested_coverage"] == coverage]
            risk = statistics.mean(row["risk"] for row in selected)
            actual_coverage = statistics.mean(row["coverage"] for row in selected)
            points.append(f"{x(actual_coverage):.2f},{y(risk):.2f}")
            chunks.append(f'<circle cx="{x(actual_coverage):.2f}" cy="{y(risk):.2f}" r="4" fill="{color}"/>')
        chunks.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        chunks.append(f'<text x="{85 + offset * 270}" y="450" font-size="13" fill="{color}">{label}</text>')
    chunks.append('</g></svg>')
    path.write_text("\n".join(chunks) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 51, 71])
    parser.add_argument("--calibration-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=4000)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.calibration_size <= 0 or args.test_size <= 0:
        parser.error("Sample sizes must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct for the across-seed summaries")
    runs = [run_seed(seed, args.calibration_size, args.test_size) for seed in args.seeds]
    metric_rows = [row for run in runs for row in run["metrics"]]
    risk_rows = [row for run in runs for row in run["risk_coverage"]]
    bin_rows = [row for run in runs for row in run["calibration_bins"]]
    summary = aggregate(metric_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "metrics.csv", metric_rows)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "risk_coverage.csv", risk_rows)
    write_csv(args.output / "calibration_bins.csv", bin_rows)
    source_files = [ROOT / "run_experiment.py", ROOT / "src/uncertainty_lab/core.py", ROOT / "src/uncertainty_lab/__init__.py"]
    metadata = {
        "experiment": "synthetic-confidence-v1", "synthetic_only": True,
        "python": platform.python_version(), "seeds": args.seeds,
        "calibration_examples_per_seed": args.calibration_size,
        "examples_per_test_split_per_seed": args.test_size,
        "overconfidence_logit_factor": 2.5, "temperature_grid": "201 log-spaced values from 0.25 to 8, plus 1",
        "temperature_fit_data": "calibration only; no fitting on either test split",
        "split_seed_derivation": "first 16 SHA256 bytes of uncertainty-lab:{seed}:{split}, big endian",
        "ece": "10 equal-width top-label confidence bins on [0,1]; final bin includes 1",
        "uncertainty_summary": "sample standard deviation across independent seeds; not a confidence interval",
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        "fitted_temperatures": [{"seed": run["seed"], "temperature": run["temperature"]} for run in runs],
        "reproduce": "python3 run_experiment.py --seeds " + " ".join(map(str, args.seeds)) + f" --calibration-size {args.calibration_size} --test-size {args.test_size}",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lookup = {(row["split"], row["method"], row["metric"]): row for row in summary}
    lines = ["# Experiment report", "", "Synthetic demonstration only. These results do not establish real-world model safety.", "", "## Measured results", "", "Means ± sample standard deviations across seeds; all values are fractions, except NLL (nats).", "", "| Split | Method | Accuracy | Brier ↓ | ECE ↓ | NLL ↓ |", "|---|---|---:|---:|---:|---:|"]
    for split in ("id_test", "shifted_test"):
        for method in ("raw", "overconfident", "temperature_scaled"):
            cells = [split, method]
            for metric in ("accuracy", "brier", "ece", "nll"):
                row = lookup[(split, method, metric)]
                cells.append(f"{row['mean']:.4f}" + (f" ± {row['sd_across_seeds']:.4f}" if row['sd_across_seeds'] is not None else ""))
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## What the design allows us to conclude", "", "- For this binary classifier, a positive temperature changes probabilities while preserving the predicted class and confidence ordering (apart from numerical ties). Consequently, accuracy and fixed-coverage selective risk are unchanged.", "- Compare raw and temperature-scaled Brier/ECE with the overconfident baseline above. Calibration uses its own sample; any improvement is measured on held-out examples.", "- The shifted labels depend partly on an unobserved variable and a changed intercept. A temperature fitted on the original calibration distribution cannot generally repair that shift.", "- A confidence threshold of 0.9 is not a 90% accuracy guarantee. See metrics.csv for its measured coverage and error rate under each condition.", f"- These {len(args.seeds)} synthetic seeds measure variability within this generator. They do not represent different real-world domains, models, users, or safety hazards.", "", "![Risk versus coverage](risk_coverage.svg)", "", "## Reproduce", "", "```bash", metadata["reproduce"], "```", "", "See metadata.json for sample sizes, source hashes, fitted temperatures, and Python version."]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    svg_plot(args.output / "risk_coverage.svg", risk_rows)
    print("\n".join(lines[:17]))
    print(f"\nWrote 7 result files to {args.output}")


if __name__ == "__main__":
    main()
