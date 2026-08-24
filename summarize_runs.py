#!/usr/bin/env python3
"""Turn the ablation logs into one comparison table.

Reads logs/*.log, extracts per-epoch validation IoU, and reports the best
value each arm reached for each class.

The column that matters is CENTERLINE. Pavement is dense and easy and will
dominate any mean, so an arm can post a respectable average while never
finding a line. Hold-short is rare (0.05% of pixels) and its IoU will be noisy
and low regardless -- do not read much into small differences there.

Usage:
    cd ~/TaxiLocalizationSemanticFiltering
    python summarize_runs.py
    python summarize_runs.py --csv results/ablation_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

VAL_RE = re.compile(r"Val Loss = ([\d.]+), Val IoU = \[([^\]]+)\]")
ARM_RE = re.compile(r"augmentation arm '([^']+)'")
CLASSES = ["hold-short", "centerline", "pavement"]


def parse_log(path: Path) -> dict | None:
    text = path.read_text(errors="replace")

    arm_match = ARM_RE.search(text)
    arm = arm_match.group(1) if arm_match else "?"

    epochs = []
    for loss, ious in VAL_RE.findall(text):
        values = [float(v) for v in ious.split(",")]
        if len(values) == 3:
            epochs.append((float(loss), values))
    if not epochs:
        return None

    best = {}
    for i, name in enumerate(CLASSES):
        best[name] = max(e[1][i] for e in epochs)
    best_mean = max(sum(e[1]) / 3 for e in epochs)
    best_loss = min(e[0] for e in epochs)

    # Which arm/pool this run used, from the filename: seg_<size>_<pool>_<arm>
    stem = path.stem
    pool = "?"
    parts = stem.split("_")
    if len(parts) >= 3:
        pool = parts[2]

    return {
        "log": path.name,
        "arm": arm,
        "pool": pool,
        "epochs": len(epochs),
        "best_loss": best_loss,
        "best_mean": best_mean,
        **{f"best_{n}": best[n] for n in CLASSES},
        "final_centerline": epochs[-1][1][1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--csv", default=None, help="also write a CSV here")
    args = parser.parse_args()

    log_dir = Path(args.logs)
    rows = []
    # Only per-run logs. A tee'd sweep log contains every arm concatenated, so
    # parsing it yields a phantom row whose "best" is the max across all arms.
    for path in sorted(log_dir.glob("seg_*.log")):
        parsed = parse_log(path)
        if parsed:
            rows.append(parsed)

    if not rows:
        raise SystemExit(f"no parseable logs under {log_dir}")

    # Best run per (arm, pool); later runs win ties.
    latest: dict[tuple[str, str], dict] = {}
    for row in rows:
        latest[(row["arm"], row["pool"])] = row
    rows = list(latest.values())
    rows.sort(key=lambda r: -r["best_centerline"])

    print(f"\n{'arm':<12}{'pool':<9}{'ep':>4}"
          f"{'CENTERLINE':>13}{'pavement':>11}{'hold-short':>12}"
          f"{'mean':>9}{'val loss':>10}")
    print("-" * 80)
    for row in rows:
        print(f"{row['arm']:<12}{row['pool']:<9}{row['epochs']:>4}"
              f"{row['best_centerline']:>13.4f}{row['best_pavement']:>11.4f}"
              f"{row['best_hold-short']:>12.4f}"
              f"{row['best_mean']:>9.4f}{row['best_loss']:>10.4f}")

    baseline = latest.get(("none", "max"))
    if baseline:
        print(f"\nRelative to the 'none / max' baseline "
              f"(centerline {baseline['best_centerline']:.4f}):\n")
        for row in rows:
            if row is baseline:
                continue
            base = baseline["best_centerline"]
            delta = row["best_centerline"] - base
            pct = 100 * delta / base if base > 1e-9 else float("nan")
            sign = "+" if delta >= 0 else ""
            print(f"  {row['arm']:<12}{row['pool']:<9}"
                  f"{sign}{delta:>8.4f}  ({sign}{pct:.1f}%)")

    print("\nRead CENTERLINE, not mean. Pavement is ~72% of pixels and will")
    print("carry any average. These are best-epoch values on the fixed,")
    print("never-augmented validation split, so arms are directly comparable.")
    print("They are SIM validation numbers -- they say nothing yet about real")
    print("footage. That comes from running the arms through step 3.\n")

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
