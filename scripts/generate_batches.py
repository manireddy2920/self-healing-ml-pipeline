"""
scripts/generate_batches.py
────────────────────────────
Generate production batch files for the self-healing ML pipeline.

Saves 10 batches × 2 000 rows to data/batches/ as Parquet files.
Drift is injected abruptly starting at batch 5 (batches 0-4 stable,
5-9 drifted), matching the A/B/C/D experiment setup in the README.

Usage (from the shlp/ root):
    python -m scripts.generate_batches            # default: 10 batches, drift at 5
    python -m scripts.generate_batches --batches 12 --drift-at 6
    python -m scripts.generate_batches --out data/batches --batches 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/generate_batches.py` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.generator import DriftSpec, generate_production_sequence


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate production batch Parquet files with injected drift."
    )
    parser.add_argument(
        "--out",
        default="data/batches",
        help="Output directory for batch files (default: data/batches)",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=10,
        help="Number of batches to generate (default: 10)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=2_000,
        help="Rows per batch (default: 2000)",
    )
    parser.add_argument(
        "--drift-at",
        type=int,
        default=5,
        dest="drift_at",
        help="Batch index where abrupt drift begins (default: 5)",
    )
    parser.add_argument(
        "--shift",
        type=float,
        default=2.0,
        help="Drift intensity — mean shift in units of std (default: 2.0)",
    )
    parser.add_argument(
        "--mode",
        choices=["abrupt", "gradual"],
        default="abrupt",
        help="Drift mode: abrupt (default) or gradual",
    )
    parser.add_argument(
        "--gradual-end",
        type=int,
        default=None,
        dest="gradual_end",
        help="For gradual mode: batch index where drift is fully applied "
             "(default: last batch)",
    )
    args = parser.parse_args()

    end_batch = args.gradual_end if args.gradual_end is not None else args.batches - 1

    spec = DriftSpec(
        mode=args.mode,
        start_batch=args.drift_at,
        end_batch=end_batch,
        shift_mean=args.shift,
    )

    print(f"Generating {args.batches} batches × {args.rows:,} rows")
    print(f"Drift mode : {args.mode}")
    print(f"Drift start: batch {args.drift_at}" +
          (f"  →  fully applied at batch {end_batch}" if args.mode == "gradual" else ""))
    print(f"Shift      : {args.shift}σ")
    print(f"Output dir : {args.out}")
    print()

    paths, labels = generate_production_sequence(
        output_dir=args.out,
        n_batches=args.batches,
        n_per_batch=args.rows,
        drift_spec=spec,
        seed_offset=100,
    )

    stable_count  = sum(1 for d in labels if not d)
    drifted_count = sum(1 for d in labels if d)

    for path, drifted in zip(paths, labels):
        tag = "DRIFTED" if drifted else "stable "
        print(f"  [{tag}]  {path}")

    print()
    print(f"Done. {stable_count} stable + {drifted_count} drifted batches written to '{args.out}'.")
    print()
    print("The DataLoader will now pick these up automatically when drift detection runs.")
    print("Run 'python -m src.retraining.baseline' first if you haven't already seeded the DB.")


if __name__ == "__main__":
    main()
