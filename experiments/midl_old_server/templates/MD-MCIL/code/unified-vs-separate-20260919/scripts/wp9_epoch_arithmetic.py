#!/usr/bin/env python3
"""How many steps is an epoch, and how often is each sample seen?

Written because the first answer was wrong. The cost table in freeze report §25
took the 3D pool from ``wc -l`` on ``ctrate_t0_train.csv`` -- 14,082 -- when the
pool the loader actually iterates is 7,239. The manifest carries every row it
ever considered and marks the rejected ones with an ``exclusion_reason``;
:func:`remcil.data.manifest_dataset.rows_from_records` drops those in one place
so that no downstream consumer can forget to. Reading the CSV goes around that
function, and the count that comes back is the file's, not the benchmark's.

So this script asks the code that decides the pool, not the file that reports
it. Everything else -- steps per epoch, wall clock, how many times a 2D sample
is seen -- follows from those two numbers per stage and the measured step rate,
and is printed rather than carried in prose (§8.3.7: a quoted measurement
carries its clock time or is re-measured).

Step counts come from ``torch.utils.data.DataLoader`` itself rather than from a
hand-written ``ceil``, because ``drop_last`` is the kind of off-by-one that a
re-derivation reproduces and a measurement does not. Companion draws are
counted the same way, through :func:`remcil.data.synthetic.samples_drawn`:
``steps x batch`` over-counts, because the companion's own last batch of each
cycle is short and at T2 the companion cycles five times inside one epoch.

Usage:
    python3 scripts/wp9_epoch_arithmetic.py [--step-seconds 0.267]
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from torch.utils.data import DataLoader  # noqa: E402

from remcil.data.manifest_dataset import rows_from_records  # noqa: E402
from remcil.data.synthetic import epoch_batch_sizes, samples_drawn  # noqa: E402

MANIFESTS = pathlib.Path(
    "@LICENSED_ROOT@/CIL/data/benchmark_v0.1.0/manifests"
)
STAGES = ("t0", "t1", "t2")
#: 18 names are not needed to count rows; decode_observations only needs a list
#: as long as the encoded vectors.
CLASSES = [f"c{i}" for i in range(18)]


def pool(name: str) -> tuple[int, int]:
    """(rows in the file, rows in the benchmark) for one manifest."""
    with (MANIFESTS / f"{name}.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    return len(records), len(rows_from_records(records, CLASSES))


def steps(pool_size: int, batch: int) -> int:
    """Ask the DataLoader, so drop_last is whatever the loader says it is."""
    return len(DataLoader(range(pool_size), batch_size=batch, drop_last=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b2d", type=int, default=32)
    parser.add_argument("--b3d", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--step-seconds",
        type=float,
        default=0.267,
        help="measured mixed_train_step time; default is the RTX PRO 4500 "
        "reading of 2026-09-08 16:04 at b2d=32 b3d=8",
    )
    args = parser.parse_args()

    print(f"b_2D={args.b2d}  b_3D={args.b3d}  epochs/stage={args.epochs}")
    print()
    header = (
        f"{'stage':<6}{'3D rows':>9}{'3D pool':>9}{'2D rows':>9}{'2D pool':>9}"
        f"{'steps/ep':>10}{'3D pass':>9}{'2D drawn':>10}{'2D passes':>11}"
        f"{'views@N':>9}"
    )
    print(header)
    print("-" * len(header))
    total_steps = 0
    per_stage_passes = {}
    for stage in STAGES:
        rows3, pool3 = pool(f"ctrate_{stage}_train")
        rows2, pool2 = pool(f"mimic_{stage}_train")
        n_steps = steps(pool3, args.b3d)
        total_steps += n_steps * args.epochs
        drawn3 = samples_drawn(epoch_batch_sizes(pool3, args.b3d, False), n_steps)
        drawn = samples_drawn(epoch_batch_sizes(pool2, args.b2d, False), n_steps)
        passes = drawn / pool2
        per_stage_passes[stage] = passes
        print(
            f"{stage.upper():<6}{rows3:>9,}{pool3:>9,}{rows2:>9,}{pool2:>9,}"
            f"{n_steps:>10,}{drawn3 / pool3:>9.3f}{drawn:>10,}{passes:>11.3f}"
            f"{passes * args.epochs:>9.1f}"
        )
    print()
    ratio = per_stage_passes["t2"] / per_stage_passes["t0"]
    print(
        f"T2 / T0 exposure ratio: {ratio:.3f}. The idealised ratio is the pool "
        f"ratio itself, because the drawn count would cancel; it does not "
        f"cancel exactly, because the companion's short tail batch falls in a "
        f"different place at each stage."
    )
    seconds = total_steps * args.step_seconds
    print(
        f"3 stages x {args.epochs} epochs = {total_steps:,} steps "
        f"= {seconds / 3600:.2f} h of compute at {args.step_seconds * 1000:.0f} ms/step"
    )
    print(
        "'2D passes' is the anchor-driven number of times the stage's own 2D "
        "pool is covered in one epoch; 'views@N' is that times the epoch count. "
        "Both denominators are the stage's 2D pool -- not the 116k rows in the "
        "manifest file, and not the other stage's pool."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
