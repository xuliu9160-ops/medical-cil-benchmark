"""WP-7 -- compare candidate CT input configurations on a QC subset.

Brief §WP-7 requires at least three candidate input configurations compared on
100-300 scans before the final input is fixed, on peak VRAM, samples per second,
processed size, anatomical coverage and visual quality.

**Three of those five axes are pinned by the frozen architecture, and saying so
is more useful than pretending to measure them.** Brief §1.3 freezes the 3D
tokenizer at 112x112x112 with 16x16x16 patches, so every candidate produces the
same tensor shape. Peak VRAM and processed size are therefore *identical* across
candidates by construction, and are measured once for the shape rather than
three times for show. What actually differs -- and what the choice is really
about -- is **which cubic millimetres of the patient those 112 samples span**:

* ``whole_resize``   the entire field of view squeezed into 112^3. Nothing is
  lost, but the voxels are anisotropic and their physical size varies from
  patient to patient, so the network never sees a stable scale.
* ``iso3mm_padcrop`` resample to 3.0 mm isotropic, then centre pad/crop. Scale is
  now a constant across patients, at the cost of cropping whoever does not fit.
* ``body_iso``       crop to the label-free body bounding box first, then
  resample. Spends the 112 samples on the patient instead of on the air around
  them, at the cost of a per-patient scale again.

No step reads a label and no crop is driven by a finding (brief §WP-7). The QC
subset is drawn from **train and dev only** -- never test (§3 law 4).

Restricted output: the per-scan CSV lands in ``audit_workspace/`` because it
carries scan identifiers; the JSON report carries counts, statistics and
distributions only (§11).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.volume_preprocess import (  # noqa: E402
    HU_FLOOR,
    InputConfig,
    apply_hu_floor,
    body_bounding_box,
    canonicalise,
    check_orientation,
    prepare,
)
from remcil.data.volume_qc import AIR_TOLERANCE_HU, air_peak  # noqa: E402

SEED = 2027

CANDIDATES = (
    InputConfig(
        name="whole_resize",
        isotropic_mm=None,
        crop_to_body=False,
        description="entire field of view resized into 112^3; anisotropic voxels",
    ),
    InputConfig(
        name="iso3mm_padcrop",
        isotropic_mm=3.0,
        crop_to_body=False,
        description="3.0 mm isotropic, then deterministic centre pad/crop",
    ),
    InputConfig(
        name="iso4mm_padcrop",
        isotropic_mm=4.0,
        crop_to_body=False,
        description=(
            "4.0 mm isotropic, then pad/crop -- 4 mm x 112 = 448 mm, which is "
            "the measured 95th-percentile body extent, so it is the smallest "
            "isotropic spacing that does not crop most patients"
        ),
    ),
    InputConfig(
        name="body_iso",
        isotropic_mm=None,
        crop_to_body=True,
        description="label-free body bounding box, then resize into 112^3",
    ),
)


def choose_subset(manifest_dir: Path, media_root: Path, count: int) -> List[dict]:
    """Deterministic QC subset from train and dev cohorts that is on disk.

    Test cohorts are excluded by construction, not by filtering: they are never
    read. Selection is a seeded shuffle of the canonical reconstructions whose
    file has landed, so the subset is reproducible and does not drift as more of
    the download arrives -- it only grows.
    """
    frames = []
    for name in (
        "ctrate_t0_train",
        "ctrate_t1_train",
        "ctrate_t2_train",
        "ctrate_t0_dev",
    ):
        frame = pd.read_parquet(manifest_dir / f"{name}.parquet")
        frame = frame.loc[frame["exclusion_reason"] == ""]
        frames.append(frame.assign(cohort=name))
    pool = pd.concat(frames, ignore_index=True)
    pool = pool.drop_duplicates(subset=["reconstruction_id"])
    rows = pool.to_dict("records")
    rows.sort(key=lambda row: row["reconstruction_id"])
    random.Random(SEED).shuffle(rows)

    chosen: List[dict] = []
    for row in rows:
        path = media_root / row["raw_path"].replace("dataset/", "")
        if path.exists():
            row["_path"] = path
            chosen.append(row)
        if len(chosen) >= count:
            break
    return chosen


def measure_shape_cost(shape, batch_size: int) -> dict:
    """Peak VRAM and forward throughput for the frozen tokenizer at ``shape``.

    Measured once. Every candidate feeds the model the same tensor, so a
    per-candidate VRAM table would be three copies of one number dressed up as a
    comparison.
    """
    import torch

    from remcil.models.config import model_config_from_dict
    from remcil.models.factory import build_initial_model

    if not torch.cuda.is_available():
        return {"available": False, "reason": "no CUDA device"}
    device = torch.device("cuda:0")
    architecture = json.loads(
        Path("configs/core/md_mcil_v0.1_architecture.json").read_text()
    )
    architecture.pop("_comment", None)
    config = model_config_from_dict(architecture)
    if tuple(config.tokenizer_3d.volume_size) != tuple(shape):
        raise SystemExit(
            f"the frozen tokenizer expects {config.tokenizer_3d.volume_size} but "
            f"the candidates produce {list(shape)}; brief §1.3 freezes the "
            "architecture, so this is a bug in the candidates, not a setting"
        )
    model = build_initial_model(
        config,
        initial_num_classes=18,
        model_init_seed=SEED,
        head_init_seed=architecture.get("head_init_seed", SEED),
    ).to(device)
    model.eval()
    batch = torch.zeros((batch_size, 1, *shape), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(3):
            model(batch)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(10):
            model(batch)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    return {
        "available": True,
        "device": torch.cuda.get_device_name(device),
        "batch_size": batch_size,
        "peak_vram_MiB": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        "forward_samples_per_second": round(10 * batch_size / elapsed, 2),
    }


def render_triplanar(volume: np.ndarray, path: Path, window=(-1000, 400)) -> None:
    """Axial / coronal / sagittal mid-slices side by side, for the eye.

    Brief §WP-7 makes visual verification of axis order and flips mandatory, and
    it cannot be delegated to an assertion: an upside-down volume is perfectly
    self-consistent. Windowing here is display-only and touches nothing cached.
    """
    from PIL import Image

    lo, hi = window
    clipped = np.clip(volume.astype(np.float32), lo, hi)
    scaled = ((clipped - lo) / (hi - lo) * 255).astype(np.uint8)
    depth, rows, cols = scaled.shape
    # Radiological convention, because the point of the picture is that a human
    # can tell at a glance that it is wrong: axial viewed from the feet
    # (anterior up, patient's left on the image right), coronal and sagittal
    # with superior up. The array itself is (S, A, R) with all three axes
    # increasing; only the *display* is flipped.
    axial = scaled[depth // 2, :, :][::-1, ::-1]
    coronal = scaled[:, rows // 2, :][::-1, ::-1]
    sagittal = scaled[:, :, cols // 2][::-1]
    height = max(axial.shape[0], coronal.shape[0], sagittal.shape[0])
    panels = []
    for panel in (axial, coronal, sagittal):
        pad = np.zeros((height, panel.shape[1]), dtype=np.uint8)
        pad[: panel.shape[0], :] = panel
        panels.append(pad)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(panels, axis=1)).save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--media-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--renders", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    # A smoke run has to be possible, but it must not be able to masquerade as
    # the real comparison: anything below 100 is recorded as a smoke run in the
    # report itself, where a reader will see it.
    parser.add_argument("--min-scans", type=int, default=100)
    args = parser.parse_args()

    subset = choose_subset(args.manifest_dir, args.media_root, args.count)
    if len(subset) < args.min_scans:
        raise SystemExit(
            f"only {len(subset)} canonical reconstructions available; brief "
            f"§WP-7 asks for 100-300 and --min-scans is {args.min_scans}"
        )

    import nibabel

    rows, failures = [], []
    for index, entry in enumerate(subset, 1):
        try:
            image = nibabel.load(str(entry["_path"]))
            canonical = canonicalise(image)
        except Exception as error:  # a single failure must not abort the pass
            failures.append(
                {"error_class": type(error).__name__, "error": str(error)[:200]}
            )
            continue
        raw_bytes = entry["_path"].stat().st_size
        # The assertion belongs on the **stored** values, before the floor is
        # applied. After clamping, the padding becomes -1024, which is inside
        # the +/-50 band and therefore indistinguishable from air -- the
        # post-transform check would pass on a volume whose real air peak was
        # never measured. So the governing verdict is this one, and the
        # per-candidate verdict below is a regression check that the transform
        # did not move the peak, not the physical assertion itself.
        stored = np.asarray(canonical.array, dtype=np.float32)
        # No `padding=`: the sentinel is detected, not taken to be the minimum
        # (the 2026-09-08 repair -- see `remcil.data.volume_qc`).
        stored_peak = air_peak(stored, slice_axis=0)
        orientation = check_orientation(stored)
        # One mask per volume, shared by every candidate.
        floored, _ = apply_hu_floor(stored, HU_FLOOR)
        box = body_bounding_box(floored, canonical.spacing)
        del floored
        for config in CANDIDATES:
            start = time.perf_counter()
            volume, record = prepare(canonical, config, box=box)
            elapsed = time.perf_counter() - start
            # Post-transform the padding has already been folded into the
            # -1024 floor, so there is no sentinel to find and nothing to
            # exclude: measure the band as-is.
            peak = air_peak(
                volume.astype(np.float32), slice_axis=0, detect_out_of_field=False
            )
            record.update(
                {
                    "reconstruction_id": entry["reconstruction_id"],
                    "cohort": entry["cohort"],
                    "seconds": round(elapsed, 4),
                    "raw_bytes": raw_bytes,
                    "processed_bytes": int(volume.nbytes),
                    "orientation_verdict": orientation.verdict,
                    "orientation_unanimous": orientation.unanimous,
                    "air_peak_as_stored": stored_peak.peak,
                    "air_peak_verdict_as_stored": stored_peak.verdict,
                    "air_peak_after_transform": peak.peak,
                    "air_peak_verdict_after_transform": peak.verdict,
                    "body_fraction": round(
                        float((volume > -300).sum()) / volume.size, 6
                    ),
                }
            )
            rows.append(record)
            if index <= args.renders:
                render_triplanar(
                    volume,
                    args.out_dir
                    / "renders"
                    / config.name
                    / f"{entry['reconstruction_id']}.png",
                )
        if index % 10 == 0:
            print(f"[wp7] {index}/{len(subset)}", flush=True)

    frame = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / "wp7_candidate_rows.csv", index=False)

    per_config = {}
    for name, group in frame.groupby("config"):
        verdicts = group["air_peak_verdict_after_transform"].value_counts().to_dict()
        per_config[name] = {
            "scans": int(len(group)),
            "seconds_per_scan_median": round(float(group["seconds"].median()), 4),
            "scans_per_second": round(1.0 / float(group["seconds"].median()), 3),
            "processed_bytes_per_scan": int(group["processed_bytes"].iloc[0]),
            "air_peak_verdict_after_transform": verdicts,
            "air_peak_median_after_transform": float(
                group["air_peak_after_transform"].median()
            ),
            "body_fraction_median": round(float(group["body_fraction"].median()), 5),
            "voxels_kept_after_body_crop_median": round(
                float(group["voxels_kept_after_body_crop"].median()), 5
            ),
            "physically_cropped_scans": int(group["physically_cropped"].sum()),
            "clamped_fraction_median": round(
                float(group["clamp"].map(lambda c: c["clamped_fraction"]).median()), 6
            ),
            "scans_with_multi_valued_clamp": int(
                (~group["clamp"].map(lambda c: c["single_valued"])).sum()
            ),
        }

    total_scans = int(frame["reconstruction_id"].nunique())
    stored = frame.drop_duplicates(subset=["reconstruction_id"])
    bbox_quarantine = stored.loc[stored["body_box_verdict"] != "pass"]
    if len(bbox_quarantine):
        # Same treatment as an air-peak failure (DM-009 requirement 2): flagged,
        # counted, neither excluded nor accepted.
        bbox_quarantine[
            [
                "reconstruction_id",
                "body_extent_mm",
                "source_extent_mm",
                "body_box_verdict",
            ]
        ].to_csv(args.out_dir / "body_bbox_quarantine.csv", index=False)
    quarantine = stored.loc[stored["air_peak_verdict_as_stored"] != "pass"]
    if len(quarantine):
        # Neither excluded nor accepted (DM-007 R7): quarantined, counted, and
        # left for a ruling once the full-corpus count and a characterisation
        # of *why* they fail are both in hand.
        quarantine[["reconstruction_id", "air_peak_as_stored", "source_shape"]].to_csv(
            args.out_dir / "hu_air_peak_quarantine.csv", index=False
        )
    payload = {
        "generated_by": "scripts/wp7_candidate_compare.py",
        "seed": SEED,
        "scans_compared": total_scans,
        "is_smoke_run": total_scans < 100,
        "read_failures": len(failures),
        "failure_classes": sorted({f["error_class"] for f in failures}),
        "air_tolerance_hu": AIR_TOLERANCE_HU,
        "body_box": {
            "verdict": stored["body_box_verdict"].value_counts().to_dict(),
            "quarantined": int(len(bbox_quarantine)),
            "extent_mm_median": [
                round(
                    float(pd.DataFrame(stored["body_extent_mm"].tolist())[i].median()),
                    1,
                )
                for i in range(3)
            ],
        },
        "clamped_voxel_location": {
            "scans_with_clamping": int(
                stored["clamp"].map(lambda c: c["clamped_voxels"] > 0).sum()
            ),
            "median_edge_distance_voxels": float(
                pd.Series(
                    [
                        c["median_edge_distance"]
                        for c in stored["clamp"]
                        if c["median_edge_distance"] is not None
                    ]
                ).median()
            ),
            "share_within_4_voxels_of_edge_median": float(
                pd.Series(
                    [
                        c["near_edge_share"].get("4", 0.0)
                        for c in stored["clamp"]
                        if c["near_edge_share"]
                    ]
                ).median()
            ),
            "share_within_16_voxels_of_edge_median": float(
                pd.Series(
                    [
                        c["near_edge_share"].get("16", 0.0)
                        for c in stored["clamp"]
                        if c["near_edge_share"]
                    ]
                ).median()
            ),
        },
        "orientation_check": {
            "verdict": stored["orientation_verdict"].value_counts().to_dict(),
            "unanimous_over_five_slices": int(stored["orientation_unanimous"].sum()),
        },
        "air_peak_as_stored": {
            "verdict": stored["air_peak_verdict_as_stored"].value_counts().to_dict(),
            "median": float(stored["air_peak_as_stored"].median()),
            "min": float(stored["air_peak_as_stored"].min()),
            "max": float(stored["air_peak_as_stored"].max()),
            "empirical_tolerance_hu": float(
                (stored["air_peak_as_stored"] + 1000.0).abs().max()
            ),
            "quarantined": int(len(quarantine)),
        },
        "hu_floor": HU_FLOOR,
        "frozen_tokenizer_shape": [112, 112, 112],
        "shape_cost_measured_once": measure_shape_cost(
            (112, 112, 112), args.batch_size
        ),
        "candidates": {c.name: c.description for c in CANDIDATES},
        "per_config": per_config,
        "orientation_codes_seen": sorted(
            frame["original_orientation"].value_counts().to_dict().items()
        ),
        "source_spacing_mm_median": [
            round(
                float(pd.DataFrame(frame["source_spacing_mm"].tolist())[i].median()), 4
            )
            for i in range(3)
        ],
        "cache_dir": str(args.cache_dir),
        "cache_dir_is_local": not str(args.cache_dir).startswith("@SHARED_STORAGE@"),
    }
    tmp = args.out_dir / "wp7_candidate_report.json.part"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.out_dir / "wp7_candidate_report.json")
    print(json.dumps(payload["per_config"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
