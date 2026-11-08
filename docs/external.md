# Internal selection and external evaluation

Start after the [training matrix](training.md) and the
[order/DINO runs](../experiments/adaptation_and_robustness/README.md#class-order-and-dino-experiments)
have produced their development predictions and canonical checkpoints. The
[internal evaluation guide](internal.md) first reports the held-out consequences
of these choices. Run
commands from the repository root in the baseline environment used by that guide. Every
output directory below must be new and outside the repository.

## 1. Freeze choices and thresholds

If the internal guide already produced `/private/internal`, reuse that directory
and continue to step 2. Do not run preparation again into an existing directory.

```bash
python scripts/prepare_selection.py \
  --runs /private/main-matrix/runs.json \
  --validation /private/adaptation/validation \
  --output /private/internal
```

`prepare_run.py matrix` generates `runs.json`. The `--validation` directory is
`<adaptation-work>/validation`, created by the adaptation configure command; it
adds the 33 completed order/DINO trajectories. Together these inputs cover the
30 declared selection problems. Omit `--validation` for a baseline-only run.

The command verifies each prediction against its protocol and development
manifest, computes candidate metrics, and writes `candidate_scores.csv`,
`selection.json`, `catalog.json` and `thresholds.json`. It reads no test
predictions. Use the generated catalog; checkpoint paths and hashes need not be
entered by hand. An infeasible constrained choice remains `NO_FEASIBLE`, with no
replacement model. Only emitted A/C pairs proceed to external comparison.
All 30 internal problems are retained in the decision record. By default, the
external catalog includes the available Pool 14, Pool 20, MAS-family and
DINO-initialization comparisons reported in the paper. It does not add external
order or other-family experiments. Repeat `--external-condition "name"` to
explicitly choose another subset.

For the source-balanced AP sensitivity analysis, repeat preparation with
`--averaged-criterion max_source_balanced_AP` and a separate output directory,
then use that directory's catalog, selections and thresholds for inference and
export. The exported `A` arm then means the source-balanced choice; the ordinary
mAP comparison remains in its original directory.

## 2. Prepare the external cohorts

Obtain the official datasets listed in [data preparation](data.md). For CXR,
`--root` contains the `test/` image tree and `test_labels.csv`; `--labels` is the
separate official Study-level `groundtruth.csv`.

```bash
python scripts/prepare_external.py cxr \
  --root /private/datasets/CheXpert \
  --labels /private/datasets/chexpert-test-set-labels/groundtruth.csv \
  --image-labels /private/datasets/CheXpert/test_labels.csv \
  --output /private/external_cxr

python scripts/prepare_external.py ct \
  --root /private/datasets/RAD-ChestCT/raw \
  --record /private/datasets/RAD-ChestCT/radchestct_record.json \
  --output /private/external_ct
```

The RAD record is the official JSON for Zenodo record **6406114**, including file
sizes and checksums. Its raw directory contains the seven released CSV files and
3,630 NPZ volumes. No historical server inventory, queue or author prediction
file is required.

CXR preparation checks Study/image labels and all 668 images, then retains the
518 frontal images in 500 studies. RAD verifies the official MD5 checksums,
NPZ schema, geometry and patient/scan crosswalks across the release tables.
Undefined processing or identity failures stop preparation. Advisory QC flags
are retained without deleting scans. Patients with all labels masked remain in
the cohort.

Each directory receives private caches and `cohort.json`. CXR uses the original
224² uint8 letterbox transform and normalization `(x / 255 - .5) / .25`. RAD uses
the release's IPL-to-SAR reversal followed by the original 112³ int16 body crop
and resize; inference casts to float32 without further intensity scaling. Its
upstream HU clipping and 0.8 mm interpolation are already part of the release.

## 3. Infer the frozen catalog

Choose the appropriate device; the example uses one CUDA device.

```bash
python scripts/evaluate_external.py infer \
  --catalog /private/internal/catalog.json \
  --cohort /private/external_cxr/cohort.json \
  --output /private/cxr_inference --device cuda:0

python scripts/evaluate_external.py infer \
  --catalog /private/internal/catalog.json \
  --cohort /private/external_ct/cohort.json \
  --output /private/ct_inference --device cuda:0
```

Inference checks checkpoint, runtime, preprocessing and cache identities. It
uses FP32 evaluation with one sigmoid application. CXR probabilities are reduced
by a per-finding maximum over the frontal images of each Study; CT retains one
row per scan. Each output contains stage predictions and `index.json`.

## 4. Export and analyze paired results

```bash
python scripts/evaluate_external.py export \
  --cxr /private/cxr_inference/index.json \
  --ct /private/ct_inference/index.json \
  --selection /private/internal/selection.json \
  --thresholds /private/internal/thresholds.json \
  --output /private/paired

python experiments/retention_analysis/analyze.py \
  --config /private/paired/analysis.json \
  --output /private/statistics
```

Export uses the internally fitted sensitivity-90 thresholds by default; use
`--criterion youden` with a separate output directory for that recorded
alternative. Supplying both sources enables the four-cell analysis. A
single-source analysis accepts only `--cxr` or only `--ct`.

The generated `analysis.json` includes fixed F and updated U policies, with the
same initial decisions and patient draws. `paired_metrics.csv` reports A/C
comparisons under each policy; `policy_metrics.csv` gives their paired U−F
change, and `policy_arm_metrics.csv` gives each model's U−F change. The default
uses 10,000 patient-cluster draws. See the [metric definitions](../experiments/retention_analysis/README.md)
for units, denominators and undefined outcomes.

Synthetic checks require explicit `--cohort-profile synthetic` during
preparation, inference and export. That mode is for invented test fixtures, not
for reporting a paper-cohort reproduction. The full real-data/GPU workflow has
not been rerun for this repository revision.
