# Data preparation

Download the data from its providers and keep all images, reconstructed manifests,
caches and patient predictions outside this repository.

| Dataset | Official source | Version / evaluation cohort |
| --- | --- | --- |
| MIMIC-CXR-JPG | [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) | 2.1.0, including the 2.0.0 metadata and CheXpert labels and 2.1.0 expert labels |
| CT-RATE | [Dataset](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) · [pinned revision](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/deeca4d89e9f978d4d1bccd88a55071ddbb146bb) | `deeca4d89e9f978d4d1bccd88a55071ddbb146bb`; fixed-v2 volumes |
| CheXpert | [Stanford](https://stanfordmlgroup.github.io/competitions/chexpert/) | Validation and independent test remain separate |
| CheXpert independent test | [Images](https://github.com/rajpurkarlab/cheXlocalize#download-data) · [labels](https://github.com/rajpurkarlab/cheXpert-test-set-labels) | `CheXpert/test/` and `groundtruth.csv`; 518 frontal images, 500 studies, per-finding maximum over frontal images within each study |
| RAD-ChestCT | [Zenodo](https://zenodo.org/records/6406114) | All 3,630 released scans across the official splits, with original `.npz` volumes and CSV metadata; this is not 3,630 official test scans |

Follow the providers' access terms. The independent CheXpert test images are a
separate download from the main CheXpert dataset.

## Build the internal training data

First [materialize the baseline runtime](training.md). Install its dependencies,
including PyArrow, PyYAML, Pillow, SciPy and nibabel. Define `REPO` as the absolute
path to this clone. The preparation entry point reads:

- MIMIC: `mimic-cxr-2.0.0-metadata.csv.gz`,
  `mimic-cxr-2.0.0-chexpert.csv.gz`, `mimic-cxr-2.1.0-test-set-labeled.csv`,
  `SHA256SUMS.txt`, and the `files/` image tree.
- CT-RATE metadata: `multi_abnormality_labels/train_predicted_labels.csv` and
  `valid_predicted_labels.csv` from the pinned revision.
- CT-RATE image root: `dataset/train_fixed/` and `dataset/valid_fixed/`.

```bash
python "$REPO/scripts/prepare_data.py" \
  --mimic /private/datasets/mimic-cxr-jpg-2.1.0 \
  --ctrate-metadata /private/datasets/CT-RATE \
  --ctrate-images /private/datasets/CT-RATE \
  --runtime /private/baseline-work/MD-MCIL/code/four-stage \
  --cache /private/data/cache \
  --output /private/data
```

The default builds `benchmark_v0.1.1` and `benchmark_v0.2.0`, which supply the
34 inputs used by the adaptation/order/initialization experiments. Use
`--releases` to select other releases listed in
[the frozen index](../experiments/baselines/splits/index.json).

The script matches official identities to frozen member hashes, restores the
original row order, exclusions, stages and masks, and checks the complete ordered
label digest **before reading any pixels**. Thus historical missing-file lists,
old manifests and server cache journals are not inputs to this route. Frozen
excluded rows remain excluded even if their image is now available; missing
included images cause an error. Expert and silver labels are read separately.

Pixels use the materialized original conversion functions: CXR resize then
constant padding to 224 × 224; CT affine orientation, HU floor, label-free body
crop and resize to 112³. Cached arrays retain uint8/int16 storage; runtime
normalization remains in the loaders. Raw MIMIC checksums, local cache bytes,
pipeline identity and computed QC are checked. A QC discrepancy stops preparation
for investigation; it is never repaired by changing the cohort. Verified cache
entries can be reused with a new output directory after an interrupted run.

Outputs include local manifests, protocols bound to their local file hashes and
`preparation.json`. Byte equality with the authors' Parquet files is not claimed.
A new cache has fresh measurements/provenance; historical acquisition journals
are not fabricated. `--metadata-only` checks metadata without conversion and
marks its output `METADATA_ONLY_NOT_TRAINING_READY`; do not train from that output.

## Use the reconstructed manifests

For adaptation/order/initialization, after creating its runtime:

```bash
python "$REPO/experiments/adaptation_and_robustness/tools/rebuild_splits.py" \
  --inputs /private/data \
  --work /private/adaptation \
  --input-mode reconstructed
```

This mode independently rechecks each input against its frozen baseline recipe:
ordered members, target digest, masks, exclusions, stage/QC profiles, schema and
nonempty cache bindings. Only then are the frozen transformations applied and
local protocol hashes updated. The default `--input-mode original` retains the
strict original-file SHA checks.

The [nine-stage extension](../experiments/nine_stage/README.md) uses the same
verification for its 19 baseline inputs:

```bash
python /private/nine_stage/scripts/prepare.py \
  --input-mode reconstructed \
  --baseline-recipes "$REPO/experiments/baselines/splits"
```

For an existing authorized candidate manifest, the lower-level
[rebuild tool](../experiments/baselines/tools/rebuild_split.py) remains available.
It restores one frozen manifest; the candidate must already supply its real
pixel-cache bindings. No entry point creates a new random split.

## Validation scope

Tests exercise official-format synthetic metadata, real Parquet serialization,
strict versus reconstructed input modes, and rejection of changed members,
labels, masks, exclusions and missing cache bindings. The complete licensed image
corpora have not been rebuilt in a clean environment for this repository release.
Continue with the [training matrix](training.md), then
[internal selection and test evaluation](internal.md) and
[external evaluation](external.md). The external guide
uses official CheXpert/RAD files directly and generates its own local cohort
and cache records.
