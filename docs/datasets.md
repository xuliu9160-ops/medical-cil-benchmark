# Datasets

Download each dataset from its official provider and keep it outside this repository. The repository contains preprocessing code, protocol definitions and split recipes rather than dataset copies.

| Dataset | Download / access | Version or subset used |
| --- | --- | --- |
| MIMIC-CXR-JPG | [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) | 2.1.0; retain the 2.0.0 metadata/split/CheXpert-label files and 2.1.0 expert test labels |
| CT-RATE | [Dataset repository](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) · [Pinned revision](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/deeca4d89e9f978d4d1bccd88a55071ddbb146bb) | `deeca4d89e9f978d4d1bccd88a55071ddbb146bb` |
| CheXpert | [Stanford dataset page](https://stanfordmlgroup.github.io/competitions/chexpert/) | Validation and independent test are evaluated separately |
| CheXpert independent test images | [Official CheXlocalize download instructions](https://github.com/rajpurkarlab/cheXlocalize#download-data) | The release includes `CheXpert/test/`; this benchmark uses the frozen frontal-image selection |
| CheXpert independent test labels | [Official test-label repository](https://github.com/rajpurkarlab/cheXpert-test-set-labels) | `groundtruth.csv` |
| RAD-ChestCT | [Zenodo record 6406114](https://zenodo.org/records/6406114) | 3,630 released scans; original `.npz` volumes and accompanying CSV files |

Follow each provider's access procedure and data-use terms. MIMIC-CXR-JPG has credentialed access, CT-RATE requires acceptance of its access conditions, and RAD-ChestCT uses a restricted Zenodo release. The CheXlocalize link is included because the independent CheXpert test images are a separate download from the main dataset.

RAD evaluation in this project uses the 3,630-scan released subset across its official splits as an external cohort. It is not described as 3,630 official test scans. CheXpert independent test evaluation uses 518 frontal images from 500 studies; the exact filtering and aggregation follow the packaged evaluation code.

## Connect downloaded data to the code

- [Baseline preparation instructions](../experiments/baselines/README.md) describe raw layouts, CT revision, label mapping, preprocessing, missing-image handling and external evaluation inputs. Configure these locations in a local copy of `paths.example.json`.
- [Adaptation/robustness instructions](../experiments/adaptation_and_robustness/README.md) describe the `configure.py` arguments and cache-prefix mappings.

Do not add downloaded data, private manifests, pixel caches or per-patient predictions to Git.

## Reproduce the experiment splits

Dataset acquisition and experiment split reconstruction are separate steps. Preserve the packaged class orders, stage definitions, masks and original exclusions.

- [Baseline split recipes](../experiments/baselines/splits/index.json) restore frozen membership and row order from authorized candidate metadata/manifests. Their required fields and generation scripts are documented in the baseline README.
- Adaptation/robustness uses **34 original frozen input manifests** from benchmark v0.1.1/v0.2.0, listed in [input_requirements.json](../experiments/adaptation_and_robustness/splits/input_requirements.json), then applies its packaged transformations.
- The latter input check uses file-byte hashes. Rewriting Parquet files may change those hashes even when table content is unchanged. A reconstruction from the baseline tools is not automatically interchangeable with the original manifest bytes.

Downloading the raw images or supplying initialization weights does not remove these historical input requirements. Do not substitute a new random split or disable identity checks to claim the original experiment. The detailed READMEs document the available reconstruction paths and their remaining limitations.
