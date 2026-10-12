# Medical CIL Benchmark

Code, experimental configurations, protocol definitions, and split-reconstruction tools for our MIDL study of continual multi-label learning across chest X-ray and chest CT data. The experiments examine overall predictive performance and retention for individual disease–source combinations.

Experiments are organized by purpose: baseline training and evaluation, adaptation methods with robustness experiments, and the nine-stage extension. Each group provides its own configurations, runtime implementations and usage instructions.

## Where to start

| Experiment | Code and instructions |
| --- | --- |
| Download datasets | [Official data links and preparation](docs/datasets.md) |
| Obtain initialization weights | [Weights and initialization](docs/weights.md) |
| Original benchmark methods, including FT, MAS, EWC, SI, LwF and replay baselines; Joint and separate-source references | [Original benchmark README](experiments/baselines/README.md) |
| Original data preprocessing, patient splits, class orders, stage definitions and label masks | [Original data and splits](experiments/baselines/README.md#2-数据原划分和预处理) · [Split index](experiments/baselines/splits/index.json) |
| Internal model selection, retention metrics, CheXpert and RAD-ChestCT external evaluation | [Original benchmark README](experiments/baselines/README.md) |
| AdaptFormer, L2P, MULTI_LANE and final author-aligned P2L, with matched FT/MAS references | [Additional methods README](experiments/adaptation_and_robustness/README.md) · [Configuration index](experiments/adaptation_and_robustness/config_index.json) |
| Class-order and DINO initialization experiments | [Additional methods README](experiments/adaptation_and_robustness/README.md) |
| Nine-stage extension: six configurations, original class order, two findings per stage | [Nine-stage code, protocol and instructions](experiments/nine_stage/README.md) |
| Paired retention and operating-point statistics, expert-label sensitivity, and joint CXR/CT analysis of frozen model choices | [CPU analysis tools](experiments/retention_analysis/README.md) |

The baseline and adaptation-package READMEs are currently in Chinese and include shell commands, configuration names and input layouts.

```text
docs/
  datasets.md                 # Official data sources and preparation notes
  weights.md                  # Public and project-specific initialization weights
experiments/
  baselines/
    README.md                 # Original benchmark and external evaluation
    requirements.txt
    paths.example.json
    METHOD_CONFIG_MAP.json
    templates/                # Source/configuration templates for historical runtimes
    splits/                   # Frozen split recipes and assignment reconstruction
    tools/                    # Materialization and reconstruction entry points
  adaptation_and_robustness/
    README.md                 # Adapter/prompt methods, class orders and DINO
    requirements*.txt
    config_index.json
    templates/                # new_methods, final p2l, validation and supporting code
    splits/                   # Frozen transformations and required-input checksums
    third_party/              # Method sources and existing license notices
    tools/                    # Configuration, reconstruction and initialization tools
  nine_stage/
    README.md                 # Nine-stage protocol, inputs and explicit run commands
    templates/                # Actual runtime, six-method configs and split transformation
    tools/configure.py        # Portable local workspace creation
    results/                  # Aggregate six-configuration results and paired intervals
  retention_analysis/
    README.md                 # Inputs and commands for analysis of saved predictions
    analyze.py                # Paired patient bootstrap and disease/source comparisons
```

## Protocols and comparison groups

The four protocols used for the additional-method comparisons are:

| Protocol | Classes | Classes introduced at each stage |
| --- | ---: | --- |
| `ordinary4` | 18 | 6 / 4 / 4 / 4 |
| `ordinary3` | 18 | 6 / 6 / 6 |
| `exposure4` | 18 | 6 / 4 / 4 / 4, with its own exposure and supervision rules |
| `Shared5` (`shared5` in filenames) | 5 | 2 / 2 / 1 |

Use the packaged protocol files for the exact class order, source-specific supervision and sampling rules. The original benchmark also preserves the configurations and inclusion/exclusion records for its historical protocol variants.

The original benchmark uses scratch initialization. The four additional methods and their matched FT/MAS references use DINO followed by protocol-appropriate shared-encoder adaptation and method-specific T0 training. These are different comparison groups: use the matched references when comparing the additional methods. The additional-method configuration uses 10 epochs per stage and seeds 2027, 2028 and 2029; the individual configuration files remain the authority for each run.

The P2L implementation to use is `adaptation_and_robustness/templates/p2l/`. Its README identifies the author-aligned version and distinguishes it from the earlier unused implementation. The [nine-stage extension](experiments/nine_stage/README.md) uses scratch initialization and seed2027, with two findings introduced at each of nine stages. It is a separate appendix experiment; its reused parent pools and training budget differ from the four-stage setting.

## Data and split preparation

Download data from the providers; the repository does not redistribute datasets.

| Dataset | Official source |
| --- | --- |
| MIMIC-CXR-JPG 2.1.0 | [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) |
| CT-RATE | [Hugging Face](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) |
| CheXpert | [Stanford](https://stanfordmlgroup.github.io/competitions/chexpert/) · [Independent test images](https://github.com/rajpurkarlab/cheXlocalize) · [Test labels](https://github.com/rajpurkarlab/cheXpert-test-set-labels) |
| RAD-ChestCT | [Zenodo](https://zenodo.org/records/6406114) |

[Dataset preparation](docs/datasets.md) describes pinned versions, required metadata and split recipes. Follow the providers' access procedures.

This repository contains code and split recipes. It does not contain medical images, identifiable patient manifests, per-patient predictions, pixel caches or model checkpoints.

- The original package reconstructs the frozen split membership and order from authorized candidate metadata/manifests using hashed member keys. See its README for the required fields, original exclusions and preprocessing inputs.
- The nine-stage package requires the **19 original frozen v0.2.0 manifests**, identified in its source protocol, and reconstructs the longer sequence from their fixed parent pools.
- The additional-method package requires **34 original frozen input manifests** from benchmark v0.1.1/v0.2.0, listed in [input_requirements.json](experiments/adaptation_and_robustness/splits/input_requirements.json). Its recipes then reconstruct the derived protocol manifests.
- Rewriting a Parquet file can change its byte checksum even when its table content is unchanged. Do not assume a baseline split reconstruction will pass the adaptation package's original-input checksum check. Keep the authorized original manifests when available; do not disable the check or substitute a new random split to claim an exact reconstruction.

Keep the original missing-image handling and documented CT data exceptions. Both package READMEs describe these limitations. Raw image downloads alone do not satisfy every historical input requirement.

## Running the code

Run commands from the relevant package directory and follow that package's README. The exports use separate runtime versions; avoid installing all versions of `remcil` into one shared import path.

For the original benchmark:

```bash
cd experiments/baselines
# Install the environment described in README.md.
cp paths.example.json paths.local.json
# Fill in authorized data, cache, Python and device paths in paths.local.json.
python tools/materialize.py --config paths.local.json --output /absolute/path/baseline_run
```

For the additional methods:

```bash
cd experiments/adaptation_and_robustness
# Install the environment described in README.md.
python tools/configure.py \
  --work /absolute/path/adaptation_run \
  --data /absolute/path/licensed_inputs \
  --cache /absolute/path/pixel_cache \
  --weights /absolute/path/weights \
  --mimic /absolute/path/mimic_cxr_jpg_2.1.0 \
  --ctrate /absolute/path/ctrate_media
```

Both commands prepare a **new** runtime directory; they do not train models. Continue with the corresponding README for split reconstruction, preprocessing, initialization, training, dev selection, test evaluation and statistics. Keep runtime directories and local data outside this repository.

The [weights page](docs/weights.md) provides the official DINO download and the [three project-specific seed2027 initializations with their binding tool](https://github.com/xuliu9160-ops/medical-cil-benchmark/releases/tag/init-seed2027-v1). These Release assets follow the repository's access permissions and cover shared initialization, not final models or all seeds. The baseline README explains how to generate method-specific T0 states, and the adaptation README provides shared-encoder generation/binding steps. Historical auxiliary D-B/D-BS scripts are included as reference code and require additional private historical assets, as documented in that package.

## Release checks and scope

Basic checks cover Python syntax, JSON parsing, relative paths and workspace-creation tools with placeholder paths. No training, GPU evaluation or full clean-environment reproduction was performed for this code release.

Configuration files for multiple seeds do not by themselves establish that all corresponding experiments have finished. Use the final scientific result delivery for completion status and reported values.

## Code and data terms

Existing third-party source references and license notices are preserved in each package. No new blanket license is assigned to the combined code by this integration. Dataset access and use remain subject to the respective providers' terms.
