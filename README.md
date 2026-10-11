# Medical Continual Learning Benchmark

Code, experimental configurations, protocol definitions, and split-reconstruction tools for our MIDL study of continual multi-label learning across chest X-ray and chest CT data. The experiments examine overall predictive performance and retention for individual disease–source combinations.

The repository combines two server code exports dated **2026-10-11**. Each export retains its own runtime versions and instructions so that implementations with the same module names do not overwrite one another.

## Where to start

| Experiment | Code and instructions |
| --- | --- |
| Original benchmark methods, including FT, MAS, EWC, SI, LwF and replay baselines; Joint and separate-source references | [Original benchmark README](experiments/midl_old_server/README.md) |
| Original data preprocessing, patient splits, class orders, stage definitions and label masks | [Original data and splits](experiments/midl_old_server/README.md#2-数据原划分和预处理) · [Split index](experiments/midl_old_server/splits/index.json) |
| Internal model selection, retention metrics, CheXpert and RAD-ChestCT external evaluation | [Original benchmark README](experiments/midl_old_server/README.md) |
| AdaptFormer, L2P, MULTI_LANE and final author-aligned P2L, with matched FT/MAS references | [Additional methods README](experiments/midl_new_server/README.md) · [Configuration index](experiments/midl_new_server/config_index.json) |
| Class-order and DINO initialization experiments | [Additional methods README](experiments/midl_new_server/README.md) |

The detailed package READMEs are currently in Chinese and include shell commands, configuration names and input layouts.

```text
experiments/
  midl_old_server/
    README.md                 # Original benchmark and external evaluation
    requirements.txt
    paths.example.json
    METHOD_CONFIG_MAP.json
    templates/                # Source/configuration templates for historical runtimes
    splits/                   # Frozen split recipes and assignment reconstruction
    tools/                    # Materialization and reconstruction entry points
  midl_new_server/
    README.md                 # Additional methods, class orders and DINO
    requirements*.txt
    config_index.json
    templates/                # new_methods, final p2l, validation and supporting code
    splits/                   # Frozen transformations and required-input checksums
    third_party/              # Method sources and existing license notices
    tools/                    # Configuration, reconstruction and initialization tools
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

The P2L implementation to use is `midl_new_server/templates/p2l/`. Its README identifies the author-aligned version and distinguishes it from the earlier unused implementation. Nine-stage exploration is outside this release.

## Data and split preparation

Obtain MIMIC-CXR-JPG, CT-RATE, CheXpert and RAD-ChestCT through their respective authorized distribution channels. The package READMEs describe the versions, expected layouts, preprocessing and label mappings.

This repository contains code and split recipes. It does not contain medical images, identifiable patient manifests, per-patient predictions, pixel caches or model checkpoints.

- The original package reconstructs the frozen split membership and order from authorized candidate metadata/manifests using hashed member keys. See its README for the required fields, original exclusions and preprocessing inputs.
- The additional-method package requires **34 original frozen input manifests** from benchmark v0.1.1/v0.2.0, listed in [input_requirements.json](experiments/midl_new_server/splits/input_requirements.json). Its recipes then reconstruct the derived protocol manifests.
- Rewriting a Parquet file can change its byte checksum even when its table content is unchanged. Do not assume an old-package reconstruction will pass the new package's original-input checksum check. Keep the authorized original manifests when available; do not disable the check or substitute a new random split to claim an exact reconstruction.

Keep the original missing-image handling and documented CT data exceptions. Both package READMEs describe these limitations. Raw image downloads alone do not satisfy every historical input requirement.

## Running the code

Run commands from the relevant package directory and follow that package's README. The exports use separate runtime versions; avoid installing all versions of `remcil` into one shared import path.

For the original benchmark:

```bash
cd experiments/midl_old_server
# Install the environment described in README.md.
cp paths.example.json paths.local.json
# Fill in authorized data, cache, Python and device paths in paths.local.json.
python tools/materialize.py --config paths.local.json --output /absolute/path/new_old_workspace
```

For the additional methods:

```bash
cd experiments/midl_new_server
# Install the environment described in README.md.
python tools/configure.py \
  --work /absolute/path/new_methods_workspace \
  --data /absolute/path/licensed_inputs \
  --cache /absolute/path/pixel_cache \
  --weights /absolute/path/weights \
  --mimic /absolute/path/mimic_cxr_jpg_2.1.0 \
  --ctrate /absolute/path/ctrate_media
```

Both commands prepare a **new** runtime directory; they do not train models. Continue with the corresponding README for split reconstruction, preprocessing, initialization, training, dev selection, test evaluation and statistics. Keep runtime directories and local data outside this repository.

The original benchmark README explains how to generate method-specific T0 states. The additional-method README provides the DINO weight source and shared-encoder generation/binding steps. Large weights are not bundled. Historical auxiliary D-B/D-BS scripts are included as reference code and require additional private historical assets, as documented in that package.

## Release checks and scope

The server exports report basic syntax, configuration, path and lightweight entry checks. Local integration preserved both exports, checked Python syntax and JSON parsing, and exercised both workspace-creation tools with placeholder paths. It adds this navigation README and repository ignore rules. No training, GPU evaluation or full clean-environment reproduction was performed for this code release.

Configuration files for multiple seeds do not by themselves establish that all corresponding experiments have finished. Use the final scientific result delivery for completion status and reported values.

## Code and data terms

Existing third-party source references and license notices are preserved in each package. No new blanket license is assigned to the combined code by this integration. Dataset access and use remain subject to the respective providers' terms.
