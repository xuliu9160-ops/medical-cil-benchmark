# Baseline experiments

Original scratch-initialized benchmark implementations, frozen splits and configurations for FT, MAS, LwF, EWC, SI, replay methods and the other paper baselines. Joint and separate-source references remain included. The MIDL strength candidates retain their original runtimes and budgets.

Start with the shared guides:

1. [Prepare licensed data and reconstruct the frozen splits](../../docs/data.md).
2. [Prepare a new workspace, shared T0 and training jobs](../../docs/training.md).
3. [Analyze saved predictions and frozen selections](../retention_analysis/README.md).
4. [Recheck the paper's aggregate results](../../results/README.md).

| Resource | Purpose |
| --- | --- |
| [METHOD_CONFIG_MAP.json](METHOD_CONFIG_MAP.json) | Exact original code/configuration mapping; historical run IDs are stable source identifiers. |
| [splits/index.json](splits/index.json) | Frozen membership, order, masks and label fingerprints. |
| [paths.example.json](paths.example.json) | Local authorized data, cache, interpreter and device locations. |
| [requirements.txt](requirements.txt) | Original training environment. |
| `tools/` | Workspace creation, data reconstruction and local run preparation. |
| `templates/` | Protocols, configurations and orchestration sources expanded into a separate workspace. |
| [Shared runtime sources](../runtime/README.md) | Exact experiment-specific `remcil` versions, stored without repeated identical files. |

The main four-stage protocol uses scratch initialization, 10 epochs per stage, seeds 2027/2028/2029 and 9,050/6,040/6,040/6,040 optimizer updates. The model, optimizer, source sampling and each method's hyperparameters are fixed in its original configuration. Reconstructed local inputs receive new identities; old completion, acceptance and queue records are not evidence of a new run.

Historical external evaluation and auxiliary scripts remain reference implementations. Their private input contracts and remaining portability limits are described in [training and evaluation](../../docs/training.md#4-evaluate-and-analyze). No image data, patient predictions, final checkpoints or generated runtime outputs belong in this repository. Preserve existing third-party notices and the providers' dataset terms.
