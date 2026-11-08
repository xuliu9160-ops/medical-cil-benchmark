# Baseline experiments

Original scratch-initialized benchmark implementations, frozen splits and configurations for FT, MAS, LwF, EWC, SI, replay methods and the other paper baselines. Joint and separate-source references remain included. The MIDL strength candidates retain their original runtimes and budgets.

Start with the shared guides:

1. [Prepare licensed data and reconstruct the frozen splits](../../docs/data.md).
2. [Prepare a new workspace, shared T0 and training jobs](../../docs/training.md).
3. [Freeze choices and evaluate their test consequences](../../docs/internal.md), then [evaluate externally](../../docs/external.md).
4. [Recheck the paper's aggregate results](../../results/README.md).

| Resource | Purpose |
| --- | --- |
| [METHOD_CONFIG_MAP.json](METHOD_CONFIG_MAP.json) | Exact original code/configuration mapping; historical run IDs are stable source identifiers. |
| [splits/index.json](splits/index.json) | Frozen membership, order, masks and label fingerprints. |
| [paths.example.json](paths.example.json) | Local authorized data, cache, interpreter and device locations. |
| [requirements.txt](requirements.txt) | Original training environment. |
| `tools/` | Workspace creation, data reconstruction and local run preparation. |
| `templates/` | Files specific to one experiment; restored with shared files into a separate workspace. |
| [Shared sources](../runtime/README.md) | Versioned `remcil` code and repeated configurations/scripts, each stored once and restored with checksum checks. |
| `third_party/` | Original third-party license notices. |

The main four-stage protocol uses scratch initialization, 10 epochs per stage, seeds 2027/2028/2029 and 9,050/6,040/6,040/6,040 optimizer updates. The model, optimizer, source sampling and each method's hyperparameters are fixed in its original configuration. Reconstructed local inputs receive new identities; old completion, acceptance and queue records are not evidence of a new run.

The retained protocol families are four-stage, three-stage, source exposure and shared-five-class, with Joint and separate-source references. Dated source paths remain stable so that their original configurations can be traced. They include the MAS strength comparisons, regularizer analyses, resource profiling, and the appendix's 500-draw development-cohort audit. The current training and evaluation commands are in the shared guides above; these original analysis sources additionally document the paper calculations and expect their recorded inputs.

Pre-paper pilots, the unused delayed-supervision protocol, old MAS source-boundary experiments, obsolete server queues, old external-evaluation wrappers and repeated reference notes are available in the [archive tag](https://github.com/xuliu9160-ops/medical-cil-benchmark/tree/archive%2Fpre-submission-cleanup-20261108). The default tree retains the two original external-preprocessing sources used by the current public pipeline and all third-party license notices.

The complete local training, initialization and reference workflows are described in [training and evaluation](../../docs/training.md). Follow [external evaluation](../../docs/external.md) for the frozen-model inference pipeline. No image data, patient predictions, final checkpoints or generated runtime outputs belong in this repository. Preserve existing third-party notices and the providers' dataset terms.
