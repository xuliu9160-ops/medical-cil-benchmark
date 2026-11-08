# Reproduction scope and provenance

The repository accompanies manuscript **v3.4**. Start with the CPU numerical
replay in the [main README](../README.md), then use [data preparation](data.md)
and [training](training.md) for a new experiment.

## What each route establishes

| Route | Inputs | What it checks |
| --- | --- | --- |
| Numerical replay | Included aggregate data | Candidate choices, decision ledger and reported aggregate relationships |
| Prediction analysis | Authorized, aligned predictions and frozen internal thresholds | Retention, operating points and paired patient-cluster intervals |
| New experiment | Licensed data, frozen recipes, runtime environment | New training and inference under the recorded protocol |

Aggregate results cannot reconstruct patient-level predictions or paired
bootstrap samples. A fresh training run does not promise identical checkpoint
bytes or identical floating-point results on different hardware.

## Source organization

The original server exports are preserved in Git commit
[`44e1179`](https://github.com/xuliu9160-ops/medical-cil-benchmark/tree/44e11795fe853b1e9b7a04970cbb5992bd2799bd).
The current tree keeps runnable configurations, split recipes, analysis and
versioned results. Duplicate source trees and 126 obsolete run snapshots have
been removed from the default tree; their originals remain in that commit.
Historical execution logs and completion snapshots are not instructions for a
new run.

Twenty-four `remcil` source trees contained 1,903 files but only 152 distinct
path/content pairs. [Shared runtime sources](../experiments/runtime/README.md)
store the common code and exact version differences once. Preparation restores
each experiment's original files and verifies their checksums before binding
local paths. Source consolidation changes no training algorithm.

The baseline source index and adaptation method notices retain original commits
and third-party attribution. Dataset terms and existing third-party licenses
continue to apply; this integration does not assign a blanket license.

## Validation boundary

The cleanup is checked with CPU numerical replay, synthetic statistical/data
tests, source-identity checks and fresh-workspace preparation. It has not been
validated by a new complete GPU training and external-inference run. Historical
external inference exports retain their recorded input contracts; consult the
training guide before using them with newly generated assets.
