# Reproduction scope

This repository accompanies the [MIDL 2027 submission](../README.md). It
provides three levels of reproduction, with different inputs and evidence:

| Route | Inputs | Result |
| --- | --- | --- |
| [Numerical replay](../results/README.md) | Included aggregate data | Recomputed choices, decision ledger and checks of reported aggregate relationships |
| [Prediction analysis](../experiments/retention_analysis/README.md) | Aligned predictions and frozen internal thresholds | Retention, operating points and paired patient-cluster intervals |
| [New training and evaluation](training.md) | Authorized datasets, frozen recipes and a configured runtime | New checkpoints, [internal choices and test outcomes](internal.md), and [external predictions](external.md) under the recorded protocol |

Aggregate tables cannot reconstruct patient-level predictions or new bootstrap
samples. Independently trained checkpoints need not have identical bytes or
floating-point results on different hardware.

## What the workflow preserves

Data preparation verifies frozen members, order, labels, masks and exclusions,
then binds the locally generated files. Training captures actual online method
state at T0 and checks its identity before continuation. Development predictions
produce the selection record, model catalog and threshold file before held-out
inference. Internal readout verifies the development lock, evaluates all selected
A/C trajectories, and preserves infeasible decisions in the result ledger.
The external exporter checks these identities and aligns all models
on the same patient population, including patients with all labels masked.

Fixed policy F retains the original internal threshold. Updated policy U changes
only the final threshold, fitted on final-model internal development predictions;
initial predictions and decisions stay fixed. The analysis shares each source's
patient draws across models, stages and policies. No external labels fit a
threshold or select a model.

## Validation performed

Checks cover CPU numerical replay, synthetic official-format metadata, real
Parquet serialization, original preprocessing of synthetic CXR/CT images,
frozen split/mask checks, source restoration, local run preparation, selection,
threshold fitting and paired-statistic semantics. Synthetic external fixtures
also exercise cohort preparation, checkpoint interfaces and inference/export
connections. A small CPU validation run executes real optimizer updates, MAS
consolidation, inherited T0 and development reporting; its actual outputs feed
selection and independent internal and external inference. A separate ordinary
runtime run checks the same internal path. These probes use isolated synthetic
data and explicitly reduced models and budgets; they do not reproduce the
paper's training results.

The complete licensed image collections, full training matrix and full external
GPU inference have not been rerun for this repository revision. Historical
completion records describe the original experiments; they do not establish
completion of a new run.

## Source provenance

The complete repository before the final layout cleanup is preserved in the
[`archive/pre-submission-cleanup-20261108` tag](https://github.com/xuliu9160-ops/medical-cil-benchmark/tree/archive%2Fpre-submission-cleanup-20261108),
including early pilot, delayed-supervision and historical readout experiments.
The original server exports remain in commit
[`44e1179`](https://github.com/xuliu9160-ops/medical-cil-benchmark/tree/44e11795fe853b1e9b7a04970cbb5992bd2799bd).
The default tree retains the paper's main and appendix implementations, frozen
split recipes and versioned results. Obsolete queues, server snapshots and
unrelated experiment wrappers are kept in the archive.

[Shared runtime sources](../experiments/runtime/README.md) store common files and
exact experiment-specific differences once. Repeated configurations and helper
scripts also have one stored copy and a mapping to their original workspace
paths. Materialization restores the files and verifies their checksums before binding local paths. This
consolidation changes no training algorithm. Source indexes and third-party
notices retain the original attribution; this integration assigns no blanket
license to the combined code.
