# Nine-stage extension

This package accompanies the paper's nine-stage appendix: 18 findings, two new findings per stage, six configurations, and training seed **2027**. It includes the actual N9 model, loss, training, evaluation and statistics implementations, frozen configurations, protocol/mapping files, and the transformation from the original four-stage manifests. `results/summary.csv` and `results/paired_intervals.csv` provide the complete aggregate results.

## Protocol

- Original class order; cumulative head sizes 2/4/6/8/10/12/14/16/18. The exact order and source masks are in `templates/protocols/protocol.json` and `mapping.json`.
- Original training pools T0/T1/T2/T3 are reused by 3/2/2/2 consecutive stages. These are **not nine disjoint patient pools**. Dev is the included four-pool union, deduplicated by native image identity; the evaluation population stays fixed across stages.
- Supervision covers newly introduced findings only. At T1/T2/T4/T6/T8, CXR has no new-class supervised target. CXR inputs remain in the forward path and method-specific MAS estimation/LwF distillation; the CT supervised-loss weight stays 0.5. Unknown/unavailable labels stay masked.
- Ten epochs per stage; 9,050 updates at each of T0–T2 and 6,040 at each of T3–T8: **63,390 logical updates per trajectory**. FT, MAS (λ=0.25/1/4), and LwF (λ=1, temperature=2) share a trained two-class T0; SI (c=1000, damping=0.1) trains its own T0 to retain its path state. Shared computation gives 344,140 actual training updates for the complete six-configuration experiment.
- Initialization is **scratch**, not DINO or the additional-method shared encoders. Model, head and data-order seeds are 2027. `prepare.py` generates the two-class initial state, so no downloaded initialization checkpoint is required.
- Final mAP is disease-balanced AP. First-learning AP averages each finding's AP at its introduction over legal sources and then over the 18 findings. Average forgetting uses the best prior AP for old classes. The signed worst-cell AUROC loss is the maximum over CM/PE × CXR/CT, using T0→T8 for CM and T5→T8 for PE.
- All six complete dev trajectories are sealed before test. The exploratory dev summaries select maximum mAP and minimum worst-cell loss; this is not the main paper's constrained-selection experiment and is not added to its 30/26 selection counts. The three specified comparisons use 10,000 paired patient-cluster bootstrap draws, with the maximum recomputed in each draw. These intervals do not measure training-seed variability.

## Inputs and environment

Use Python 3.11 and the environment in [adaptation and robustness](../adaptation_and_robustness/README.md#环境和路径), with the pinned packages in `requirements.txt`. Keep this runtime's `remcil` separate from other experiment versions. No images, patient manifests, predictions, caches or checkpoints are distributed here.

Prepare the **19 original frozen v0.2.0 manifests** under:

```text
licensed_inputs/benchmark_v0.2.0/manifests/*.parquet
```

Their filenames and required SHA256 values are in `templates/source_protocol.json` (`data_binding.manifest_sha256`). These are the same authorized original manifests used elsewhere in the benchmark, including the expert-test manifest which is copied for protocol binding but not evaluated in the N9 primary analysis. See [data links](../../docs/datasets.md) and [baseline split reconstruction](../baselines/README.md#2-数据原划分和预处理). A newly serialized or newly randomized split must not be presented as byte-identical to the frozen inputs. Raw image downloads alone do not satisfy these historical input requirements.

The bound-pixel cache must retain the original relative layout, including `releases/benchmark_v0.1.1`. Path-prefix mappings relocate original cache references without changing manifest labels, order, exclusions or membership. The existing documented CT data exceptions remain unchanged.

## Prepare and run

From this directory, select a **new** workspace outside the repository:

```bash
export RUN=/absolute/path/nine_stage_run
python tools/configure.py --work "$RUN" \
  --inputs /absolute/path/licensed_inputs \
  --cache /absolute/path/md-mcil-cache \
  --mimic /absolute/path/mimic_cxr_jpg_2.1.0 \
  --ctrate /absolute/path/ctrate_media

# CPU: reconstruct manifests, check masks/cache inputs, create scratch initialization.
python "$RUN/scripts/prepare.py"
# CPU: replay metadata-only loader orders for all 90 epochs.
python "$RUN/scripts/audit_order.py"
# Bind this local source/configuration/data instance before training.
python "$RUN/scripts/freeze.py"
```

The derived manifests are regenerated from the parent pools; the local protocol binds their actual hashes. Preparation checks full frozen input checksums, unchanged labels and identities, legal masks, counts and loader sizes. It needs the authorized metadata and cache, and reads a sample of the cache. The local freeze records CPU preparation only, **not historical GPU qualification**. Do not edit or re-freeze an active runtime; choose an available GPU before the following explicit training commands.

```bash
# One visible GPU; the shared owner trains only T0.
CUDA_VISIBLE_DEVICES=0 python "$RUN/scripts/worker.py" train N9_shared_T0_s2027 T0
for method in FT MAS025 MAS1 MAS4 SI1000 LwF1; do
  for stage in 0 1 2 3 4 5 6 7 8; do
    CUDA_VISIBLE_DEVICES=0 python "$RUN/scripts/worker.py" train "N9_${method}_s2027" "T${stage}"
  done
done

python "$RUN/scripts/analysis.py" seal
for method in FT MAS025 MAS1 MAS4 SI1000 LwF1; do
  for stage in 0 1 2 3 4 5 6 7 8; do
    CUDA_VISIBLE_DEVICES=0 python "$RUN/scripts/worker.py" test "N9_${method}_s2027" "T${stage}"
  done
done
python "$RUN/scripts/analysis.py" bootstrap
```

Outputs are written beneath `$RUN/outputs`, including each stage's metrics and local predictions, dev selection, full endpoint/first-learning tables, and the three paired comparisons. Repeating a completed stage skips it; incomplete epochs use the saved recovery state. Keep the same frozen runtime when resuming. No queue/controller is installed.

## Export scope

The 78 runtime source files are unchanged from the completed N9 experiment (identities in `source_identity.json`). Migration changes only parameterize paths, reuse the frozen configurations instead of reading historical directories, and replace machine-specific admission dependencies with local preparation/freeze. The model, optimization, source weighting, T0 sharing, dev/test seal and bootstrap computations are retained. New hardware/library combinations may change floating-point results; a fresh run is not claimed to reproduce historical checkpoint bytes.

Release checks cover source identities, syntax, protocol/configuration consistency, portable workspace creation and table consistency. No training or full end-to-end reproduction was performed for this repository update. Existing project and dataset terms apply; no new blanket license is assigned.
