# Nine-stage extension

The appendix experiment introduces two of the 18 findings at each stage, uses
scratch initialization and seed2027, and compares FT, MAS (λ=.25/1/4), SI (c=1000)
and LwF (λ=1, temperature=2). Complete aggregate results are in
[summary.csv](results/summary.csv) and [paired_intervals.csv](results/paired_intervals.csv).

## Protocol

The original T0/T1/T2/T3 training pools are reused by 3/2/2/2 consecutive stages;
these are not nine disjoint patient pools. Development uses their deduplicated
union. Supervision covers newly introduced findings only; CXR remains in the
forward and method-state paths when it has no newly supervised class. The CT
supervised-loss weight remains 0.5.

FT, MAS and LwF share a trained two-class T0. SI trains its own T0 to retain the
actual path state. Each trajectory has 63,390 logical updates; sharing gives
344,140 actual updates across the six configurations. After the configuration
step below, full class order, masks, losses and budgets are in
`$RUN/protocols/protocol.json` and `$RUN/configs/`. Configuration restores these
files from the package templates and [shared sources](../runtime/README.md).

These six trajectories and exploratory dev choices are separate from the main
paper's 30 constrained-selection problems. The three specified paired comparisons
use 10,000 patient-cluster bootstrap draws, not training-seed intervals.

## Prepare

Use Python 3.11 and `requirements.txt`. Obtain the authorized data and rebuild the
19 v0.2.0 parent manifests using [data preparation](../../docs/data.md). Keep the
cache layout and documented source-data exceptions. Run from this package:

```bash
export REPO=/absolute/path/medical-cil-benchmark
export RUN=/absolute/path/nine_stage_run
python tools/configure.py --work "$RUN" \
  --inputs /absolute/path/licensed_inputs --cache /absolute/path/pixel_cache \
  --mimic /absolute/path/mimic_cxr_jpg_2.1.0 --ctrate /absolute/path/ctrate_media

# For locally reconstructed, semantically verified inputs:
python "$RUN/scripts/prepare.py" --input-mode reconstructed \
  --baseline-recipes "$REPO/experiments/baselines/splits"
python "$RUN/scripts/audit_order.py"
python "$RUN/scripts/freeze.py"
```

For original byte-identical manifests, omit the two reconstruction arguments.
Preparation checks input identity, masks, counts and loader sizes, binds actual
local hashes and creates the scratch initialization. It requires the training
environment and cache; it does not train. `RUN` must be a new directory.

## Train and evaluate

```bash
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

All dev trajectories are sealed before test. Outputs remain beneath `RUN/outputs`.
Resume with the same frozen runtime; completed stages are skipped.

[Shared runtime storage](../runtime/README.md) preserves the original model source
bytes and version boundary. New hardware can change numerical results. The
repository cleanup checked preparation and CPU logic, not a new full GPU run;
see [reproduction scope](../../docs/reproducibility.md).
