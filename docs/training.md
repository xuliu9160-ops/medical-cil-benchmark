# Training and evaluation

Use Linux, a CUDA GPU and the [baseline dependencies](../experiments/baselines/requirements.txt). Materialize the runtime first, complete [data preparation](data.md), then generate the matrix below. Training requires the data's `PREPARED` receipt, pixel caches and locally rebound protocol. Keep data and runtime outputs outside this repository.

From the repository root, create an environment and install CUDA PyTorch before
the remaining dependencies. The command below selects a CUDA 12.8
build from [PyTorch's official index](https://pytorch.org/get-started/previous-versions/#v2110):

```bash
python3.11 -m venv "$HOME/.venvs/medical-cil-baseline"
source "$HOME/.venvs/medical-cil-baseline/bin/activate"
python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiments/baselines/requirements.txt
```

Keep the separately pinned [adaptation environment](../experiments/adaptation_and_robustness/README.md#prepare)
for order/DINO and pretrained comparisons.

## Main three-seed matrix

Fill every placeholder in a private copy of [paths.example.json](../experiments/baselines/paths.example.json), then prepare the workspace and task graph:

```bash
python experiments/baselines/tools/materialize.py \
  --config /private/paths.json --output /private/baseline-work

python scripts/prepare_run.py matrix \
  --workspace /private/baseline-work \
  --protocol /private/data/benchmark_v0.2.0/protocol.json \
  --data-receipt /private/data/preparation.json \
  --manifests /private/data/benchmark_v0.2.0/manifests \
  --cache /private/data/cache --gpu 0 --gpu-uuid GPU-YOUR-DEVICE \
  --output /private/main-matrix
```

This writes `/private/main-matrix/runs.json`: all 60 Pool-20 candidate/seed runs, the Pool-14 subset, the four method-family conditions, and 64 ordered tasks including T0 producers. No training starts during preparation. The same file is the input index for development selection; actual run IDs, plans, code paths and prediction directories are included.

The following explicitly executes the complete GPU training matrix, one task at a time:

```bash
python - <<'PY'
import json, subprocess, sys
matrix = '/private/main-matrix/runs.json'
for task in json.load(open(matrix))['tasks']:
    subprocess.run([sys.executable, 'scripts/prepare_run.py', 'execute-task',
                    '--matrix', matrix, '--task', task['id'], '--phase', 'all'], check=True)
PY
```

A task runs preparation, code snapshot, input freeze, training and T0 binding. For a partial run, invoke `execute-task` with a task ID and one of `--phase prepare`, `freeze`, `train`, or `bind`; the default is preparation only. Missing or modified prerequisite identities stop execution. Existing outputs are not overwritten. The underlying runtimes support explicit checkpoint resume; do not restart a completed task under the same identity.

`snapshot-code` commits only catalogued scientific source files inside each materialized code directory. It verifies their version, ignores unrelated private files and rejects changed snapshots. Each experiment imports its own restored `remcil` version.

## Initialization and scientific checks

The matrix preserves original native-T0 and collected-state strategies. Missing seed-2027 job wrappers are reconstructed from that run's original `resolved_config.json`, including method hyperparameters; they are not inferred from a later seed. The separate native EWC T0 producer supplies its genuine completed method state. MAS strength variants inherit complete MAS state, while EWC/SI/LwF low/high candidates inherit their own same-method, same-seed T0. The latter perform 18,120 new updates and keep test readout disabled during development selection.

The Collector records true online SI paths and ER/DER++ memory/logits. `bind` checks the completed update budget, model/state digests, optimizer/scheduler/RNG, protocol identities and SI path steps. A bare model or final-stage buffer cannot replace missing training state. The first local T0 establishes an identity; dependent runs must match it before later stages. A new local identity is not a claim of bit-identical results on different hardware.

For individual runs, `prepare_run.py capture`, `native`, `method`, `strength`, and `bind` expose the same operations used by the matrix. Their `--help` lists the required data and device arguments.

When T0 is shared between protocols, `method` compares the actual ordered T0 metadata and pixel-cache bytes if Parquet hashes differ. It verifies identities, current labels/masks, exclusions, head-class order, source supervision and training configuration. Future class orders may differ; a changed T0 head or supervision may not. The resulting private receipt is checked again by the runtime. `t0-semantics --source-plan ... --target-plan ... --output ...` performs this check independently; it never disables the original byte-identity checks.

## Joint and separate-source references

These references are excluded from the candidate pools. They use the original Joint and source-only training implementations, with new local manifests, deterministic streams and code/input freezes.

```bash
python scripts/prepare_run.py reference --kind joint --seed 2028 \
  --workspace /private/baseline-work \
  --protocol /private/data/benchmark_v0.2.0/protocol.json \
  --data-receipt /private/data/preparation.json \
  --manifests /private/data/benchmark_v0.2.0/manifests \
  --cache /private/data/cache --gpu 0 --gpu-uuid GPU-YOUR-DEVICE \
  --output /private/references/joint-s2028
```

Run the printed freeze/training commands. Joint retains the union of original stage-encoded supervision, the full head from initialization and the fixed 27,170-update endpoint; no budget extension is selected.

For S-full, use the same command with `--kind sfull --method mas --source native_2d` (or `native_3d`) and a new output directory. `--t0-only` prepares a 9,050-update MAS T0 producer; without it MAS runs the full sequence. Its original `cil_indices` or `JointStream` constructs each source's deterministic exposure sequence. Preparation reads metadata without constructing a large model; actual initial tensors are frozen at the first run and checked on resume.

Bind the completed source-specific MAS T0:

```bash
python scripts/prepare_run.py bind-reference \
  --config /private/references/mas-cxr-s2028/reference.json \
  --checkpoint /private/references/mas-cxr-s2028/runs/mas-cxr-s2028/checkpoints/complete_T0.pt \
  --output /private/references/mas-cxr-s2028/identity.json
```

Prepare the corresponding S-full FT with `--method vanilla --t0-identity <that identity>` and the same source/seed/data arguments. It inherits the completed source-specific T0 and performs 18,120 new updates. S-full Joint uses `--method joint`, initializes independently, and runs the fixed 27,170-update endpoint. Repeat for the required sources and seeds.

## Selection and evaluation

After the matrix finishes, [internal selection and held-out evaluation](internal.md) consumes `runs.json`, freezes development choices and thresholds, evaluates the selected checkpoints on internal test cohorts, and reports the consequences for all declared problems. [External evaluation](external.md) then prepares cohorts and runs the frozen models. [Paired analysis](../experiments/retention_analysis/README.md) compares aligned predictions and fixed/updated threshold policies.

For explicit internal readout, the selected runtime provides:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/private/baseline-work/MD-MCIL/code/four-stage/src \
  python -m remcil.cli.evaluate --plan /private/main-matrix/jobs/mas_s2028/plan.json \
  --run-directory /private/main-matrix/jobs/mas_s2028/runs/mas_s2028 \
  --output-directory /private/results/mas-dev --split dev
```

[Pretrained methods and robustness](../experiments/adaptation_and_robustness/README.md) and the [nine-stage appendix](../experiments/nine_stage/README.md) retain their own protocol-specific runtimes.

Validation covers every main candidate's configuration preparation, actual Parquet/cache semantic checks, original reference union/stream generation on synthetic metadata, tiny checkpoint binding, source snapshots and changed-input rejection. Full licensed-data retraining and GPU/external inference were not performed during this repository revision.
