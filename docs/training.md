# Training and evaluation

Use Linux, Python 3.12, a CUDA GPU and the [baseline dependencies](../experiments/baselines/requirements.txt). The original package lock is retained under `experiments/baselines/templates/MD-MCIL/environment/`. Create the workspace below, then follow [data preparation](data.md) before collecting T0. Training requires its `PREPARED` receipt, verified pixel caches, and locally rebound protocol. A metadata-only reconstruction is insufficient.

The public aggregate checks in [results](../results/README.md) require no training. Commands below create **new local runs**. They preserve the selected historical implementation and fixed budget; new numerical results need not be bit-identical to the authors' hardware.

## 1. Create a workspace

Run from the repository root. Fill every placeholder in a private copy of [paths.example.json](../experiments/baselines/paths.example.json), then:

```bash
python experiments/baselines/tools/materialize.py \
  --config /private/paths.json --output /private/baseline-work
```

The workspace contains the exact version of `remcil` used by each experiment. Do not combine their import paths. Published evaluation plans are retained under `historical_snapshots/`, outside new execution state.

## 2. Collect and bind shared T0

This example uses the four-stage protocol and seed 2028. Replace paths and GPU UUID; use the same verified data for capture and continuation.

```bash
python scripts/prepare_run.py capture \
  --workspace /private/baseline-work --seed 2028 --family four \
  --protocol /private/data/benchmark_v0.2.0/protocol.json \
  --data-receipt /private/data/preparation.json \
  --manifests /private/data/benchmark_v0.2.0/manifests \
  --cache /private/data/cache --gpu 0 --gpu-uuid GPU-YOUR-DEVICE \
  --output /private/runs/t0-s2028

python scripts/prepare_run.py snapshot-code \
  --workspace /private/baseline-work \
  --code /private/baseline-work/MD-MCIL/code/new-baselines-snapshot-20260919-r1
```

`capture` only prepares files and prints the freeze/training commands. Run those commands in the configured training environment. The original Collector records real online SI path state and ER/DER++ memory/logits during T0; a bare model checkpoint cannot substitute for these states. The first completed local T0 establishes a new tensor identity, which subsequent runs must match. Seeds 2028/2029 use their original collection recipes; seed 2027 applies the same seed-allocation rule to a new collection, instead of requiring the authors' earlier checkpoint.

`snapshot-code` commits **only the catalogued scientific source files** in the specified materialized code directory. It verifies their source version, excludes all other workspace files and refuses changes to an existing snapshot. It never stages data or commits the whole workspace. Repeat it for a different selected code directory before that implementation's first run.

After T0 has really completed:

```bash
python scripts/prepare_run.py bind \
  --workspace /private/baseline-work --job /private/runs/t0-s2028/job.json \
  --checkpoint /private/runs/t0-s2028/runs/t0-s2028/checkpoints/complete_T0.pt \
  --output /private/runs/t0-s2028/identity.json
```

`bind` reads a trusted locally generated PyTorch checkpoint on CPU. It verifies model and method-state digests, complete fixed-budget T0, optimizer/scheduler/RNG, manifest identities and true SI path steps. It does not generate missing training state. Preparation and binding never start training.

## 3. Continue methods and strengths

Choose an original job basename from [METHOD_CONFIG_MAP.json](../experiments/baselines/METHOD_CONFIG_MAP.json). For MAS seed 2028:

```bash
python scripts/prepare_run.py method \
  --workspace /private/baseline-work --template isbi_four_U_mas_all_s2028 \
  --t0-identity /private/runs/t0-s2028/identity.json \
  --protocol /private/data/benchmark_v0.2.0/protocol.json \
  --data-receipt /private/data/preparation.json \
  --manifests /private/data/benchmark_v0.2.0/manifests \
  --cache /private/data/cache --gpu 0 --gpu-uuid GPU-YOUR-DEVICE \
  --output /private/runs/mas-s2028

python scripts/prepare_run.py snapshot-code \
  --workspace /private/baseline-work \
  --code /private/baseline-work/MD-MCIL/code/four-stage
```

Run the printed commands. The job retains its original native-T0 or collected-state strategy and must match the local shared T0 before T1. MAS/LwF remain full comparison methods. Method-specific complete-state jobs require an identity bound from that method's completed T0; the tool rejects a Collector checkpoint for those jobs. Bind a method's `complete_T0.pt` with its own `job.json`, as above.

For the EWC/SI/LwF low/high-strength candidates, use `strength` with the same data/device arguments, `--name ewc_low_s2028` (or another original matrix name), and `--t0-identity` pointing to the completed **same-method, same-seed** T0. Its code snapshot is `midl_validation_round2/20261006T142459Z/code/formal` for seeds 2028/2029, or `midl_validation/20261005T012001Z/code/formal` for 2027. The printed runner inherits 9,050 updates and performs 18,120 new updates. Test evaluation stays disabled during strength selection. Local preparation records input verification; it does not fabricate the historical GPU acceptance logs.

The wrapper covers unified CIL jobs and these strength candidates. Joint, separate-source references, [pretrained methods and robustness](../experiments/adaptation_and_robustness/README.md), and the [nine-stage appendix](../experiments/nine_stage/README.md) retain their dedicated runtimes. Earlier run catalogs are provenance, not completion records for a new run.

## 4. Evaluate and analyze

The selected `remcil` version provides the internal evaluator:

```bash
PYTHONPATH=/private/baseline-work/MD-MCIL/code/four-stage/src \
  python -m remcil.cli.evaluate --plan /private/runs/mas-s2028/plan.json \
  --run-directory /private/runs/mas-s2028/runs/mas-s2028 \
  --output-directory /private/results/mas-dev --split dev
```

Freeze development-only choices before test readout. Use the [selection and paired analysis tools](../experiments/retention_analysis/README.md) for saved aligned predictions, including separate first/final thresholds and paired fixed/updated policies.

**Remaining adaptation work:** the historical CheXpert/RAD inference scripts still require cohort exports, model slots, preprocessing acceptance and input catalogs in their original contracts. Moving old frozen plans out of a fresh workspace removes a startup conflict; it does not make that full inference chain portable. Shared-T0 reuse across different protocols also requires verified cross-protocol T0 semantics; the new wrapper deliberately rejects differing T0 manifest hashes. Missing seed-2027 historical-native jobs and Joint/separate-source orchestration are not synthesized by this wrapper. These paths are preserved for further adaptation, and are not advertised as a completed clean-environment reproduction.

Checks run for this release cover source restoration, fresh configuration creation, protocol/hash rejection, T0 identity gates and lock creation with synthetic CPU fixtures. No licensed-data preprocessing, binding with trained checkpoints, GPU training or external inference was rerun for this repository revision.
