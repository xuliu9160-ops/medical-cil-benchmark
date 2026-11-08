# Adaptation and robustness

Matched pretrained comparisons: **AdaptFormer, L2P, MULTI_LANE, P2L, FT and MAS**.
This package also provides the class-order and DINO-initialization experiments.
[config_index.json](config_index.json) lists the 135 configurations and their dependencies.

| Runtime | Purpose |
| --- | --- |
| `new_methods/` | Matched references, AdaptFormer, L2P, MULTI_LANE and shared encoder adaptation |
| `p2l/` | Final author-aligned P2L implementation |
| `validation/` | Fixed class orders and DINO initialization |

Shared source files are restored automatically from [runtime](../runtime/README.md).
Auxiliary historical readouts and server snapshots are preserved in the
[`archive/pre-submission-cleanup-20261108` tag](https://github.com/xuliu9160-ops/medical-cil-benchmark/tree/archive%2Fpre-submission-cleanup-20261108).

## Prepare

Use Python 3.11 on Linux with a CUDA-capable device. From this package directory:

```bash
python3.11 -m venv "$HOME/.venvs/medical-cil-adaptation"
source "$HOME/.venvs/medical-cil-adaptation/bin/activate"
python -m pip install -r requirements.txt
```

The requirements include the [official PyTorch CUDA 12.8 wheel index](https://pytorch.org/get-started/previous-versions/#v2110)
for the recorded `torch==2.11.0+cu128` build; default PyPI alone cannot resolve
that CUDA suffix. `requirements-preprocess.txt` adds raw CT preprocessing
and `requirements-plot.txt` adds plotting. Keep this environment separate from
other runtime versions. See [data preparation](../../docs/data.md) and
[initialization weights](../../docs/weights.md).

Run these commands from this package directory. `RUN` must be a new directory.

```bash
export RUN=/absolute/path/adaptation_run
python tools/configure.py --work "$RUN" \
  --data /absolute/path/licensed_inputs --cache /absolute/path/pixel_cache \
  --weights /absolute/path/weights --mimic /absolute/path/mimic_cxr_jpg_2.1.0 \
  --ctrate /absolute/path/ctrate_media

# For the original, byte-identical input manifests:
python tools/rebuild_splits.py --inputs /absolute/path/licensed_inputs --work "$RUN"
```

For locally reconstructed manifests, use the verified reconstruction route in
[data preparation](../../docs/data.md). It preserves frozen membership, order,
labels, masks and exclusions before binding local file hashes. Keep the original
cache layout; configurations relocate paths using explicit prefix mappings.

## Initialize and freeze

The pretrained chain is DINO v1 ViT-B/16 → protocol-matched shared encoder → each
method's own T0 → incremental stages. The scratch baseline group is separate.
Ordinary3 and ordinary4 share an encoder per seed; exposure4 and shared5 use their
own adaptation. Exact architecture, losses, budgets and seeds are in the configs.

Use the [released seed2027 encoders](../../docs/weights.md), or generate the ordinary
encoders from the DINO T0 jobs:

```bash
python tools/freeze.py --work "$RUN" --family validation
for seed in 2027 2028 2029; do
  CUDA_VISIBLE_DEVICES=0 python "$RUN/validation/scripts/worker.py" train "D_s${seed}_T0"
  python tools/bind_encoder.py --work "$RUN" --seed "$seed" \
    --checkpoint "$RUN/validation/outputs/D_s${seed}_T0/checkpoints/complete_T0.pt" --regenerated
done
python tools/freeze.py --work "$RUN" --family new_methods --family p2l
```

`--regenerated` records a new initialization instead of claiming historical tensor
identity. Freeze only a new runtime; resume an active run with its original freeze.

## Train, seal development results, then test

Ordinary4 must precede ordinary3. If released encoders are bound, skip their
corresponding `preadapt` jobs as described on the weights page.

```bash
for seed in 2027 2028 2029; do
  for protocol in ordinary4 ordinary3 exposure4 shared5; do
    if [ "$protocol" = exposure4 ] || [ "$protocol" = shared5 ]; then
      CUDA_VISIBLE_DEVICES=0 python "$RUN/new_methods/scripts/runtime.py" train "${protocol}_s${seed}_preadapt"
    fi
    for method in matched_T0 AdaptFormer64_seqFT L2P MULTI_LANE FT_matched MAS_matched_lambda1; do
      CUDA_VISIBLE_DEVICES=0 python "$RUN/new_methods/scripts/runtime.py" train "${protocol}_s${seed}_${method}"
    done
    CUDA_VISIBLE_DEVICES=0 python "$RUN/p2l/scripts/runtime.py" train "${protocol}_s${seed}_P2L_CA"
    python "$RUN/new_methods/scripts/analysis.py" seal "${protocol}_s${seed}"
    python "$RUN/p2l/scripts/analysis.py" seal "${protocol}_s${seed}"
    for method in AdaptFormer64_seqFT L2P MULTI_LANE FT_matched MAS_matched_lambda1; do
      CUDA_VISIBLE_DEVICES=0 python "$RUN/new_methods/scripts/runtime.py" test "${protocol}_s${seed}_${method}"
    done
    CUDA_VISIBLE_DEVICES=0 python "$RUN/p2l/scripts/runtime.py" test "${protocol}_s${seed}_P2L_CA"
  done
done
```

P2L uses only the `p2l/` entry point; the older branch is disabled.
[Paper-to-code details](notes/p2l_paper_to_code.md) retain the author alignment.
Matched FT/MAS fork their shared method T0; MAS estimates its own Omega afterward.

## Class-order and DINO experiments

For each seed, train the order-specific T0 before its MAS branches. D uses λ=.25/1;
the three fixed scratch orders use λ=.25/.5/1. These are frozen orders, not new draws.
If a `D_s<seed>_T0` job was completed in the encoder-initialization step above,
skip that same T0 invocation below and use its existing frozen output.

```bash
for order in D O_PE_EARLY O_RANDOM1 O_RANDOM2; do
  for seed in 2027 2028 2029; do
    CUDA_VISIBLE_DEVICES=0 python "$RUN/validation/scripts/worker.py" train "${order}_s${seed}_T0"
    lambdas='L0p25 L0p5 L1p0'
    if [ "$order" = D ]; then lambdas='L0p25 L1p0'; fi
    for lam in $lambdas; do
      CUDA_VISIBLE_DEVICES=0 python "$RUN/validation/scripts/worker.py" train "${order}_s${seed}_${lam}"
    done
  done
  python "$RUN/validation/scripts/analyze.py" seal "$order"
  for seed in 2027 2028 2029; do
    for lam in $lambdas; do
      CUDA_VISIBLE_DEVICES=0 python "$RUN/validation/scripts/worker.py" test "${order}_s${seed}_${lam}"
    done
  done
done
```

The portable D_s2027_L1p0 job trains locally instead of reusing the historical
D-MAS trajectory. The [reuse record](notes/validation_historical_reuse.json)
documents this distinction. Development sealing precedes test access.

Each completed validation worker writes `run_manifest.json` and the development
stage reports consumed by `scripts/prepare_selection.py`. Incremental runs retain
their T0 source identity, checkpoint digests and original development report;
inherited T0 updates are recorded separately from newly executed updates. Calling
the same `train` command for an already completed run verifies these records and
fills a missing manifest or inherited T0 report without training or inference.
It requires the original source T0 artifacts and the run's valid freeze.

Configuration/import checks in the training environment:

```bash
CUDA_VISIBLE_DEVICES='' python tools/check.py --work "$RUN"
```

These checks do not establish full GPU reproduction. See the repository's
[validation scope](../../docs/reproducibility.md). Third-party notices are in `third_party/`.
