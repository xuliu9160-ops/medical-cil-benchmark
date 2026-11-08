# Initialization and model weights

## Public pretraining

The adapter/prompt experiments start from **DINO v1 ViT-B/16**, followed by project-specific medical encoder adaptation. Use the original DINO weights, not DINOv2 or an ImageNet classifier checkpoint.

- [Official DINO repository and pretrained-model table](https://github.com/facebookresearch/dino#pretrained-models)
- [ViT-B/16 backbone download](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth)

The checkpoint used by this project's configuration is 343,242,485 bytes, with SHA256:

```text
bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e
```

Set its location through the `--weights` argument to the adaptation workspace configuration tool. The [experiment README](../experiments/adaptation_and_robustness/README.md) explains the tokenizer mapping and initialization sequence.

## Project-specific shared initialization

The [seed2027 initialization release](https://github.com/xuliu9160-ops/medical-cil-benchmark/releases/tag/init-seed2027-v1) provides three completed encoders that avoid repeating the shared medical adaptation step. Release assets follow the repository's access permissions; access is controlled by the repository visibility.

| Asset | Coverage | Download |
| --- | --- | --- |
| Ordinary-protocol shared encoder, seed2027 | `ordinary3` and `ordinary4` | [355,315,947 bytes](https://github.com/xuliu9160-ops/medical-cil-benchmark/releases/download/init-seed2027-v1/ordinary3_ordinary4_s2027_public_encoder.pt) |
| Exposure-protocol shared encoder, seed2027 | `exposure4` | [355,314,283 bytes](https://github.com/xuliu9160-ops/medical-cil-benchmark/releases/download/init-seed2027-v1/exposure4_s2027_public_encoder.pt) |
| Shared-five-class encoder, seed2027 | `shared5` | [355,313,963 bytes](https://github.com/xuliu9160-ops/medical-cil-benchmark/releases/download/init-seed2027-v1/shared5_s2027_public_encoder.pt) |
| README, index, SHA256SUMS, CPU binder and server check record | All three assets | [Metadata ZIP](https://github.com/xuliu9160-ops/medical-cil-benchmark/releases/download/init-seed2027-v1/public_encoder_seed2027_metadata.zip) |

This release covers **seed2027 shared initialization only**, before each method's own T0 training. It does not contain final classification models, resumable training states, or initializations for every seed. The encoder tensors are unchanged from the completed experiments; the exported wrappers omit classification heads, optimizer and method states, and patient records.

Download all four attachments into one directory, then unzip the metadata there. The directory should contain the three `.pt` files alongside `README.md`, `index.json`, `SHA256SUMS`, `CHECKS.json`, and `bind_public_encoders.py`. Verify the three weights with `sha256sum -c SHA256SUMS` (macOS: `shasum -a 256 -c SHA256SUMS`). The metadata ZIP SHA256 is:

```text
439de160e3dff1e5031e16bd872f687cb03967c300e8071d70dcdf029e2b0408
```

Follow the attachment README using the training environment described in the [experiment README](../experiments/adaptation_and_robustness/README.md). Its `CODE` placeholder means this exact package directory:

```bash
export CODE=/absolute/path/medical-cil-benchmark/experiments/adaptation_and_robustness
export ATT=/absolute/path/public_encoder_seed2027
export RUN=/absolute/path/a_NEW_seed2027_run

# First run configure.py and rebuild_splits.py as specified in the attachment README.
# Bind before freezing the new runtime:
CUDA_VISIBLE_DEVICES='' python "$ATT/bind_public_encoders.py" \
  --work "$RUN" --code-root "$CODE"
python "$CODE/tools/freeze.py" --work "$RUN" --family new_methods --family p2l
CUDA_VISIBLE_DEVICES='' python "$ATT/bind_public_encoders.py" \
  --work "$RUN" --verify-bound
```

After binding, skip the seed2027 common `*_preadapt` jobs and the validation `D_s2027_T0` job used solely to create the ordinary common encoder. Continue with **method-specific T0 training**, the ordinary4-before-ordinary3 dependency, and the existing FT/MAS branching and Omega estimation rules. Use the final author-aligned `p2l/` implementation. Keep attachment paths stable after binding; use a new runtime directory if they change. Do not use these initialization wrappers as complete classification or training-resume checkpoints.

The server checked CPU loading, exact encoder equality, both runtime bindings, freezing, and refusal to modify frozen runtimes. At repository integration, file hashes, tensor byte hashes and the relevant interface-source hashes were independently checked; no training, GPU evaluation or full clean-environment reproduction was performed.

Without these assets, follow the existing README to generate the corresponding initializations from authorized data. `tools/bind_encoder.py` binds the ordinary-protocol encoder; exposure/shared5 use generated-asset records. Retain the expected checkpoint format and configuration metadata rather than replacing them with an arbitrary bare state dictionary.

## Baselines and final trained models

The original baseline comparisons start from scratch and do not need external pretrained weights. Final trained checkpoints would make evaluation more convenient but are not currently part of this release. Some methods require more than a model tensor dictionary to resume continual training, so an inference-only checkpoint must not be advertised as a complete training-resume state.

Project checkpoints are distributed as Release assets, separately from the Git source tree. They do not replace the data and split preparation described in [data preparation](data.md), including verified reconstruction of the frozen input manifests.
