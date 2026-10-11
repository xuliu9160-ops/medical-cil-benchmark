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

These assets can avoid repeating the medical encoder adaptation step. They are **not yet included or downloadable from this repository**:

| Asset | Intended coverage | Availability |
| --- | --- | --- |
| Ordinary-protocol shared encoder, seed2027 | `ordinary3` and `ordinary4` | Pending preparation |
| Exposure-protocol shared encoder, seed2027 | `exposure4` | Pending preparation |
| Shared-five-class encoder, seed2027 | `shared5` | Pending preparation |

The intended first bundle covers these three completed seed2027 initializations only. It does not contain final method models or all training seeds. Download links will be added after the actual files and their binding instructions are available.

Without these assets, follow the existing README to generate the corresponding initializations from authorized data. `tools/bind_encoder.py` binds the ordinary-protocol encoder; exposure/shared5 use generated-asset records. Retain the expected checkpoint format and configuration metadata rather than replacing them with an arbitrary bare state dictionary.

## Baselines and final trained models

The original baseline comparisons start from scratch and do not need external pretrained weights. Final trained checkpoints would make evaluation more convenient but are not currently part of this release. Some methods require more than a model tensor dictionary to resume continual training, so an inference-only checkpoint must not be advertised as a complete training-resume state.

Large project checkpoints will be distributed separately from the Git source tree when available. Their release does not replace the data and split preparation described in [datasets.md](datasets.md).
