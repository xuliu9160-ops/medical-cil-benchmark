"""Deterministic scratch-initialized model factory.

``build_initial_model`` constructs a fresh T0 ``REMCILModel`` whose
``state_dict`` is a pure function of ``(model_config, initial_num_classes,
model_init_seed, head_init_seed)`` — never of how much the global torch RNG was
consumed beforehand. Construction runs inside ``torch.random.fork_rng`` so the
caller's global RNG state is left unchanged.

Seed contract
-------------

* ``model_init_seed`` seeds the *body* (2D tokenizer, 3D tokenizer, shared
  backbone) through a forked global RNG.
* ``head_init_seed`` drives the cumulative head's row initialization through
  per-row local generators (both the initial T0 rows and any future expansion
  rows). It never affects the body.

The two seeds are distinct concepts and are never conflated into a single
``seed``. Future seeds (data-order, augmentation, buffer, method-specific) are
out of scope here and will be introduced by the training engine.

Initialization policy is **scratch only**. Pretrained / ImageNet / MedCoSS /
foundation weights remain undecided; this factory is the single place a fresh T0
model is constructed, and it currently supports deterministic scratch init only.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from remcil.models.config import ModelConfig
from remcil.models.model import REMCILModel


def _check_seed(seed: int, name: str) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"{name} must be an int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"{name} must be >= 0, got {seed}")
    return seed


def build_initial_model(
    model_config: ModelConfig,
    initial_num_classes: int,
    model_init_seed: int,
    head_init_seed: int,
) -> REMCILModel:
    """Build a deterministic, scratch-initialized T0 model.

    Returns a model whose ``state_dict`` depends only on the four arguments. The
    caller's global torch RNG state is not advanced (forked and restored).
    """
    if not isinstance(model_config, ModelConfig):
        raise TypeError("model_config must be a ModelConfig")
    if isinstance(initial_num_classes, bool) or not isinstance(
        initial_num_classes, int
    ):
        raise TypeError("initial_num_classes must be an int")
    if initial_num_classes <= 0:
        raise ValueError(f"initial_num_classes must be > 0, got {initial_num_classes}")

    model_init_seed = _check_seed(model_init_seed, "model_init_seed")
    head_init_seed = _check_seed(head_init_seed, "head_init_seed")

    # Make the head seed authoritative for this build; it is also recorded as
    # head-initialization metadata inside the returned model's config.
    config = replace(model_config, head_init_seed=head_init_seed)

    with torch.random.fork_rng():
        torch.manual_seed(model_init_seed)
        model = REMCILModel(config, initial_num_classes)
    return model
