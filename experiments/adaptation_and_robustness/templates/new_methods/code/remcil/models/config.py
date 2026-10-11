"""Model configuration dataclasses with fail-fast validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union


def _as_pair(value) -> Tuple[int, int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return (value, value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        a, b = value
        if (
            isinstance(a, int)
            and isinstance(b, int)
            and not isinstance(a, bool)
            and not isinstance(b, bool)
        ):
            return (a, b)
    raise ValueError(f"expected an int or a (h, w) pair of ints, got {value!r}")


def _as_triple(value) -> Tuple[int, int, int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return (value, value, value)
    if isinstance(value, (tuple, list)) and len(value) == 3:
        a, b, c = value
        if all(isinstance(v, int) and not isinstance(v, bool) for v in (a, b, c)):
            return (a, b, c)
    raise ValueError(f"expected an int or a (d, h, w) triple of ints, got {value!r}")


@dataclass(frozen=True)
class EncoderConfig:
    """Plain ViT-style shared encoder configuration."""

    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-5

    def __post_init__(self):
        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive")
        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {self.embed_dim}")
        if self.depth <= 0:
            raise ValueError(f"depth must be > 0, got {self.depth}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {self.num_heads}")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
        if self.mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be > 0, got {self.mlp_ratio}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not (0.0 <= self.attention_dropout < 1.0):
            raise ValueError(
                f"attention_dropout must be in [0, 1), got {self.attention_dropout}"
            )


@dataclass(frozen=True)
class Tokenizer2DConfig:
    """2D patch tokenizer configuration."""

    image_size: Union[int, Tuple[int, int]]
    patch_size: Union[int, Tuple[int, int]]
    in_channels: int = 3
    embed_dim: int = 768

    def __post_init__(self):
        image_size = _as_pair(self.image_size)
        patch_size = _as_pair(self.patch_size)
        object.__setattr__(self, "image_size", image_size)
        object.__setattr__(self, "patch_size", patch_size)
        if self.in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {self.in_channels}")
        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {self.embed_dim}")
        if patch_size[0] <= 0 or patch_size[1] <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        if image_size[0] <= 0 or image_size[1] <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        if image_size[0] % patch_size[0] != 0 or image_size[1] % patch_size[1] != 0:
            raise ValueError(
                f"image_size {image_size} must be divisible by patch_size {patch_size}"
            )


@dataclass(frozen=True)
class Tokenizer3DConfig:
    """3D patch tokenizer configuration."""

    volume_size: Union[int, Tuple[int, int, int]]
    patch_size: Union[int, Tuple[int, int, int]]
    in_channels: int = 1
    embed_dim: int = 768

    def __post_init__(self):
        volume_size = _as_triple(self.volume_size)
        patch_size = _as_triple(self.patch_size)
        object.__setattr__(self, "volume_size", volume_size)
        object.__setattr__(self, "patch_size", patch_size)
        if self.in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {self.in_channels}")
        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {self.embed_dim}")
        if any(p <= 0 for p in patch_size):
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        if any(v <= 0 for v in volume_size):
            raise ValueError(f"volume_size must be positive, got {volume_size}")
        if any(v % p != 0 for v, p in zip(volume_size, patch_size, strict=True)):
            raise ValueError(
                f"volume_size {volume_size} must be divisible by patch_size {patch_size}"
            )


@dataclass(frozen=True)
class ModelConfig:
    """Full RE-MCIL model configuration (encoder + two tokenizers)."""

    encoder: EncoderConfig
    tokenizer_2d: Tokenizer2DConfig
    tokenizer_3d: Tokenizer3DConfig
    head_init_seed: int = 0

    def __post_init__(self):
        if not isinstance(self.encoder, EncoderConfig):
            raise TypeError("encoder must be an EncoderConfig")
        if not isinstance(self.tokenizer_2d, Tokenizer2DConfig):
            raise TypeError("tokenizer_2d must be a Tokenizer2DConfig")
        if not isinstance(self.tokenizer_3d, Tokenizer3DConfig):
            raise TypeError("tokenizer_3d must be a Tokenizer3DConfig")
        if self.tokenizer_2d.embed_dim != self.encoder.embed_dim:
            raise ValueError(
                f"tokenizer_2d.embed_dim ({self.tokenizer_2d.embed_dim}) must equal "
                f"encoder.embed_dim ({self.encoder.embed_dim})"
            )
        if self.tokenizer_3d.embed_dim != self.encoder.embed_dim:
            raise ValueError(
                f"tokenizer_3d.embed_dim ({self.tokenizer_3d.embed_dim}) must equal "
                f"encoder.embed_dim ({self.encoder.embed_dim})"
            )


def model_config_to_dict(config: ModelConfig) -> dict:
    """Serialize a :class:`ModelConfig` to a JSON-compatible primitive dict.

    Used by the canonical checkpoint payload so a loader can rebuild the exact
    architecture (2D tokenizer, 3D tokenizer, shared encoder, head-initialization
    metadata) without the caller remembering constructor arguments.
    """

    return {
        "encoder": {
            "embed_dim": config.encoder.embed_dim,
            "depth": config.encoder.depth,
            "num_heads": config.encoder.num_heads,
            "mlp_ratio": config.encoder.mlp_ratio,
            "dropout": config.encoder.dropout,
            "attention_dropout": config.encoder.attention_dropout,
            "layer_norm_eps": config.encoder.layer_norm_eps,
        },
        "tokenizer_2d": {
            "image_size": list(config.tokenizer_2d.image_size),
            "patch_size": list(config.tokenizer_2d.patch_size),
            "in_channels": config.tokenizer_2d.in_channels,
            "embed_dim": config.tokenizer_2d.embed_dim,
        },
        "tokenizer_3d": {
            "volume_size": list(config.tokenizer_3d.volume_size),
            "patch_size": list(config.tokenizer_3d.patch_size),
            "in_channels": config.tokenizer_3d.in_channels,
            "embed_dim": config.tokenizer_3d.embed_dim,
        },
        "head_init_seed": config.head_init_seed,
    }


def model_config_from_dict(data: dict) -> ModelConfig:
    """Rebuild a :class:`ModelConfig` from ``model_config_to_dict`` output."""

    return ModelConfig(
        encoder=EncoderConfig(**data["encoder"]),
        tokenizer_2d=Tokenizer2DConfig(**data["tokenizer_2d"]),
        tokenizer_3d=Tokenizer3DConfig(**data["tokenizer_3d"]),
        head_init_seed=data["head_init_seed"],
    )
