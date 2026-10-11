"""Vanilla: naive sequential fine-tuning (the control condition).

Vanilla is not a paper-defined algorithm; it is the benchmark's **control**. Its
mechanism is the absence of a mechanism: at every stage it trains on that
stage's own data with the shared masked-BCE objective and nothing else.

    no replay            -- it never reads a stored sample
    no teacher           -- it never runs a second, frozen model
    no importance        -- it stores no Fisher / Omega and adds no penalty
    no stored logits     -- it keeps no past outputs
    no pseudo-labels     -- it never fabricates supervision for old classes
    no old-data access   -- it sees only the current stage's legal labels

Every other baseline is measured against this, so Vanilla must be exactly the
shared loop with an empty method: it is implemented as a `MethodAdapter` whose
hooks are all no-ops, and its tests *prove* the absence rather than asserting it
(forward counts, absence of state, numerical identity with the core's
`NullMethod`).

What Vanilla is **not**: an "old" model. It still trains both tokenizers and the
shared backbone at every stage, because under MD-MCIL every stage carries both a
native-2D and a native-3D source. Its expected failure mode is forgetting of
previously introduced labels, not an untrained dimension.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch

from remcil.training.method import MethodAdapter

METHOD_NAME = "vanilla"
CONFIG_SCHEMA_VERSION = 1

_CONFIG_KEYS = frozenset({"schema_version", "method", "method_hyperparameters"})


class VanillaConfigError(ValueError):
    """Raised when a Vanilla config file is malformed."""


@dataclass(frozen=True)
class VanillaConfig:
    """Vanilla has no hyperparameters, and the config file must say so.

    An empty ``method_hyperparameters`` block is required rather than optional:
    a stray value there would mean somebody believed Vanilla had a knob, and the
    control condition having a knob is exactly the failure this rejects.
    """

    method: str = METHOD_NAME
    schema_version: int = CONFIG_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VanillaConfig":
        if not isinstance(data, Mapping):
            raise VanillaConfigError("config must be a JSON object")
        extra = set(data) - _CONFIG_KEYS
        if extra:
            raise VanillaConfigError(f"unknown config field(s): {sorted(extra)}")
        for required in sorted(_CONFIG_KEYS):
            if required not in data:
                raise VanillaConfigError(f"config is missing {required!r}")
        if data["schema_version"] != CONFIG_SCHEMA_VERSION:
            raise VanillaConfigError(
                f"unsupported schema_version {data['schema_version']!r}; "
                f"supported: {CONFIG_SCHEMA_VERSION}"
            )
        if data["method"] != METHOD_NAME:
            raise VanillaConfigError(
                f"expected method {METHOD_NAME!r}, got {data['method']!r}"
            )
        if data["method_hyperparameters"] != {}:
            raise VanillaConfigError(
                "vanilla has no method-specific hyperparameters, got "
                f"{data['method_hyperparameters']!r}"
            )
        return cls()

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "VanillaConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class Vanilla(MethodAdapter):
    """The control method: the shared loop, with nothing added.

    Every hook is deliberately a no-op. ``extra_loss`` returns ``None`` (so the
    objective is exactly the protocol-weighted current-task loss), ``post_step``
    does nothing, and ``state_dict`` returns ``None`` (so a resume checkpoint
    carries no method state for Vanilla).
    """

    name = METHOD_NAME

    def __init__(self, config: Optional[VanillaConfig] = None):
        self.config = config if config is not None else VanillaConfig()

    def extra_loss(self, model, current) -> Optional[torch.Tensor]:
        return None

    def post_step(self, model, current) -> None:
        return None

    def state_dict(self) -> Optional[Dict[str, Any]]:
        return None

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if state:
            raise VanillaConfigError(
                "vanilla keeps no method state; a checkpoint carrying method "
                "state was not produced by vanilla"
            )

    def describe(self) -> Dict[str, Any]:
        described = super().describe()
        described["role"] = "control"
        described["notes"] = (
            "naive sequential fine-tuning; no replay, teacher, importance, "
            "stored logits or pseudo-labels"
        )
        return described
