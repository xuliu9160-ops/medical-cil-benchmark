"""Dataset-agnostic sample label encoding primitives.

These functions turn a per-class observation mapping into a global-length
``target`` / ``valid_label_mask`` pair, and slice that pair down to the current
cumulative head prefix. No dataset, dataloader, or annotation parser lives here.

Supervision scope is always resolved from ``(source_stage, source)``, never from
the stage alone: in a mixed-dimensional protocol two sources at the same stage
have different annotation authority (e.g. a native-2D chest-radiograph source
may only supervise the cross-dimensional subset of that stage's new classes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Union

import torch

from remcil.protocol import ProtocolSpec, SourceSpec, StageSpec


class LabelEncodingError(ValueError):
    """Raised when a sample observation cannot be encoded."""


@dataclass(frozen=True, eq=False)
class EncodedLabels:
    """Global-length label representation for a single sample.

    ``target``: ``torch.float32`` of shape ``[num_global_classes]``.
    ``valid_label_mask``: ``torch.bool`` of shape ``[num_global_classes]``.
    """

    target: torch.Tensor
    valid_label_mask: torch.Tensor


def _coerce_binary_value(value: Any) -> float:
    """Return 0.0/1.0 for a legal binary observation, else raise."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int):
        if value == 0:
            return 0.0
        if value == 1:
            return 1.0
        raise LabelEncodingError(
            f"illegal label value {value!r}: only 0, 1, or None are allowed"
        )
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise LabelEncodingError(
                f"illegal label value {value!r}: NaN/inf are not allowed"
            )
        if value == 0.0:
            return 0.0
        if value == 1.0:
            return 1.0
        raise LabelEncodingError(
            f"illegal label value {value!r}: only 0, 1, or None are allowed"
        )
    raise LabelEncodingError(
        f"illegal label value {value!r}: unsupported type {type(value).__name__}"
    )


def encode_sample_labels(
    spec: ProtocolSpec,
    source_stage: Union[str, int, StageSpec],
    source: Union[str, SourceSpec],
    observations: Mapping[str, Any],
) -> EncodedLabels:
    """Encode one sample's observations into global-length labels.

    ``(source_stage, source)`` fixes the sample's supervision provenance: a
    class is supervised only if it is both observed (value is not ``None``) and
    allowed by that ``(stage, source)`` pair's ``stage_supervision_mask``. A
    class outside that scope is canonicalized to ``target = 0.0`` and
    ``valid = False`` even if the raw observations happen to contain it. This
    covers, in one rule, all four cases the protocol requires to be masked:
    previously-seen classes, future classes, classes this source has no
    annotation authority for, and unobserved / uncertain annotations.

    Legal observation values are ``None`` (no observation), ``0``/``1``,
    ``0.0``/``1.0``, and ``False``/``True``. Unknown classes and illegal values
    fail fast.
    """
    if not isinstance(spec, ProtocolSpec):
        raise TypeError("spec must be a ProtocolSpec")
    allowed = spec.stage_supervision_mask(source_stage, source)
    return _encode_with_scope(spec, allowed, observations)


def encode_evaluation_labels(
    spec: ProtocolSpec,
    stage: Union[str, int, StageSpec],
    source: Union[str, SourceSpec],
    observations: Mapping[str, Any],
) -> EncodedLabels:
    """Encode one held-out **test** sample's observations.

    A test sample is scored on every class its dataset annotates that has
    already been introduced -- ``spec.evaluation_mask(stage, source)`` -- which
    is deliberately *not* the training supervision mask: training at stage ``t``
    forbids old labels, while evaluating at stage ``t`` requires them, since
    that is exactly where forgetting shows up.

    Everything else is identical to :func:`encode_sample_labels`: unobserved and
    out-of-scope positions are masked and canonicalized to ``0.0``.
    """
    if not isinstance(spec, ProtocolSpec):
        raise TypeError("spec must be a ProtocolSpec")
    allowed = spec.evaluation_mask(stage, source)
    return _encode_with_scope(spec, allowed, observations)


def _encode_with_scope(
    spec: ProtocolSpec,
    allowed: Sequence[bool],
    observations: Mapping[str, Any],
) -> EncodedLabels:
    """Shared encoder: observation AND scope, with canonical invalid targets."""
    if not isinstance(observations, Mapping):
        raise LabelEncodingError("'observations' must be a mapping of class -> value")

    target = torch.zeros(spec.num_classes, dtype=torch.float32)
    valid = torch.zeros(spec.num_classes, dtype=torch.bool)

    for class_name, value in observations.items():
        if class_name not in spec.class_to_index:
            raise LabelEncodingError(
                f"unknown class {class_name!r}: not in 'global_classes'"
            )
        idx = spec.class_to_index[class_name]
        if value is None:
            continue  # no observation -> mask False, canonical target 0.0
        binary = _coerce_binary_value(value)
        if allowed[idx]:
            target[idx] = binary
            valid[idx] = True
        else:
            # Out of scope for this (stage, source): do not let a raw
            # observation bypass the protocol.
            target[idx] = 0.0
            valid[idx] = False

    return EncodedLabels(target=target, valid_label_mask=valid)


def slice_labels_for_head(
    encoded_labels: EncodedLabels,
    head_num_classes: int,
) -> EncodedLabels:
    """Prefix-slice encoded labels down to the current cumulative head size.

    This only slices existing tensors. It never recomputes ``valid_label_mask``
    from a stage, so a replay sample's source-stage mask is preserved exactly.
    """
    if not isinstance(encoded_labels, EncodedLabels):
        raise TypeError("encoded_labels must be an EncodedLabels instance")
    if not isinstance(head_num_classes, int) or isinstance(head_num_classes, bool):
        raise TypeError("head_num_classes must be an int")
    n = encoded_labels.target.shape[0]
    if head_num_classes < 0 or head_num_classes > n:
        raise ValueError(f"head_num_classes {head_num_classes} out of range [0, {n}]")

    return EncodedLabels(
        target=encoded_labels.target[:head_num_classes],
        valid_label_mask=encoded_labels.valid_label_mask[:head_num_classes],
    )
