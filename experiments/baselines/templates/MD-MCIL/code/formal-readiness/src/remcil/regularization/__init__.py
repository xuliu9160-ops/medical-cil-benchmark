"""RE-MCIL package: remcil/regularization.

Mechanism-free storage and assembly for importance-regularized methods: per-
stage parameter anchors, non-negative per-parameter importance maps, the
multi-anchor container, and the quadratic penalty (with the cumulative-head
growth rule). The estimators themselves -- EWC's empirical diagonal Fisher and
MAS's output sensitivity -- live on the method branches.
"""

from remcil.regularization.estimate import (
    EstimationError,
    PerSampleGradientResult,
    abs_transform,
    accumulate_per_sample_gradients,
    square_transform,
)
from remcil.regularization.importance import (
    ConsolidationEntry,
    ConsolidationError,
    ConsolidationState,
    ParameterAnchor,
    ParameterImportance,
    accumulate_importance,
    build_anchor,
    head_parameter_names,
    quadratic_penalty,
    zeros_like_parameters,
)

__all__ = [
    "ParameterAnchor",
    "ParameterImportance",
    "ConsolidationEntry",
    "ConsolidationState",
    "ConsolidationError",
    "build_anchor",
    "head_parameter_names",
    "zeros_like_parameters",
    "accumulate_importance",
    "quadratic_penalty",
    "accumulate_per_sample_gradients",
    "PerSampleGradientResult",
    "EstimationError",
    "abs_transform",
    "square_transform",
]
