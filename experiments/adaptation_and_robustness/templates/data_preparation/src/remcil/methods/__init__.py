"""RE-MCIL package: remcil/methods (the six baseline continual-learning methods).

Every method is a :class:`~remcil.training.method.MethodAdapter` over the same
frozen core, and every one of the five non-control methods reduces exactly to
:class:`~remcil.training.method.NullMethod` at one hyperparameter setting:

=========  ==========================  ===================================
method     degenerate setting          mechanism
=========  ==========================  ===================================
Vanilla    (it *is* the control)       none
ER         ``capacity = 0``            replay
DER++      ``alpha = beta = 0``        replay + stored logits
LwF        ``lambda_old = 0``          teacher distillation
EWC        ``lambda_ewc = 0``          parameter importance (Fisher)
MAS        ``lambda_mas = 0``          parameter importance (Omega)
=========  ==========================  ===================================

"Exactly" means the per-stage canonical ``model_state_sha256`` values match the
control run's, which ``tests.core._method_harness.assert_reproduces_null_run``
checks for all five.

Both importance estimators export a module constant named ``ESTIMATOR``; they
are re-exported here as ``EWC_ESTIMATOR`` and ``MAS_ESTIMATOR``, because a
Fisher and an Omega are non-negative diagonals of the same shape and only the
recorded name tells them apart.
"""

from remcil.methods.derpp import (
    DARK_STREAM,
    DERPP,
    LABEL_STREAM,
    LOGIT_VALID_MASK,
    STORED_LOGITS,
    DERPPConfig,
    DERPPConfigError,
    masked_mse,
    pooled_masked_mse,
)
from remcil.methods.derpp import (
    METHOD_NAME as DERPP_METHOD_NAME,
)
from remcil.methods.er import (
    ER,
    REPLAY_STREAM,
    ERConfig,
    ERConfigError,
)
from remcil.methods.er import (
    METHOD_NAME as ER_METHOD_NAME,
)
from remcil.methods.ewc import (
    ESTIMATOR as EWC_ESTIMATOR,
)
from remcil.methods.ewc import (
    EWC,
    EWCConfig,
    EWCConfigError,
    EWCStateError,
    fisher_scalar_fn,
)
from remcil.methods.ewc import (
    METHOD_NAME as EWC_METHOD_NAME,
)
from remcil.methods.lwf import (
    METHOD_NAME as LWF_METHOD_NAME,
)
from remcil.methods.lwf import (
    LwF,
    LwFConfig,
    LwFConfigError,
    LwFStateError,
    bernoulli_distillation,
)
from remcil.methods.mas import (
    ESTIMATOR as MAS_ESTIMATOR,
)
from remcil.methods.mas import (
    MAS,
    MASConfig,
    MASConfigError,
    MASStateError,
    squared_output_norm,
)
from remcil.methods.mas import (
    METHOD_NAME as MAS_METHOD_NAME,
)
from remcil.methods.vanilla import (
    METHOD_NAME as VANILLA_METHOD_NAME,
)
from remcil.methods.vanilla import (
    Vanilla,
    VanillaConfig,
    VanillaConfigError,
)

__all__ = [
    "DARK_STREAM",
    "DERPP",
    "DERPPConfig",
    "DERPPConfigError",
    "DERPP_METHOD_NAME",
    "ER",
    "ERConfig",
    "ERConfigError",
    "ER_METHOD_NAME",
    "EWC",
    "EWCConfig",
    "EWCConfigError",
    "EWCStateError",
    "EWC_ESTIMATOR",
    "EWC_METHOD_NAME",
    "LABEL_STREAM",
    "LOGIT_VALID_MASK",
    "LWF_METHOD_NAME",
    "LwF",
    "LwFConfig",
    "LwFConfigError",
    "LwFStateError",
    "MAS",
    "MASConfig",
    "MASConfigError",
    "MASStateError",
    "MAS_ESTIMATOR",
    "MAS_METHOD_NAME",
    "REPLAY_STREAM",
    "STORED_LOGITS",
    "VANILLA_METHOD_NAME",
    "Vanilla",
    "VanillaConfig",
    "VanillaConfigError",
    "bernoulli_distillation",
    "fisher_scalar_fn",
    "masked_mse",
    "pooled_masked_mse",
    "squared_output_norm",
]
