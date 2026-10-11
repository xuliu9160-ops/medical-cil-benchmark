"""Generic stage-boundary cumulative-head transition.

This module only performs the cumulative-head transition between continual
stages. It is **not** a training loop and it does not build optimizers.

Stage ordering contract (for the future training engine)
--------------------------------------------------------

For every stage, the trainer MUST follow this order::

    load/create model
        -> prepare_model_for_stage(model, manifest, stage_name)
        -> verify head size
        -> THEN construct/reconstruct the optimizer
        -> train

The optimizer must be constructed *after* the transition because head expansion
can replace the head's ``Linear`` module (and therefore its ``Parameter``
objects). An optimizer created before expansion would keep stale parameter
references.
"""

from __future__ import annotations

from remcil.protocol import ProtocolSpec


def prepare_model_for_stage(model, spec: ProtocolSpec, stage_name: str):
    """Ensure ``model``'s cumulative head matches ``spec`` at ``stage_name``.

    Fully generic: it reads ``spec.cumulative_head_size(stage_name)`` and calls
    ``model.expand_head``. It does not know any dataset, does not hardcode
    ``T0``/``T1``, and does not receive a dataset name. Expansion is append-only;
    same-size is a no-op; shrinking raises (via the head).
    """
    desired = spec.cumulative_head_size(stage_name)
    model.expand_head(desired)
    return model
