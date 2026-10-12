"""RNG state capture and restoration.

A resumed run must reproduce the *same* stream of random numbers, otherwise
"resume" silently changes the experiment. Four generators can matter:

* ``torch`` CPU,
* ``torch`` CUDA (all visible devices),
* Python's ``random``,
* NumPy's legacy global generator, when NumPy is importable.

Every value is stored in a ``torch.load(weights_only=True)``-safe form: tensors,
ints, floats, strings, lists, tuples, dicts and ``None`` only. NumPy's state
array is therefore converted to a ``uint32`` tensor rather than pickled.

Local generators (synthetic sample content, data order, reservoir, replay) are
*not* covered here: they are seeded explicitly and deterministically from the
config, which is exactly why they do not need to be checkpointed.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def _numpy_module():
    try:  # pragma: no cover - depends on the environment
        import numpy

        return numpy
    except Exception:  # pragma: no cover
        return None


def capture_rng_state() -> Dict[str, Any]:
    """Snapshot every global RNG this project can touch."""
    state: Dict[str, Any] = {
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": None,
        "python_random": None,
        "numpy": None,
    }

    if torch.cuda.is_available():  # pragma: no cover - no CUDA in CI
        state["torch_cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]

    import random

    py_state = random.getstate()
    # (version, tuple[int, ...], gauss_next) -> weights_only-safe primitives
    state["python_random"] = {
        "version": int(py_state[0]),
        "keys": list(int(v) for v in py_state[1]),
        "gauss_next": None if py_state[2] is None else float(py_state[2]),
    }

    numpy = _numpy_module()
    if numpy is not None:
        np_state = numpy.random.get_state()
        state["numpy"] = {
            "bit_generator": str(np_state[0]),
            "keys": torch.from_numpy(np_state[1].astype("int64")),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        }
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """Restore a snapshot produced by :func:`capture_rng_state`.

    A ``None`` snapshot is a no-op, so a canonical (non-resume) checkpoint that
    carries no RNG state does not silently reset the caller's generators.
    """
    if state is None:
        return

    torch.set_rng_state(state["torch_cpu"].to(dtype=torch.uint8, device="cpu"))

    cuda_states = state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():  # pragma: no cover
        torch.cuda.set_rng_state_all(
            [s.to(dtype=torch.uint8, device="cpu") for s in cuda_states]
        )

    py = state.get("python_random")
    if py is not None:
        import random

        random.setstate(
            (int(py["version"]), tuple(int(v) for v in py["keys"]), py["gauss_next"])
        )

    np_state = state.get("numpy")
    numpy = _numpy_module()
    if np_state is not None and numpy is not None:
        keys = np_state["keys"].to(dtype=torch.int64).numpy().astype("uint32")
        numpy.random.set_state(
            (
                str(np_state["bit_generator"]),
                keys,
                int(np_state["pos"]),
                int(np_state["has_gauss"]),
                float(np_state["cached_gaussian"]),
            )
        )
