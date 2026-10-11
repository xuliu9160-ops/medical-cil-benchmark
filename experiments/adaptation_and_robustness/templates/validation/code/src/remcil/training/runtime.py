"""One reproducible CUDA runtime policy for qualification and formal methods."""
from __future__ import annotations
import os
import random
import numpy as np
import torch


def configure_runtime(config):
    if not str(config.device).startswith("cuda") or config.run_tier not in {"qualification", "formal"}:
        return
    workspace = ":4096:8"
    if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != workspace:
        raise RuntimeError("CUDA was initialized before the formal cuBLAS workspace policy")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(config.model_init_seed)
    np.random.seed(config.model_init_seed % (2**32))
    torch.manual_seed(config.model_init_seed)
