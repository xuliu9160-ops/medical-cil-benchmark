"""WP-9 cost probe: the frozen architecture, one real training step, FP32, no AMP.

Compute only.  Nothing here touches a manifest or a cached tensor: the inputs are
random tensors of the frozen shapes, already on the device, so what is measured
is the step's arithmetic and its activation memory -- **not** the loader, which
is the half that will decide the wall clock and belongs to WP-8 Gate 4.

The numbers it produced on 2026-09-08 are recorded in
``audit_workspace/PROTOCOL_FREEZE_REPORT.md`` §25.  Re-run it rather than quoting
those: they are a measurement, and brief §8.3.7 gives a measurement a clock time.

    python scripts/wp9_cost_probe.py <cuda index>
"""

import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from remcil.data.batch import (  # noqa: E402
    BatchProvenance,
    MixedStageBatch,
    SourceBatch,
)
from remcil.models.config import model_config_from_dict  # noqa: E402
from remcil.models.factory import build_initial_model  # noqa: E402
from remcil.protocol import ProtocolSpec  # noqa: E402
from remcil.training.config import OptimizerConfig  # noqa: E402
from remcil.training.engine import mixed_train_step  # noqa: E402
from remcil.training.optimizer import build_optimizer  # noqa: E402

ARCH = json.loads((ROOT / "configs/core/md_mcil_v0.1_architecture.json").read_text())
ARCH.pop("_comment", None)
SPEC = ProtocolSpec.from_json(ROOT / "configs/protocols/md_mcil_v0.1.json")

STAGE = "T0"
NUM_CLASSES = 6  # T0 head rows (cumulative, append-only)
GLOBAL = SPEC.num_classes  # 18: batch label width is always the global width
SUPERVISED = {
    name: SPEC.supervised_class_indices(STAGE, name) for name in SPEC.source_names
}


def provenance(n, source):
    return BatchProvenance(
        sample_id=tuple(range(n)),
        patient_id=tuple(f"p{i}" for i in range(n)),
        study_id=tuple(f"s{i}" for i in range(n)),
        source=(source,) * n,
        source_stage=(STAGE,) * n,
        split=("train",) * n,
    )


def make_batch(device, b2d, b3d):
    items = []
    for name, shape, b in (
        ("native_2d", (1, 224, 224), b2d),
        ("native_3d", (1, 112, 112, 112), b3d),
    ):
        idx = list(SUPERVISED[name])
        x = torch.randn((b, *shape), device=device)
        target = torch.zeros((b, GLOBAL), device=device)
        target[:, idx] = (torch.rand((b, len(idx)), device=device) > 0.7).float()
        mask = torch.zeros((b, GLOBAL), dtype=torch.bool, device=device)
        mask[:, idx] = True
        items.append((name, SourceBatch(x, target, mask, provenance(b, name))))
    return MixedStageBatch(tuple(items))


def probe(device_index, b2d, b3d, steps=8, warmup=3):
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_initial_model(
        model_config_from_dict(ARCH),
        NUM_CLASSES,
        model_init_seed=5,
        head_init_seed=2027,
    ).to(device)
    opt = build_optimizer(
        model,
        OptimizerConfig(name="adamw", learning_rate=1e-3, weight_decay=0.01),
    )
    batch = make_batch(device, b2d, b3d)
    for _ in range(warmup):
        mixed_train_step(model, batch, opt, SPEC, stage=STAGE)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        mixed_train_step(model, batch, opt, SPEC, stage=STAGE)
    torch.cuda.synchronize(device)
    dt = (time.perf_counter() - t0) / steps
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    reserved = torch.cuda.max_memory_reserved(device) / 2**30
    params = sum(p.numel() for p in model.parameters())
    del model, opt, batch
    torch.cuda.empty_cache()
    return dt, peak, reserved, params


if __name__ == "__main__":
    idx = int(sys.argv[1])
    print(
        f"device {idx}: {torch.cuda.get_device_name(idx)}  "
        f"{torch.cuda.get_device_properties(idx).total_memory / 2**30:.1f} GiB"
    )
    print(
        f"{'b2d':>5} {'b3d':>5} {'s/step':>9} {'peak GiB':>9} {'resv GiB':>9} {'3D vol/s':>9}"
    )
    for b2d, b3d in [(8, 2), (16, 4), (32, 8), (64, 16), (32, 16), (64, 32)]:
        try:
            dt, peak, resv, params = probe(idx, b2d, b3d)
            print(
                f"{b2d:5d} {b3d:5d} {dt:9.4f} {peak:9.2f} {resv:9.2f} {b3d / dt:9.1f}"
            )
        except torch.OutOfMemoryError:
            print(f"{b2d:5d} {b3d:5d} {'OOM':>9}")
            torch.cuda.empty_cache()
    print(f"parameters: {params / 1e6:.2f} M")
