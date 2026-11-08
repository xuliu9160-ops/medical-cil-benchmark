"""Canonical-checkpoint external inference with explicit data and code identities."""
import contextlib
import hashlib
import importlib
import io
import json
import os
import sys
from pathlib import Path

CLASSES = ["Lung Opacity", "Cardiomegaly", "Atelectasis", "Pleural Effusion", "Consolidation"]
MONITORED = ["Cardiomegaly", "Pleural Effusion"]
SOURCE_NAMES = {"cxr": "native_2d", "ct": "native_3d"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def runtime_fingerprint(code_path):
    """Hash relative Python paths and bytes under code_path/remcil (no imports)."""
    root = Path(code_path) / "remcil"
    require(root.is_dir(), f"missing remcil source tree: {root}")
    files = {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*.py"))}
    require("training/checkpoint.py" in files and "protocol.py" in files, "incomplete remcil runtime")
    return canonical_hash(files)


def resolve(base, value):
    return (Path(base) / value).resolve()


@contextlib.contextmanager
def runtime_modules(code_path):
    """Isolate different genuine remcil versions, including DINO model configs."""
    code_path = Path(code_path).resolve()
    saved = {k: v for k, v in sys.modules.items() if k == "remcil" or k.startswith("remcil.")}
    old_path = list(sys.path)
    try:
        for key in saved:
            del sys.modules[key]
        sys.path.insert(0, str(code_path))
        importlib.invalidate_caches()
        checkpoint = importlib.import_module("remcil.training.checkpoint")
        protocol = importlib.import_module("remcil.protocol")
        require(Path(checkpoint.__file__).absolute().is_relative_to(code_path), "checkpoint loader imported from wrong source tree")
        yield checkpoint, protocol
    finally:
        for key in list(sys.modules):
            if key == "remcil" or key.startswith("remcil."):
                del sys.modules[key]
        sys.modules.update(saved)
        sys.path[:] = old_path


def load_cohort(path, profile="paper"):
    import numpy as np
    path = Path(path).resolve()
    cohort = json.loads(path.read_text())
    require(cohort.get("schema_version") == 1 and cohort.get("source") in SOURCE_NAMES, "unsupported cohort schema/source")
    require(profile in ("paper", "synthetic") and cohort.get("cohort_profile") == profile, "cohort profile mismatch; synthetic inputs require explicit synthetic mode")
    require(cohort.get("classes") == CLASSES, "external class order mismatch")
    preprocessing = cohort["preprocessing"]
    require(preprocessing.get("interface_sha256") == canonical_hash(preprocessing["spec"]), "preprocessing interface digest mismatch")
    normalization = ({"cast": "float32", "channel_axis": 0, "scale": 255.0, "mean": .5, "std": .25}
                     if cohort["source"] == "cxr" else
                     {"cast": "float32", "channel_axis": 0, "scale": 1.0, "mean": 0.0, "std": 1.0})
    require(preprocessing["spec"].get("normalization") == normalization and preprocessing.get("normalization") == normalization,
            "cohort normalization differs from the frozen model input interface")
    require(preprocessing["spec"].get("cache_shape") == ([224, 224] if cohort["source"] == "cxr" else [112, 112, 112]), "declared cache shape mismatch")
    require(preprocessing["spec"].get("cache_dtype") == ("uint8" if cohort["source"] == "cxr" else "int16"), "declared cache dtype mismatch")
    samples = cohort["samples"]
    require(samples, "empty external cohort")
    require(cohort.get("sample_identity_sha256") == canonical_hash(samples), "cohort sample/label identity digest mismatch")
    require(cohort.get("all_masked_samples_retained") is True, "cohort must retain all-masked patients")
    ids = [r["sample_id"] for r in samples]
    require(len(set(ids)) == len(ids) and all(isinstance(x, str) and x for x in ids), "duplicate/invalid sample IDs")
    require(all(isinstance(r["patient_id"], str) and r["patient_id"] for r in samples), "missing patient identity")
    targets, masks = np.asarray([r["target"] for r in samples]), np.asarray([r["mask"] for r in samples])
    require(targets.shape == masks.shape == (len(samples), len(CLASSES)), "label shape mismatch")
    require(np.isin(masks, [0, 1]).all() and np.isin(targets[masks.astype(bool)], [0, 1]).all(), "invalid observed labels/masks")
    require(all(r["images"] for r in samples), "sample without an image")
    if cohort["source"] == "ct":
        require(all(len(r["images"]) == 1 for r in samples), "CT unit must be one scan")
    if profile == "paper":
        require(len(samples) == (500 if cohort["source"] == "cxr" else 3630), "paper external cohort size mismatch")
        if cohort["source"] == "cxr":
            require(sum(len(r["images"]) for r in samples) == 518, "paper CXR frontal-image count mismatch")
    arrays = dict(sample_ids=np.asarray(ids), patient_ids=np.asarray([r["patient_id"] for r in samples]),
                  targets=np.where(masks, targets, 0).astype(np.int8), valid_mask=masks.astype(bool))
    return cohort, arrays


def cache_tensor(image, source, torch):
    import numpy as np
    path = Path(image["path"])
    require(path.is_absolute(), f"cache path must be absolute: {path}")
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == image["sha256"], f"missing/changed cache: {path}")
    value = np.load(io.BytesIO(content), allow_pickle=False)
    expected_shape, expected_type = ((224, 224), np.dtype("uint8")) if source == "cxr" else ((112, 112, 112), np.dtype("int16"))
    require(value.shape == expected_shape and value.dtype == expected_type, f"cache geometry/dtype mismatch: {path}")
    result = torch.from_numpy(value.astype(np.float32, copy=True)).unsqueeze(0)
    if source == "cxr":
        result = (result / 255. - .5) / .25
    # The CT cache is already in the frozen HU representation. No extra window,
    # rescale, normalization, interpolation, or augmentation is applied here.
    return result


def infer(catalog_path, cohort_path, output, device="cpu", batch_size=None, profile="paper"):
    import numpy as np
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    catalog_path, cohort_path, output = Path(catalog_path).resolve(), Path(cohort_path).resolve(), Path(output).resolve()
    require(not output.exists(), "inference output must be a new directory")
    catalog = json.loads(catalog_path.read_text())
    require(catalog.get("schema_version") == 1 and isinstance(catalog.get("runs"), list) and catalog["runs"], "invalid model catalog")
    run_ids = [run["run_id"] for run in catalog["runs"]]
    require(len(set(run_ids)) == len(run_ids) and all(isinstance(x, str) and x for x in run_ids), "duplicate/empty run IDs")
    cohort, cohort_arrays = load_cohort(cohort_path, profile)
    source = cohort["source"]
    batch_size = batch_size or (32 if source == "cxr" else 1)
    require(isinstance(batch_size, int) and batch_size > 0, "positive batch size required")
    parsed_device = torch.device(device)
    require(parsed_device.type in ("cpu", "cuda"), "use CPU or an explicit CUDA device")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    images = [(i, image) for i, sample in enumerate(cohort["samples"]) for image in sample["images"]]
    image_rows = np.asarray([i for i, _ in images], dtype=np.int64)
    identity = dict(schema_version=1, source=source, cohort_profile=profile, classes=CLASSES,
                    cohort_sha256=digest(cohort_path), cohort_path=str(cohort_path),
                    catalog_sha256=digest(catalog_path), preprocessing=cohort["preprocessing"],
                    records=len(cohort["samples"]), images=len(images), runs={},
                    environment=dict(torch=torch.__version__, numpy=np.__version__),
                    inference=dict(dtype="float32", sigmoid_applications=1, augmentation=False,
                                   cxr_aggregation="per-class Study maximum", device=device, batch_size=batch_size))
    output.mkdir(parents=True)
    np.savez_compressed(output / "cohort.npz", **cohort_arrays)
    identity["cohort_arrays"] = {"path": "cohort.npz", "sha256": digest(output / "cohort.npz")}
    for run_index, run in enumerate(catalog["runs"]):
        require(run.get("loader") == "remcil_canonical", "unsupported checkpoint loader; declare remcil_canonical explicitly")
        require(isinstance(run.get("seed"), int), "integer training seed required")
        code_path = resolve(catalog_path.parent, run["runtime"]["code_path"])
        require(runtime_fingerprint(code_path) == run["runtime"]["code_sha256"], "runtime code changed after catalog freeze")
        protocol_path = resolve(catalog_path.parent, run["protocol"]["path"])
        require(digest(protocol_path) == run["protocol"]["sha256"], "protocol file changed after catalog freeze")
        with runtime_modules(code_path) as (checkpoint_module, protocol_module):
            spec = protocol_module.ProtocolSpec.from_dict(json.loads(protocol_path.read_text()))
            require([s["stage"] for s in run["stages"]] == list(spec.stage_names), "catalog must contain every stage in protocol order")
            require(set(CLASSES) <= set(spec.global_classes), "protocol does not define all external findings")
            source_name = SOURCE_NAMES[source]
            anchors = {disease: next((stage for stage in spec.stage_names if spec.class_index(disease) in spec.evaluation_class_indices(stage, source_name)), None) for disease in MONITORED}
            declared = run["anchors"].get(source, run["anchors"])
            require(declared == anchors and None not in anchors.values(), "first-legal-stage anchors do not match protocol/source")
            run_result = dict(run_id=run["run_id"], seed=run["seed"], loader=run["loader"], anchors=anchors,
                              protocol_sha256=run["protocol"]["sha256"], protocol_content_sha256=spec.protocol_sha256,
                              code_sha256=run["runtime"]["code_sha256"], stages=[])
            for stage_index, stage in enumerate(run["stages"]):
                checkpoint = resolve(catalog_path.parent, stage["checkpoint"])
                require(digest(checkpoint) == stage["checkpoint_sha256"], "checkpoint file changed after catalog freeze")
                loaded = checkpoint_module.load_checkpoint(checkpoint, spec, expected_kind="canonical", expected_stage=stage["stage"])
                require(loaded.model_state_sha256 == stage["model_state_sha256"] and loaded.model_init_seed == run["seed"], "checkpoint tensor identity or seed mismatch")
                require(digest(checkpoint) == stage["checkpoint_sha256"], "checkpoint changed while loading")
                model = loaded.model.to(device)
                model.eval()
                require(all(p.dtype == torch.float32 for p in model.parameters()), "inference requires FP32 model parameters")
                expected_geometry = loaded.model_config.tokenizer_2d if source == "cxr" else loaded.model_config.tokenizer_3d
                require(expected_geometry.in_channels == 1, "external cache expects one-channel tokenizer")
                shape = tuple(expected_geometry.image_size if source == "cxr" else expected_geometry.volume_size)
                require(shape == ((224, 224) if source == "cxr" else (112, 112, 112)), "checkpoint input geometry differs from frozen external cache")
                scope = spec.evaluation_class_indices(stage["stage"], source_name)
                seen = np.asarray([spec.class_index(disease) in scope for disease in CLASSES], dtype=bool)
                columns = [spec.class_index(disease) for disease, valid in zip(CLASSES, seen) if valid]
                logits = np.full((len(images), len(CLASSES)), np.nan, dtype=np.float32)
                probabilities = np.full_like(logits, np.nan)
                with torch.inference_mode():
                    for start in range(0, len(images), batch_size):
                        batch = torch.stack([cache_tensor(image, source, torch) for _, image in images[start:start+batch_size]]).to(device)
                        raw = model(batch)
                        require(raw.ndim == 2 and raw.shape == (len(batch), spec.cumulative_head_size(stage["stage"])), "model output/head shape mismatch")
                        require(raw.dtype == torch.float32 and torch.isfinite(raw).all().item(), "nonfinite/non-FP32 logits")
                        logits[start:start+len(batch), seen] = raw[:, columns].cpu().numpy()
                        probabilities[start:start+len(batch), seen] = raw[:, columns].sigmoid().cpu().numpy()
                aggregate = np.full((len(cohort["samples"]), len(CLASSES)), np.nan, dtype=np.float32)
                for sample_index in range(len(aggregate)):
                    aggregate[sample_index, seen] = probabilities[image_rows == sample_index][:, seen].max(axis=0)
                relative = f"run_{run_index:03d}/stage_{stage_index:02d}.npz"
                target = output / relative
                target.parent.mkdir(exist_ok=True)
                np.savez_compressed(target, probabilities=aggregate, image_probabilities=probabilities,
                                    image_logits=logits, image_sample_indices=image_rows, seen_mask=seen,
                                    classes=np.asarray(CLASSES), stage=np.asarray(stage["stage"]), run_id=np.asarray(run["run_id"]))
                run_result["stages"].append(dict(stage=stage["stage"], path=relative, sha256=digest(target),
                                                  checkpoint_sha256=stage["checkpoint_sha256"],
                                                  model_state_sha256=loaded.model_state_sha256,
                                                  architecture_sha256=loaded.architecture_sha256,
                                                  seen_classes=[d for d, valid in zip(CLASSES, seen) if valid]))
                del model, loaded
            identity["runs"][run["run_id"]] = run_result
        require(runtime_fingerprint(code_path) == run["runtime"]["code_sha256"], "runtime changed during inference")
    require(digest(catalog_path) == identity["catalog_sha256"] and digest(cohort_path) == identity["cohort_sha256"], "catalog/cohort changed during inference")
    (output / "index.json").write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
    return identity
