"""Method-independent per-sample outputs, with source-namespaced pseudonyms."""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd

from remcil.evaluation.average_precision import compute_per_class_ap
from remcil.evaluation.auroc import compute_per_class_auroc


def anonymous_id(source, value):
    return hashlib.sha256(("MD-MCIL-v1:" + source + ":" + str(value)).encode()).hexdigest()


def save_predictions(predictions, spec, destination, split):
    """Persist all cumulative outputs before aggregation; invalid labels stay masked."""
    rows, metrics = [], []
    for source, p in predictions:
        ids = p.provenance.sample_id
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate evaluation sample in {source}")
        for i, sample_id in enumerate(ids):
            rows.append({
                "sample_id": anonymous_id(source, sample_id),
                "patient_id": anonymous_id(source, p.provenance.patient_id[i]),
                "source": source, "modality": source,
                "stage": predictions.stage, "checkpoint_stage": predictions.stage,
                "split": split, "class_ids": list(spec.seen_class_indices(predictions.stage)),
                "logits": p.scores[i].tolist(),
                "probabilities": p.scores[i].sigmoid().tolist(),
                "targets": p.targets[i].tolist(),
                "valid_masks": p.valid_label_mask[i].tolist(),
            })
        aps = compute_per_class_ap(p.scores, p.targets, p.valid_label_mask)
        aucs = compute_per_class_auroc(p.scores, p.targets, p.valid_label_mask)
        for ap, auc in zip(aps, aucs, strict=True):
            metrics.append({
                "stage": predictions.stage, "split": split, "source": source,
                "class_id": ap.class_index, "class_name": spec.global_classes[ap.class_index],
                "AP": ap.average_precision if ap.defined else None,
                "AUROC": auc.auroc if auc.defined else None,
                "positive": ap.num_positive, "negative": ap.num_negative,
                "AP_defined": ap.defined, "AUROC_defined": auc.defined,
                "AP_undefined_reason": ap.undefined_reason,
                "AUROC_undefined_reason": auc.undefined_reason,
                "valid_samples": ap.num_positive + ap.num_negative,
                "valid_patients": len({p.provenance.patient_id[i] for i in range(p.num_samples) if bool(p.valid_label_mask[i, ap.class_index])}),
                "positive_patients": len({p.provenance.patient_id[i] for i in range(p.num_samples) if bool(p.valid_label_mask[i, ap.class_index]) and float(p.targets[i, ap.class_index]) == 1}),
                "negative_patients": len({p.provenance.patient_id[i] for i in range(p.num_samples) if bool(p.valid_label_mask[i, ap.class_index]) and float(p.targets[i, ap.class_index]) == 0}),
            })
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".partial", dir=destination.parent)
    os.close(descriptor)
    try:
        pd.DataFrame(rows).to_parquet(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return metrics
