"""Apply the declared expert CSV to an already selected, fixed test cohort."""
from pathlib import Path
import pandas as pd
from remcil.data.manifest_schema import encode_observed, encode_target


def apply_expert_labels(frame, csv_path, mapping, classes, *, label_version=None):
    """Preserve rows and selection; blank/uncertain/unsupported stay masked."""
    config = mapping['mimic_cxr_jpg']['expert_labels']
    labels = pd.read_csv(Path(csv_path), dtype={'study_id': str}).rename(columns=config['class_renames'])
    if labels.study_id.duplicated().any():
        raise ValueError('expert CSV contains duplicate study IDs')
    labels = labels.set_index('study_id')
    ids = frame.study_id.astype(str)
    if not ids.isin(labels.index).all():
        raise ValueError('selected expert study absent from expert CSV')
    if not frame.benchmark_split.eq('test').all():
        raise ValueError('expert labels may only be attached to the fixed test cohort')
    shared = list(mapping['shared_classes'])
    observed = labels.reindex(index=ids, columns=shared)
    if not (observed.isna() | observed.isin([-1, 0, 1])).all().all():
        raise ValueError('expert labels outside the declared value domain')
    result = frame.copy()
    values = observed.to_dict('records')
    result['global_target_vector'] = [encode_target(v, classes) for v in values]
    result['source_valid_label_mask'] = [encode_observed(v, classes) for v in values]
    result['train_supervision_mask'] = '0' * len(classes)
    result['label_source'] = 'radiologist_expert_gold'
    if label_version is not None:
        result['label_version'] = str(label_version)
    return result
