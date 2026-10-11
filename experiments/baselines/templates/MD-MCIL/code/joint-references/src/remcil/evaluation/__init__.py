"""RE-MCIL package: remcil/evaluation (task-free, dimension-balanced evaluation)."""

from remcil.evaluation.aggregate import (
    AggregationError,
    ClassAP,
    aggregate_per_class_ap,
    cumulative_mauprc,
    per_source_class_ap,
    shared_class_mauprc,
    source_mauprc,
)
from remcil.evaluation.auroc import (
    PerClassAUROC,
    compute_per_class_auroc,
    roc_auc_binary,
)
from remcil.evaluation.average_precision import (
    PerClassAP,
    average_precision_binary,
    compute_per_class_ap,
)
from remcil.evaluation.bootstrap import (
    BootstrapCI,
    BootstrapError,
    group_indices_by_patient,
    patient_bootstrap_ci,
)
from remcil.evaluation.cil_metrics import (
    BackwardTransferResult,
    ClassForgetting,
    ForgettingHistoryError,
    ForgettingResult,
    StageBackwardTransfer,
    StageMetrics,
    UndefinedMetricError,
    compute_backward_transfer,
    compute_forgetting,
    compute_stage_metrics,
    stage_group_metric,
)
from remcil.evaluation.predictions import (
    PredictionError,
    SourcePredictions,
    StagePredictions,
    collect_source_predictions,
    collect_stage_predictions,
)
from remcil.evaluation.stage_report import StageEvaluation, evaluate_stage

__all__ = [
    "PerClassAP",
    "average_precision_binary",
    "compute_per_class_ap",
    "SourcePredictions",
    "StagePredictions",
    "PredictionError",
    "collect_source_predictions",
    "collect_stage_predictions",
    "ClassAP",
    "AggregationError",
    "per_source_class_ap",
    "aggregate_per_class_ap",
    "cumulative_mauprc",
    "shared_class_mauprc",
    "source_mauprc",
    "StageMetrics",
    "UndefinedMetricError",
    "compute_stage_metrics",
    "ClassForgetting",
    "ForgettingResult",
    "ForgettingHistoryError",
    "compute_forgetting",
    "StageEvaluation",
    "evaluate_stage",
    "PerClassAUROC",
    "roc_auc_binary",
    "compute_per_class_auroc",
    "BackwardTransferResult",
    "StageBackwardTransfer",
    "compute_backward_transfer",
    "stage_group_metric",
    "BootstrapCI",
    "BootstrapError",
    "group_indices_by_patient",
    "patient_bootstrap_ci",
]
