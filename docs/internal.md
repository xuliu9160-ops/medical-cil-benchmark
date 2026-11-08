# Internal selection and held-out evaluation

Run these commands from the repository root after completing the [main training
matrix](training.md) and the [order/DINO trajectories](../experiments/adaptation_and_robustness/README.md#class-order-and-dino-experiments).
Use new output directories outside the repository.

Activate the baseline environment from the training guide for selection and
evaluation; it includes the analysis and image-processing dependencies:

```bash
source "$HOME/.venvs/medical-cil-baseline/bin/activate"
```

## 1. Freeze choices and thresholds

```bash
python scripts/prepare_selection.py \
  --runs /private/main-matrix/runs.json \
  --validation /private/adaptation/validation \
  --output /private/internal
```

The main matrix supplies 60 candidate runs; `--validation` adds 33 order/DINO
runs. Together they define 30 selection problems. Omit `--validation` for the
baseline pools and method families alone.

This command reads development predictions only. It checks them against their
original reports, manifests and run identities, then freezes the choices,
checkpoint trajectories and internally fitted thresholds. `NO_FEASIBLE` is
retained as a decision. The internal test catalog covers every selected A/C
model; the separate external catalog covers the paper's external comparisons.

## 2. Evaluate the frozen models on internal test cohorts

```bash
python scripts/evaluate_internal.py infer \
  --selection /private/internal/selection.json \
  --output /private/internal-test --device cuda:0
```

The evaluator checks the choice lock and its input identities before opening
the test loaders. It loads each selected model through its own frozen runtime
and evaluates the fixed test cohorts at all stages. Run IDs, seeds, protocols,
checkpoint hashes, prediction files and the evaluation device are recorded.
This is independent checkpoint evaluation; it does not resume training or
change the development choices.

The command also handles strength runs that deliberately saved no test
predictions during training. It uses the current run catalog, without an
author-server queue or historical asset index.

## 3. Report the consequences of the locked choices

```bash
python scripts/evaluate_internal.py analyze \
  --selection /private/internal/selection.json \
  --inference /private/internal-test/index.json \
  --output /private/internal-results
```

The report retains every declared problem and infeasible outcome. It computes
each selected model's internal test mAP and worst monitored-cell AUROC loss,
violation counts, and paired retention benefit and mAP cost. Class order and
first-stage anchors come from each protocol, including the reordered runs.
Problem counts use the declared selection problems; missing test results are
errors rather than silently smaller denominators.

The output contains `selection_decisions.csv` (every A/C decision),
`selection_problems.csv` (one row per condition and seed), `test_metrics.csv`
(one row per evaluated model), and `summary.json` (overall and per-condition
counts and paired means). Metrics use fractions unless a column ends in `_pp`.

These are the new run's results. The command does not require them to equal the
historical 19/30, 26 feasible or 1/26 counts. The separate
[numerical replay](../results/README.md) checks the included paper aggregates.

Continue to [external evaluation](external.md) using the same frozen selection
directory, model catalog and thresholds.
