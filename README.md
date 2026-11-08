# Medical CIL Benchmark

Code and results for **Selecting Updates for a Unified Radiograph and CT Model**
(manuscript v3.4). The study evaluates model selection, disease/source retention,
and operating-point changes in continual chest X-ray and CT learning.

## Reproduce the reported numbers

From the repository root, with Python 3.9 or newer:

```bash
python scripts/reproduce.py --output /tmp/medical-cil-results
```

This CPU command uses the included aggregate data to recompute model choices and
check the core reported results. It needs no images, weights or GPU. See
[results](results/README.md) for the inputs, units and generated outputs.

## Run a new experiment

1. [Prepare authorized data and frozen splits](docs/data.md).
2. [Prepare a new runtime and train the baseline methods](docs/training.md).
3. Use the [adaptation and robustness experiments](experiments/adaptation_and_robustness/README.md)
   for matched pretrained methods, class orders and DINO initialization.
4. Analyze aligned predictions with the [retention and threshold tools](experiments/retention_analysis/README.md).

[Initialization weights](docs/weights.md) cover the pretrained comparison group.
The [nine-stage extension](experiments/nine_stage/README.md) is a separate appendix
experiment. Exact configurations retain MAS, LwF and the other comparison methods.

## Repository layout

```text
scripts/       Numerical replay, data preparation and new-run entry points
results/       Versioned aggregate inputs for the paper
experiments/   Method configurations, split recipes, runtime sources and analysis
    runtime/  Shared source files and exact experiment-specific differences
docs/          Data, training, weights and reproduction scope
tests/         CPU checks for scientific semantics and preparation
```

Workspaces, licensed data, caches, predictions and checkpoints belong outside the
repository. Preparation restores each experiment's own runtime version; avoid
combining different `remcil` versions in one Python environment.

The CPU checks and fresh-workspace preparation have been exercised. Full GPU
retraining and external inference have not been rerun for this cleanup. See
[reproduction scope and provenance](docs/reproducibility.md) for the distinction
between numerical replay, prediction analysis and an independent training run.

Third-party notices are retained with their sources. Dataset access follows the
providers' terms; no images or patient-level predictions are distributed here.
