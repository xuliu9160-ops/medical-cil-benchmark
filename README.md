# Medical CIL Benchmark

Code, protocols, and frozen results for **Selecting Updates for a Unified
Radiograph and CT Model: Retention and External Consequences**, submission 46 in
the MIDL 2027 Clinical Translation and Validation track. The study examines how
development-set model selection affects disease/source retention and operating
points in continual chest X-ray and CT learning.

## Check the paper's numbers

From this directory, with Python 3.9 or newer:

```bash
python scripts/reproduce.py --output /tmp/medical-cil-results
```

This CPU command recomputes choices and checks the core reported relationships
from the included aggregate data. It needs no images, checkpoints or GPU.
[Results and units](results/README.md) describe its inputs and outputs.

## Train and evaluate new models

Follow these guides in order:

Paths under `/private/` in the examples are placeholders. Replace them with
writable locations outside the clone for your data, workspaces and outputs.

1. [Create a runtime](docs/training.md) and [prepare the authorized data](docs/data.md).
2. [Generate and execute the training matrix](docs/training.md), then the
   [order/DINO runs](experiments/adaptation_and_robustness/README.md#class-order-and-dino-experiments).
   Shared T0 and method states come from the new runs; MAS, LwF and the other
   comparison methods remain in the candidate sets.
3. [Freeze development choices and evaluate internal test consequences](docs/internal.md).
   This produces the new run's per-problem outcomes and summary counts.
4. [Evaluate the frozen models externally](docs/external.md). Prepare CheXpert/RAD
   cohorts, run inference, and compute fixed/updated-threshold results and
   patient-cluster intervals. [Metric definitions](experiments/retention_analysis/README.md)
   explain the output columns.

[Pretrained methods, class orders and DINO](experiments/adaptation_and_robustness/README.md)
and the [nine-stage appendix](experiments/nine_stage/README.md) have their own
recorded protocols. [Initialization weights](docs/weights.md) belong to the
pretrained comparison group.

## Layout

| Directory | Contents |
| --- | --- |
| `scripts/` | User entry points for reproduction, preparation and evaluation |
| `results/` | Frozen aggregate inputs for the paper and numerical replay |
| `experiments/` | Methods, frozen split recipes, shared runtime sources and analysis |
| `docs/` | Data, training and external-evaluation guides |
| `tests/` | CPU checks of scientific definitions and workflow connections |

Keep licensed data, workspaces, caches, checkpoints and predictions outside the
repository. Each experiment restores its recorded runtime; keep different
`remcil` versions in separate processes.

The default tree covers the paper and appendix. Earlier pilot and auxiliary
experiments are preserved in the
[archive tag](https://github.com/xuliu9160-ops/medical-cil-benchmark/tree/archive%2Fpre-submission-cleanup-20261108).

Numerical replay and synthetic CPU workflow tests have been run. A full new
licensed-data/GPU reproduction has **not** been completed for this release.
[Reproduction scope](docs/reproducibility.md) records what these checks establish.

## Code and data terms

Contact the maintainers with questions about reuse of the original study code.
Third-party components retain their individual licenses in the
[baseline notices](experiments/baselines/third_party/) and
[adaptation notices](experiments/adaptation_and_robustness/third_party/).
Obtain datasets through their providers and follow the terms described in
[Data preparation](docs/data.md).
