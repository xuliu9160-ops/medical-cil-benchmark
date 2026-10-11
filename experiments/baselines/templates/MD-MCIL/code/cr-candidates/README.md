# MD-MCIL (repository still named `RE-MCIL`)

**Mixed-Dimensional Medical Class-Incremental Learning** benchmark.

Current takeover status and formal launch gates: [CURRENT_STATUS.md](CURRENT_STATUS.md).
Runtime paths and commands: [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md).
This checkout adds the [CR candidate suite](docs/experiments/cr_candidates.md): three candidates, two versioned protocol extensions, and a persistent 24-sequence queue. Original three/four-stage releases remain unchanged. GPU qualification waits for both existing Joint jobs to terminate.

> The repository and remote are still named `RE-MCIL` for continuity. The earlier
> "Representation-Evolving / 2D→3D representation evolution" formulation is
> **retired**; see `docs/migration/stage0_summary.md`.

## Research question

At every incremental stage a native-2D chest-radiograph source and a native-3D
chest-CT source are both present. Can one task-agnostic unified model keep
learning newly introduced disease labels while retaining previously learned
cross-dimensional diagnostic knowledge?

The original protocols use strict multi-label class-incremental learning (the separately versioned P-Delayed extension uses source-first supervision as documented in the CR contract):

- each stage introduces a group of new labels;
- a stage may use only its own training data plus whatever limited history the
  method is allowed to keep;
- previously seen labels are masked on current samples **even when the raw
  annotation exists**; future and unknown labels are masked;
- supervision scope is a function of `(stage, source)` — a native-2D sample may
  only be supervised on the labels its dataset actually annotates;
- no task ID, stage ID or dataset ID at test time;
- one cumulative multi-label sigmoid head;
- one model, one shared backbone — never two per-dimension models.

Do **not** describe this project as 2D-to-3D CIL, as dimension-incremental
learning, as a model first acquiring 3D ability, or as dimension change being an
independent cause of forgetting.

## Model contract

```
native 2D  ->  2D tokenizer  \
                               ->  shared ViT backbone  ->  cumulative sigmoid head
native 3D  ->  3D tokenizer  /
```

One model object, one shared backbone object, one cumulative head. The tokenizer
is selected by input tensor rank only; `forward` takes nothing but the input
tensor. Shared cross-dimensional labels use the same global index and therefore
the same head output node.

## Protocol

`configs/protocols/md_mcil_v0.1.json` — 18 labels, 5 of them cross-dimensional,
3 stages of 6 new labels each, cumulative head `6 -> 12 -> 18`.
`md_mcil_v0.1_17class.json` is the fallback if the `Lymphadenopathy` label audit
fails. Both are pure configuration; no method implementation encodes the class
count, the stage count, or the number of head expansions.

Schema: `docs/protocol/protocol_spec.md`.
Label semantics: `docs/protocol/label_semantics.md`.
Frozen architecture: `configs/core/md_mcil_v0.1_architecture.json`.

## Design decisions

Every choice that is not forced by the data or by arithmetic is recorded, with
its alternatives and its evidence, in a single register:
**`docs/DESIGN_DECISIONS.md`**. If a code change would change a row there, both
change in the same commit.

## Branch map

| branch | role |
| ------ | ---- |
| `md/core` | the mixed-dimensional frozen core, tagged `md-core-vN` |
| `md/{vanilla,er,derpp,lwf,ewc,mas}` | one branch per baseline, all forked from the same tagged core |
| `md/integration` | all six merged, plus the cross-method tests and the CLI |
| `baseline/core` | **archived** frozen core of the retired protocol (`47abf510`) |
| `baseline/{vanilla,er,lwf,ewc,mas,derpp}` | **archived** classic baselines of the retired protocol |
| `integration/baselines` | **archived** integration of those six baselines (`e03c378`) |

Every method branch forks from one tagged core commit (D-G2), so "the only free
variable is the method" is true by construction and checked by
`tests/integration/`: the six runs share a `config_sha256`, take the same
optimizer steps, and produce a bit-identical first-stage model.

Archived branches are historical evidence. They are never rebased, reset, or
overwritten. The six archived worktrees under `~/cil-worktrees/` are likewise
left untouched.

## Development policy

- Local development is restricted to **synthetic** data only.
- **Real / formal medical data never enters this Git repository.**
- Third-party reference repositories are cloned under
  `third_party/reference_repos/` for provenance and cross-checking only, and are
  **not** tracked by this repository (see `docs/references/`).

## Repository layout

```
src/remcil/         # Python package
  cli/              # the run entry point and the method registry
  methods/          # the six baselines, one module each
tests/
  core/             # the frozen core
  methods/          # one suite per baseline
  integration/      # claims that only hold across methods, and the CLI
configs/            # protocol / core / methods configs
docs/               # protocol, core, methods, migration, reference docs
third_party/        # cloned reference repos (gitignored)
scripts/            # utility scripts
```

## The six baselines

| method | mechanism | reduces to the control at | notes |
| ------ | --------- | ------------------------- | ----- |
| Vanilla | none | (it *is* the control) | `docs/methods/vanilla.md` |
| ER | replay | `capacity = 0` | `docs/methods/er.md` |
| DER++ | replay + stored logits | `alpha = beta = 0` | `docs/methods/derpp.md` |
| LwF | teacher | `lambda_old = 0` | `docs/methods/lwf.md` |
| EWC | parameter importance | `lambda_ewc = 0` | `docs/methods/ewc.md` |
| MAS | parameter importance | `lambda_mas = 0` | `docs/methods/mas.md` |

"Reduces to the control" means the per-stage canonical `model_state_sha256`
values match the control run's exactly, not that the losses look similar. Each
method's doc states its disclosed adaptations; the main-table names are fixed in
`docs/DESIGN_DECISIONS.md` D-F3, and some of them carry a required qualifier.

## Running

```
python -m remcil.cli.run --list-methods
python -m remcil.cli.run \
    --plan configs/core/synthetic_3stage_run.json \
    --method configs/methods/ewc.json \
    --output-dir runs --run-id ewc-seed0
```

The command line carries the invocation; the files carry the experiment. See
`docs/cli.md` (and D-G6) for what that means and why `--dry-run` and the
different-run guard exist. Only synthetic data is wired up so far.

## Development

```
pip install -e ".[dev]"     # torch + pytest + ruff
pytest -q                   # src/ is on the path via pyproject
ruff check . && ruff format --check .
```

Lint and formatting are pinned in `pyproject.toml` (`ruff`, rule set
`E,F,W,I,B`, formatter defaults) so that the six method branches, which all fork
from the same frozen core, produce small reviewable diffs.
