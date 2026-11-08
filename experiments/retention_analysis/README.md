# Selection and paired retention analysis

CPU tools for development-only selection and analysis of aligned, frozen model
predictions. Start with the [released numerical replay](../../results/README.md)
if you only want to check the paper's choices and aggregate results.

## Development selection

`selection.py` implements the original objective ties (1e-12), then lower worst
cell loss, then lexical configuration key. The constrained rule maximizes mAP
subject to development worst-cell loss ≤ 0.02. It reports `NO_FEASIBLE` without
substituting another model; undefined candidate metrics yield `INDETERMINATE`.
Joint references are excluded. Test outcomes never enter selection.

```bash
python experiments/retention_analysis/selection.py \
  --input results/selection/candidates.csv --condition 'Pool 14' --seed 2028 \
  --criterion max_source_balanced_AP
```

All score inputs are fractions. Equal-source AP is the mean of the CXR class
mean and CT class mean (5 and 18 final cells in the four-stage protocol), not a
flat average over 23 cells. The module exposes `source_balanced_average` for
aggregating newly computed class/source metrics. `scripts/reproduce.py` shows
how to link a development choice to its test consequences without selecting on
test performance.

## Fit internal thresholds, then apply externally

Prediction analysis requires Python ≥3.10 and NumPy ≥1.22. Keep private inputs
and generated outputs outside the repository. None of these commands trains a
model or runs image inference.

1. Export aligned internal development predictions after preprocessing and
   model choices are frozen. Use [example_fit_config.json](example_fit_config.json).
2. Fit thresholds before reading external labels:

   ```bash
   python experiments/retention_analysis/fit_thresholds.py \
     --config /private/run/internal_dev.json --output /private/run/thresholds.json
   ```

   The new JSON records input hashes, support, anchors, training seed and both
   stage thresholds. `sensitivity90` is the largest empirical threshold with
   sensitivity ≥90%; `youden` maximizes sensitivity + specificity − 1, then
   specificity and the threshold. Unsupported classes remain undefined.
   This implements the original `p >= threshold` convention, including ties.
3. Copy the appropriate frozen values into the external analysis configuration.
   Use [example_config.json](example_config.json) for fixed thresholds or
   [example_policy_config.json](example_policy_config.json) for the F/U comparison.
   **Example thresholds are placeholders, not the paper's fitted values.**
4. Analyze the saved external predictions:

   ```bash
   python experiments/retention_analysis/analyze.py \
     --config /private/run/external.json --output /private/run/new_results
   ```

The output directory must be new and outside this repository. Default bootstrap
repetitions are 10,000; `--repetitions 100` is only for synthetic checks. Internal
CXR fitting and CheXpert evaluation use frontal-image maxima per Study. Preserve
the original masks, cohorts and documented CT exclusions before export. A
partition declaration records the supplied provenance; it cannot establish that
an incorrectly exported dataset really is internal development data.

## Prediction input contract

NPZ files are read with `allow_pickle=False`. Paths are relative to the config or
absolute. Every source uses one aligned row population for every model and view.

| Array | Required content |
| --- | --- |
| `sample_ids` | Unique one-dimensional string/integer identifiers; one row per Study for CXR, one per scan for CT. |
| `patient_ids` | Cluster identifiers in the same order. Multiple records can share a patient. |
| Targets and masks named in `label_views` | `[N,K]` matrices, with the common `classes` order. Observed targets are 0/1; mask uncertain/missing labels. |
| `first` for each run | `[N,K]`; each monitored column is that disease's first-legal-stage prediction (e.g. CM at T0, PE at T2). Unmonitored columns may be NaN. |
| `final` for each run | Finite `[N,K]` probabilities in [0,1] for every declared class at the final stage. |

Each run declares `seed`, disease-specific `anchors` and either:

- `thresholds`: the original fixed boundary used at both stages; or
- `first_thresholds` and `final_thresholds`: distinct, frozen internal boundaries.

For updated policy U, **retain first-stage thresholds and predictions exactly**;
only the final threshold changes. F and U run aliases point to the same prediction
arrays. A `policy_comparisons` entry verifies this invariant and compares the two
policies using the same patient draws. Changing first-stage decisions is rejected.
`pairs` declares frozen A/C choices; optional `policy` defaults to `F`. Pool, seed
and policy triples must be unique. The same choice reused in two pools is not an
independent replication.

Keep all source patients, including those with all labels masked. The upstream
export must verify sample/class order and model identities: an array alone cannot
prove those identities. `common_views` compares label references on their mask
intersection without changing predictions. `combined_views` joins two sources
with two monitored diseases each for the four-cell retention calculation.

## Statistics and outputs

One source's patient-cluster draws are shared by all stages, models, policies,
findings and label views; sources use independent streams. The original defaults
are CXR PCG64 multinomial seed 271828 and CT PCG64 integer draws seed 6406114.
Signed AUROC loss is first minus final. Four-cell maxima are recomputed inside
each draw. AP and AUROC include tied-score weighting. Invalid draws are not
replaced; at least 90% must be finite for a percentile 95% interval.

| Output | Meaning |
| --- | --- |
| `arm_metrics.csv` | First/final ranks, lost/gained positives, operating points and net changes. |
| `paired_metrics.csv` | A−C retention/lost-positive benefits and macro-AP cost; C−A final capability and operating points, separately by policy. |
| `policy_metrics.csv` | Updated-minus-fixed change in each paired A/C contrast, with shared-draw intervals. |
| `policy_arm_metrics.csv` | Updated-minus-fixed changes for each selected model, preserving its initial decisions. |
| `paired_seed_summary.csv` | Means and sample SD (`ddof=1`) across training seeds, separately by policy. |
| `label_support.csv`, `input_identity.json` | Cohort/mask support, input hashes and bootstrap identity. |

Lost/gained proportions use all observed positives as denominator; net
sensitivity is `(gained − lost) / positives`. It differs from the lost-positive
proportion. Undefined class metrics propagate into macro means and seed
summaries. Identical choices give zero paired differences only where defined.
Metrics and differences use fractions; multiply by 100 for percent/pp. Counts
remain counts. Policy intervals condition on the fitted models and internal
thresholds; no threshold is refitted during external bootstrapping.

Synthetic tests cover independent tied-rank calculations, selection ties and
infeasibility, empirical threshold ties, preserved initial decisions and the
shared-draw U−F contrast. They do not replay private historical inference.
