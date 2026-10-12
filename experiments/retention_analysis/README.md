# Paired retention and operating-point analysis

This CPU entry point analyzes **already generated, aligned predictions and frozen model choices**. It covers paired lost-positive/net-sensitivity differences, fixed-winner silver/expert reference-label comparisons, and two-source four-cell retention statistics. It reuses the tie-aware weighted AP/AUROC and patient-cluster bootstrap calculations used in the follow-up analyses, with explicit inputs instead of server-specific paths and queue files.

The upstream model, preprocessing, protocol, split and inference code remains in [baselines](../baselines/README.md) and [adaptation_and_robustness](../adaptation_and_robustness/README.md). This tool does not train, run inference, choose models, tune thresholds or recover private historical inputs. Private predictions, patient IDs and reference labels are not distributed in this repository. Supply authorized inputs generated upstream; aggregate tables alone are insufficient to reconstruct paired intervals.

## Run

Requires Python >=3.10, NumPy >=1.22 and scikit-learn (already used by the benchmark). Work in a private directory outside the repository:

```bash
python /path/to/medical-cil-benchmark/experiments/retention_analysis/analyze.py \
  --config /private/analysis/config.json \
  --output /private/analysis/new_results
```

Output must be a **new directory outside the repository**. The default is 10,000 bootstrap draws. `--repetitions 100` is useful for synthetic smoke checks; it is not the published analysis. No input file is changed.

Start from [example_config.json](example_config.json). NPZ paths are relative to the configuration file or absolute. The example has one seed for brevity; supply all three frozen training seeds for the paper comparison. Pool/seed pairs must be unique. The same pair may appear in different pools, but these comparisons are not independent replications.

## Input contract

Each source NPZ must contain:

| Array | Meaning |
| --- | --- |
| `sample_ids` | Unique one-dimensional string/integer IDs, one per evaluation record. |
| `patient_ids` | One-dimensional cluster IDs in exactly the same row order; several records may share a patient. |
| Target/mask matrices named in `label_views` | Shape `[N,K]`; the common `classes` list fixes column order. Each mask is boolean/0–1. Observed targets must be 0 or 1; unknown, missing or uncertain labels are masked. |
| `first` matrix for each run | Shape `[N,K]`; **each monitored disease column is its own first-legal-stage prediction**, e.g. Cardiomegaly at T0 and Pleural Effusion at T2. It is not a single shared-stage matrix. Unmonitored columns may be NaN. |
| `final` matrix for each run | Finite probabilities in `[0,1]`, shape `[N,K]`, for the final canonical stage; all class columns required. |

Create NPZs with non-object arrays (e.g. `np.savez_compressed`); loading disables pickle. All runs and label views within a source use the identical row order. Do not drop patients with all labels masked: they remain in the bootstrap population. Upstream export must check sample IDs, class IDs and model identities before combining predictions into these matrices; a bare numeric matrix cannot prove those identities.

For CheXpert, aggregate frontal-image probabilities to Study by the original per-disease maximum **before** export, so one row is one Study. For RAD one row is one scan. Retain the original masks and cohorts. Use probabilities consistently across arms, rather than mixing logits with probabilities or applying thresholds in another scale.

Each run declares its training `seed`, disease-specific `anchors`, and **frozen internal-development thresholds** for every monitored disease. Comparisons require equal training seeds; they may have different anchors' predictions or thresholds where the original design did. The tool calculates net sensitivity and final sensitivity separately, without presuming a common T0. There is no external threshold fitting.

`common_views: ["silver", "expert"]` adds `common_silver` and `common_expert` using the intersection of the two valid-label masks, separately per disease. It retains label disagreements and uses the same records, original predictions and bootstrap weights for both labels. `silver` and `expert` still report each original mask. For the original expert-subset analysis, export the entire fixed expert cohort, including all-masked patients; the larger silver test cohort is a separate input analysis, not silently compared with this subset.

The configuration `pairs` supplies the original frozen average-choice (`A`) and constrained-choice (`C`) run IDs. The tool does not infer or modify those choices. `combined_views` explicitly joins one label view from each of exactly two sources, each monitoring two diseases. Leave it out for single-source analysis. The example joins silver CXR with CT. To combine expert CXR with unchanged CT, explicitly select the `expert` CXR view; the original expert-label follow-up reported four-cell point estimates only, so newly computed combined intervals are additional analyses.

## Statistics and output

- Point estimates use records/Studies; uncertainty resamples patient clusters. All diseases, label views, models and stages share the source's draws. Sampling includes the full source cohort before masking. Sources have distinct streams: the original CXR settings are PCG64 multinomial seed `271828`, CT PCG64 integer draws seed `6406114`.
- AP and AUROC use tie-aware weighted ranks, with first-minus-final signed retention losses. Four-cell mean and maximum are recomputed **inside every bootstrap draw**, with independently drawn sources joined by replicate index. Negative losses are not clipped. Invalid replicates are not redrawn; a CI is emitted only when at least 90% are finite.
- `arm_metrics.csv` includes first/final AP and AUROC, monitored retention losses, lost/gained counts and proportions, sensitivity, specificity and flag rate; final macro-AP averages all declared class columns equally. Thus five external classes yield the fixed-five-class macro-AP. If a class has no positive observations its AP is undefined; it is not silently omitted from the macro average.
- `paired_metrics.csv` contains C−A final capability/workpoint differences, A−C retention benefits, A−C lost-positive proportions and A−C macro-AP cost, with paired percentile 95% CIs. Lost/gained proportions use **all observed positive records** as denominator. Net sensitivity is `(gained−lost)/all positives`. All supplied outcomes, including negative effects, are written. Identical A/C run IDs give exactly zero differences wherever the underlying metric is defined; undefined points/draws remain NaN and are not counted as valid zeros.
- `paired_seed_summary.csv` gives means and **sample SD (`ddof=1`) across the supplied training seeds**, separately from patient CIs. A one-seed SD is blank/NaN. Undefined seed values propagate to mean/SD rather than being dropped.
- `label_support.csv` gives class/view support. `config.json` records the input mapping; `input_identity.json` records input hashes and bootstrap populations. Probability metrics and differences use fractions, so multiply by 100 for percentages or percentage-point differences; lost/gained counts remain record counts.

The thresholds in the example are illustrative placeholders, not the paper's frozen values. Replace them with your actual frozen internal-development thresholds.

Checks cover synthetic aligned predictions, ties, masked labels, shared patients, identical winners and independent scikit-learn comparisons. The interval calculation also reproduces the saved DINO four-cell bootstrap intervals. These checks do not rerun private historical inference or recreate patient predictions from summary tables.
