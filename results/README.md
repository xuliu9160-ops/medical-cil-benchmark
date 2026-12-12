# Paper results

These frozen aggregate measurements and configuration choices support the
[MIDL 2027 submission](../README.md). Scores retain their exported precision.
The historical export identifier `3.4` appears in [manifest.json](manifest.json)
and in the replay report's `paper_version` field.

From the repository root, with Python 3.9 or newer and no installed packages:

```bash
python scripts/reproduce.py --output /tmp/medical-cil-results
```

The output directory must be new. The command writes recomputed CSV tables and a
`verification.json` report; it leaves these inputs unchanged.

| Directory | Contents |
| --- | --- |
| `selection/` | All 93 candidate development scores, 60 rule decisions for 30 problems, source-balanced AP choices and internal costs. `pool_stage_metrics.csv` supplies class/source/stage aggregates for the 60 pool configurations; `order_initialization_endpoints.csv` supplies the additional conditions. |
| `thresholds/` | CXR and CT confusion counts, fixed/updated thresholds, paired contrasts, stored patient intervals and seed summaries. |
| `benchmarks/` | Original and pretrained-method summaries, 288 pretrained first/final cell measurements, protocols and nine-stage results. |
| `external/` | External discrimination, paired intervals, five-finding costs, balanced-AP consequences and Figure 4 points. |

The replay independently selects from development scores, rebuilds pool mAP and
source-balanced AP and AUROC from class/source measurements, checks all seven
criteria, and computes the 30-problem summary from the chosen test endpoints. It
also checks CXR/CT operating points and policy contrasts from confusion counts,
and pretrained four-cell losses from first/final AUROC.

Expected core outputs are 19/30 average-choice test losses above 5 pp, 26 feasible
constrained choices with 1/26 above 5 pp, and a mean 5.25 pp loss reduction at a
0.43 pp mAP cost over feasible problems. These are descriptive summaries of
overlapping problems, not independent trials.

`expected_summary.json` and `expected_criteria.json` are manuscript reference
values checked **after** recomputation. They are not selection inputs. Other
supporting summaries are included for inspection; the command does not rebuild
every manuscript table or figure.

Units are fractions unless a column ends in `_pp` or `_pct`, or the file is a
manuscript summary JSON (percent/pp). `selection/problems.csv` uses percent/pp;
`selection/candidates.csv` and `selection/decisions.csv` use fractions. Counts,
sample SD across training seeds, and patient-bootstrap intervals are distinct.
`A` is maximum development mAP, `C` is the constrained choice, and `B` is maximum
source-balanced AP. `F` retains the first-stage threshold; `U` changes only the
final-model threshold using internal development predictions.

This replay does not reconstruct training, patient-level ranks, threshold fitting
or bootstrap CI bounds from aggregate tables. CI point estimates and draw-count
consistency are checked against the stored intervals. To calculate new paired
intervals from authorized predictions, use [the analysis tools](../experiments/retention_analysis/README.md).

[manifest.json](manifest.json) records the relative original source, SHA256 and
size of each byte-identical copy. Layout data, duplicate numerical files and
typeset table bodies are omitted.
