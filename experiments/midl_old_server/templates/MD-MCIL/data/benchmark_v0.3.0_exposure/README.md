# P-Exposure v0.3.0

Compiled from frozen v0.2.0. Patient assignments, selected native CXR/CT objects,
original valid labels, preprocessing and fixed dev/silver-test cohorts are unchanged.
No excluded row is newly included. Zero-current-mask CXR rows in P-Delayed remain
in the original pool, contribute no label gradient, and are counted explicitly.

P-Exposure preserves each original update's TOTAL current sample count, including
short tails. Prefix rounding allocates source counts at 50/50,25/75,75/25,50/50.
Current source losses retain the original valid-label normalization within each
source, combined using the ACTUAL sample fractions. Current-source microbatches
use activation recomputation to preserve one optimizer update without a large CT
graph. Historical replay and CR probes/statistics are counted separately.

P-Delayed retains the original 32/8 source batches and 0.5/0.5 loss weights.
Its policy is source_first_open, NOT strict global introduced_only. See opening.csv.
LwF distills only previously supervised source cells; DER++ stores only source-
visible historical logits. ER never backfills labels. EWC/MAS remain unchanged.

CT body_iso is body-box resizing to a fixed 112 cubed grid, not fixed physical
spacing resampling. No new imaging data, patient movement, or label imputation.
