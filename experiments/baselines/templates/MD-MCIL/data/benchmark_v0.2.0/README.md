# MD-MCIL benchmark 0.2.0

Four stages from scratch: 6/4/4/4 classes; shared disease global outputs are synchronized across native 2D/3D sources.

Original T0 patients/samples and all dev/silver-test objects are preserved. Remaining train patients are assigned by deterministic train-only positive/negative-count stratification before introduced-only sample filtering. See assignments, training_support and training_budget. Unknown/uncertain semantics, frontal/reconstruction selection and pixel geometry are unchanged.

Existing v0.1.1 pixel caches remain dependencies and must be kept; supplemental CXR caches are versioned separately. No new data download. Known absent/truncated files are excluded under the new assignment and counted by stage. Expert test is auxiliary only; its prior semantic mapping limitation remains.

Ten CT-anchor epochs do not imply ten CXR traversals. Four/three-stage comparisons also change class grouping and source exposures. Formal results require a separate clean code and run freeze.
