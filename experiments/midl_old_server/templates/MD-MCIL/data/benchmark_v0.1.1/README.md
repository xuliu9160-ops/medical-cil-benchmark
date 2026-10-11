# benchmark_v0.1.1

Same frozen ontology, stages, patients and canonical reconstructions as v0.1.0. Expert annotations now come from the declared expert CSV. Ten absent training CXR rows are retained as explicit exclusions, as approved 2026-09-09.

Completed 2D/3D cache pixels are reused without conversion or normalization changes. Independent cache hard links pin inputs outside pilot output directories. CT advisory QC flags and geometry measurements are retained; advisory does not mean exclusion. Original raw data are unchanged. See release_report.json, build_config.json, ct_qc.jsonl and adopted_cache.jsonl.

This data build alone does not authorize a formal run: clean code, final qualification and release freeze are separately required.
