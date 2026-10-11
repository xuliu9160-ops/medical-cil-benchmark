"""Evaluate fixed cumulative checkpoints without invoking any training method."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from remcil.training.runner import RunPlan, _write_json
from remcil.training.checkpoint import load_checkpoint
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.artifacts import save_predictions
from remcil.evaluation.stage_report import evaluate_stage
from remcil.training.provenance import check_identity, environment, git_state, validate_freeze


def _check_formal_checkpoint(plan, provenance):
    if not provenance or provenance.get("run_tier") != "formal":
        raise ValueError("formal evaluation requires formal checkpoint provenance")
    for key, expected in (("run_id", plan.config.run_id),
                          ("protocol_sha256", plan.spec.protocol_sha256),
                          ("common_config_sha256", plan.config.config_sha256),
                          ("data_config", plan.data)):
        if provenance.get(key) != expected:
            raise ValueError(f"formal evaluation plan mismatch: {key}")
    current = git_state()
    if current["dirty"] or current["commit"] != provenance["git"]["commit"]:
        raise ValueError("formal evaluation must use the clean frozen code release")
    validate_freeze(plan.config.release_freeze, provenance)


def evaluate_checkpoints(plan, run_directory, output_directory, split="test"):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("distributed evaluation is not implemented; use one process")
    provider = plan.build_provider()
    if plan.config.run_tier == "formal":
        provider.assert_formal_ready()
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    history, reports = [], []
    identity = None
    _write_json(output / "evaluation_provenance.json", {"git": git_state(), "environment": environment(),
                "common_config": plan.config.to_dict(), "data_config": plan.data, "split": split,
                "protocol_sha256": plan.spec.protocol_sha256, "run_directory": str(run_directory)})
    for stage in plan.spec.stage_names:
        checkpoint = Path(run_directory) / "checkpoints" / f"canonical_{stage}.pt"
        loaded = load_checkpoint(checkpoint, plan.spec, expected_kind="canonical", expected_stage=stage)
        if plan.config.run_tier == "formal":
            _check_formal_checkpoint(plan, loaded.run_provenance)
            if identity is not None:
                check_identity(identity, loaded.run_provenance)
            identity = loaded.run_provenance
        model = loaded.model.to(plan.config.device)
        loaders = provider.eval_loaders(stage) if split == "test" else provider.dev_loaders(stage)
        predictions = collect_stage_predictions(model, plan.spec, loaders, stage)
        details = save_predictions(predictions, plan.spec, output / f"{split}_{stage}.parquet", split)
        _write_json(output / f"{split}_{stage}_per_class.json", details)
        report = evaluate_stage(plan.spec, stage, predictions, history=history)
        history.append(report.history_entry())
        payload = {**report.to_dict(), "checkpoint": str(checkpoint),
                   "checkpoint_model_sha256": loaded.model_state_sha256,
                   "protocol_sha256": plan.spec.protocol_sha256,
                   "checkpoint_run_provenance": loaded.run_provenance}
        _write_json(output / f"{split}_{stage}_summary.json", payload)
        reports.append(report)
        del model, loaded
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--run-directory", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--split", choices=["test", "dev"], default="test")
    args = parser.parse_args()
    evaluate_checkpoints(RunPlan.from_json(args.plan), args.run_directory, args.output_directory, args.split)


if __name__ == "__main__":
    main()
