"""``python -m remcil.cli.run`` -- run one baseline over one protocol.

The command line is deliberately thin. Everything that defines an experiment
lives in files:

* ``--plan`` names a run plan (protocol + optimizer + schedule + seeds + data);
* ``--method`` names a method config, whose own ``method`` field selects the
  adapter.

The only command-line overrides are the three things that are properties of
*this invocation* rather than of the experiment -- ``--run-id``,
``--output-dir`` and ``--device``. Everything else must be edited in a file and
can therefore be committed, diffed and cited. One plan file is meant to be used
verbatim for all six baselines, which is what makes "the only free variable is
the method" a checkable claim rather than a promise: the runs then share a
``config_sha256``, and the cross-method tests assert exactly that.

``--device`` is an override but not a free one: it is part of the config
fingerprint, because results are not bit-comparable across devices and a table
that mixed them should not look like a table of identically configured runs.

Two guards, because the expensive mistakes here are silent ones:

* re-running into an output directory whose manifest records a **different**
  config or method is refused unless ``--force``. Sweeping six methods into one
  directory by forgetting ``--run-id`` would otherwise overwrite the previous
  result with something that still looks like a complete run.
* ``--dry-run`` resolves and prints everything -- protocol hash, config hash,
  head sizes, the method's declared mechanisms -- and writes nothing, so a
  sweep can be validated before it is launched.

Resume is the default (a crashed run continues from its last epoch boundary);
``--no-resume`` starts the stage over.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from remcil.cli.registry import RegistryError, build_method, describe_methods
from remcil.training.runner import RunnerError, RunPlan

EXIT_OK = 0
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m remcil.cli.run",
        description="Run one MD-MCIL baseline over one protocol.",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        help="run plan JSON (protocol, optimizer, schedule, seeds, data)",
    )
    parser.add_argument(
        "--method",
        type=Path,
        help="method config JSON; its own 'method' field selects the adapter",
    )
    parser.add_argument("--run-id", help="override the plan's run_id")
    parser.add_argument("--output-dir", help="override the plan's output_dir", type=str)
    parser.add_argument(
        "--device",
        help="override the plan's device; note this changes the config fingerprint",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore any resume checkpoint and start each stage from its beginning",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve and print the run without training or writing anything",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="run even if the output directory holds a different run",
    )
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="list the registered baselines and exit",
    )
    return parser


def _resolve_plan(plan: RunPlan, args) -> RunPlan:
    overrides = {}
    if args.run_id:
        overrides["run_id"] = args.run_id
    if args.output_dir:
        overrides["output_dir"] = args.output_dir
    if args.device:
        overrides["device"] = args.device
    if not overrides:
        return plan
    # `base_dir` must survive the override, or relative paths in the `data`
    # block would resolve against the wrong directory as soon as a caller
    # passed --run-id.
    return RunPlan(
        spec=plan.spec,
        config=dataclasses.replace(plan.config, **overrides),
        data=plan.data,
        protocol_path=plan.protocol_path,
        base_dir=plan.base_dir,
    )


def _existing_manifest(plan: RunPlan) -> Optional[dict]:
    path = Path(plan.config.output_dir) / plan.config.run_id / "run_manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _conflicts(manifest: dict, plan: RunPlan, method_name: str) -> List[str]:
    """What about an existing run at this path disagrees with this one."""
    problems = []
    previous_config = manifest.get("config_sha256")
    if previous_config and previous_config != plan.config.config_sha256:
        problems.append(
            f"config_sha256 {previous_config} != {plan.config.config_sha256}"
        )
    previous_method = manifest.get("method_name") or (
        manifest.get("method", {}) or {}
    ).get("name")
    if previous_method and previous_method != method_name:
        problems.append(f"method {previous_method!r} != {method_name!r}")
    previous_protocol = manifest.get("protocol_sha256")
    if previous_protocol and previous_protocol != plan.spec.protocol_sha256:
        problems.append(
            f"protocol_sha256 {previous_protocol} != {plan.spec.protocol_sha256}"
        )
    return problems


def _summary(plan: RunPlan, method, entry) -> str:
    spec = plan.spec
    described = method.describe()
    mechanisms = [
        flag.removeprefix("uses_").replace("_", " ")
        for flag in (
            "uses_replay",
            "uses_teacher",
            "uses_parameter_importance",
            "uses_stored_logits",
        )
        if described.get(flag)
    ]
    lines = [
        f"protocol        {spec.protocol_id} v{spec.protocol_version}",
        f"protocol sha    {spec.protocol_sha256}",
        f"stages          {', '.join(spec.stage_names)}",
        "head sizes      "
        + " -> ".join(str(spec.cumulative_head_size(s)) for s in spec.stage_names),
        f"sources         {', '.join(spec.source_names)}",
        "",
        f"method          {entry.name}  ({entry.summary})",
        f"mechanisms      {', '.join(mechanisms) if mechanisms else 'none (control)'}",
        f"hyperparameters {json.dumps(described.get('hyperparameters', {}), sort_keys=True)}",
        "",
        f"run id          {plan.config.run_id}",
        f"output          {Path(plan.config.output_dir) / plan.config.run_id}",
        f"device          {plan.config.device}",
        f"epochs/stage    {plan.config.epochs_per_stage}",
        f"batch size      {plan.config.batch_size}",
        f"config sha      {plan.config.config_sha256}",
        f"data            {plan.data.get('provider')}",
    ]
    return "\n".join(lines)


def _metrics(payload) -> str:
    """The four headline numbers, plus forgetting and the two per-source scores."""
    out = ""
    for label, key in (
        ("mAUPRC", "cumulative_mauprc"),
        ("old", "old_mauprc"),
        ("new", "new_mauprc"),
        ("shared", "shared_mauprc"),
        ("forgetting", "average_forgetting"),
    ):
        value = payload.get(key)
        if value is not None:
            out += f" {label}={value:.4f}"
    per_source = payload.get("per_source_mauprc") or {}
    for source in sorted(per_source):
        if per_source[source] is not None:
            out += f" {source}={per_source[source]:.4f}"
    return out


def _report(result) -> str:
    lines = ["", "stage results:"]
    for stage in result.stages:
        line = (
            f"  {stage.stage:<10} head={stage.head_num_classes:<3} "
            f"steps={stage.optimizer_steps:<5}"
        )
        if stage.evaluation is not None:
            line += _metrics(stage.evaluation.to_dict())
        lines.append(line)

        # the number that says whether this method's hyperparameter is on a
        # sane scale at all -- a mechanism can be "on" and still contribute
        # 1e-4 of the loss (D-D12)
        ratios = [
            s.regularization_ratio
            for s in stage.epoch_summaries
            if s.regularization_ratio is not None
        ]
        if ratios:
            lines.append(
                f"  {'':<10} regularization/current = {sum(ratios) / len(ratios):.3e}"
            )
        if stage.dev_evaluation is not None:
            lines.append(f"  {'':<10} dev:" + _metrics(stage.dev_evaluation.to_dict()))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_methods:
        print(describe_methods())
        return EXIT_OK

    missing = [name for name in ("plan", "method") if getattr(args, name) is None]
    if missing:
        parser.error(
            "the following arguments are required: "
            + ", ".join(f"--{name}" for name in missing)
        )

    try:
        plan = _resolve_plan(RunPlan.from_json(args.plan), args)
        method, entry = build_method(args.method)
    except (RegistryError, RunnerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    print(_summary(plan, method, entry))

    manifest = _existing_manifest(plan)
    if manifest is not None:
        problems = _conflicts(manifest, plan, entry.name)
        if problems and not args.force:
            print(
                "\nerror: "
                + str(Path(plan.config.output_dir) / plan.config.run_id)
                + " already holds a different run:\n  "
                + "\n  ".join(problems)
                + "\nUse a different --run-id or --output-dir, or --force to "
                "overwrite.",
                file=sys.stderr,
            )
            return EXIT_USAGE
        if not problems:
            print("\nnote: continuing an existing run at this path")

    if args.dry_run:
        print("\ndry run: nothing was written")
        return EXIT_OK

    runner = plan.build_runner(method)
    result = runner.run(allow_resume=not args.no_resume)
    print(_report(result))
    print(f"\nmanifest        {runner.layout.manifest}")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
