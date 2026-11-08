"""The real-data provider: frozen manifests in, runner-shaped datasets out (G1).

Drop-in for :class:`~remcil.training.data_provider.SyntheticDataProvider`. The
runner, the engine, the losses and every method are unchanged -- which is the
point of the provider seam, and is the only way to know that a difference in
results comes from the data and not from a second code path.

**Manifest names come from the protocol, not from this file.** The names are
``{prefix}_{stage}_train``, ``{prefix}_{stage}_dev`` and the fixed test names,
with ``prefix`` pinned by the brief as ``mimic_*`` for ``native_2d`` and
``ctrate_*`` for ``native_3d``. A name this provider constructs that the
protocol does not declare is an error, not a file to go looking for: the whole
value of ``data_binding`` is that a run's inputs are enumerable from the
protocol alone.

**Two 2D test cohorts, one at a time.** ``mimic_silver_test`` (CheXpert
report-derived, 3,041 studies) and ``mimic_expert_test`` (radiologist-labelled,
596 studies) are both locked test sets, and the provider interface returns one
loader per source. So the cohort is chosen at construction via ``test_cohort``
and a full evaluation runs the provider twice. Averaging them would be wrong --
one is silver and one is gold, and they overlap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from remcil.data.manifest import verify_manifest
from remcil.data.manifest_dataset import (
    POLICY_ALREADY_HU,
    ManifestSourceDataset,
    Radiograph2DLoader,
    Volume3DLoader,
    rows_from_records,
)
from remcil.data.quarantine import (
    QuarantineBudget,
    QuarantineLedger,
    preflight_ledger,
)
from remcil.data.synthetic import build_source_loader
from remcil.protocol import ProtocolSpec
from remcil.training.data_provider import (
    DataProviderError,
    StageDataProvider,
    check_sources,
)

#: brief §170: the manifest prefixes are part of `protocol_sha256`
SOURCE_PREFIX = {"native_2d": "mimic", "native_3d": "ctrate"}
#: the fixed test-manifest names, by source and cohort
TEST_MANIFEST = {
    ("native_2d", "silver"): "mimic_silver_test",
    ("native_2d", "expert"): "mimic_expert_test",
    ("native_3d", "silver"): "ctrate_test",
    ("native_3d", "expert"): "ctrate_test",
}
#: what a formal run must not see in `describe()`
PROVISIONAL_PREPROCESSING = "PROVISIONAL"


class ManifestDataProvider(StageDataProvider):
    """Per-stage datasets and loaders read from the benchmark manifests.

    ``roots`` maps a source name to the directory its ``raw_path`` values are
    relative to. ``hu_intercepts`` is the per-reconstruction
    ``RescaleIntercept`` table required by DM-007; without it no CT volume can
    be loaded, by design.
    """

    name = "manifest"

    def __init__(
        self,
        spec: ProtocolSpec,
        manifest_dir: Path,
        roots: Mapping[str, Path],
        *,
        image_size: int = 224,
        volume_shape: Sequence[int] = (112, 112, 112),
        hu_intercepts: Optional[Path] = None,
        volume_cache_dir: Optional[Path] = None,
        image_cache_dir: Optional[Path] = None,
        allow_missing_volumes: bool = False,
        intensity_policy: str = POLICY_ALREADY_HU,
        eval_batch_size: int = 4,
        test_cohort: str = "silver",
        preprocessing_id: str = PROVISIONAL_PREPROCESSING,
        verify_supervision_mask: bool = True,
        limit_rows: Optional[int] = None,
        quarantine_budget: Optional[QuarantineBudget] = None,
    ):
        check_sources(spec, roots, "roots")
        if test_cohort not in ("silver", "expert"):
            raise DataProviderError(f"unknown test cohort {test_cohort!r}")
        self.spec = spec
        self.manifest_dir = Path(manifest_dir)
        self.roots = {name: Path(path) for name, path in roots.items()}
        self.eval_batch_size = int(eval_batch_size)
        self.test_cohort = test_cohort
        self.preprocessing_id = preprocessing_id
        self.verify_supervision_mask = bool(verify_supervision_mask)
        # Smoke-test escape hatch: truncate every manifest to its first N rows
        # in manifest order (deterministic, since the manifests are
        # byte-reproducible).  It is a formal-run blocker, listed as one, so it
        # cannot silently shrink a real experiment.
        self.limit_rows = None if limit_rows is None else int(limit_rows)

        intercepts: Optional[Dict[str, float]] = None
        if hu_intercepts is not None:
            intercepts = {
                str(key): float(value)
                for key, value in json.loads(Path(hu_intercepts).read_text()).items()
            }
        self._intercept_path = hu_intercepts
        self.loaders = {
            "native_2d": Radiograph2DLoader(
                size=int(image_size),
                cache_root=None if image_cache_dir is None else Path(image_cache_dir),
            ),
            "native_3d": Volume3DLoader(
                shape=tuple(int(value) for value in volume_shape),
                intercepts=intercepts,
                cache_root=None if volume_cache_dir is None else Path(volume_cache_dir),
                allow_missing=bool(allow_missing_volumes),
                intensity_policy=intensity_policy,
            ),
        }
        self._row_cache: Dict[str, list] = {}
        # One ledger for the whole run. Every cohort declares itself into it and
        # every unservable row lands in it, so "how much of the manifest did this
        # run actually see" is a single number the run manifest carries rather
        # than something reconstructed afterwards from logs.
        self.quarantine = QuarantineLedger()
        self.quarantine_budget = quarantine_budget or QuarantineBudget()

    # -- manifests ---------------------------------------------------------
    def _manifest_name(self, source: str, stage: str, split: str) -> str:
        if split == "test":
            name = TEST_MANIFEST[(source, self.test_cohort)]
        else:
            prefix = SOURCE_PREFIX.get(source)
            if prefix is None:
                raise DataProviderError(f"no manifest prefix for source {source!r}")
            name = f"{prefix}_{stage.lower()}_{split}"
        declared = self.spec.data_binding.manifest_sha256
        if name not in declared:
            raise DataProviderError(
                f"manifest {name!r} is not declared in the protocol's "
                f"data_binding; declared: {sorted(declared)}"
            )
        return name

    def _rows(self, name: str) -> list:
        """Included, decoded rows of one manifest. Read once, then cached.

        Parquet is authoritative (§WP-6); the CSV beside it is for humans and is
        never read here.
        """
        if name not in {f"{prefix}_t{i}_{split}" for prefix in ("mimic", "ctrate") for i in range(len(self.spec.stage_names)) for split in ("train", "dev")} and not (getattr(self, "midl_test_authorized", False) and name in {"mimic_silver_test", "ctrate_test"}):
            raise DataProviderError("D-MAS dev-only manifest guard: " + name)
        if name in self._row_cache:
            return self._row_cache[name]
        path = self.manifest_dir / f"{name}.parquet"
        if not path.is_file():
            raise DataProviderError(f"no manifest at {path}")
        import pandas as pd

        verify_manifest(self.spec, name, path)
        frame = pd.read_parquet(path)
        rows = rows_from_records(frame.to_dict("records"), self.spec.global_classes)
        if self.limit_rows is not None:
            rows = rows[: self.limit_rows]
        self._row_cache[name] = rows
        return rows

    def _dataset(
        self, source: str, stage: str, split: str, scope: str
    ) -> ManifestSourceDataset:
        name = self._manifest_name(source, stage, split)
        dataset = ManifestSourceDataset(
            self.spec,
            stage,
            source,
            self._rows(name),
            self.roots[source],
            self.loaders[source],
            split=split,
            scope=scope,
            verify_supervision_mask=self.verify_supervision_mask,
            ledger=self.quarantine,
            cohort=name,
        )
        dataset.declare()
        return dataset

    # -- provider contract -------------------------------------------------
    def train_datasets(self, stage: str) -> Dict[str, ManifestSourceDataset]:
        return {
            source: self._dataset(source, stage, "train", "supervision")
            for source in self.spec.source_names
        }

    def dev_loaders(self, stage: str) -> Dict[str, Any]:
        return self._eval("dev", stage)

    def eval_loaders(self, stage: str) -> Dict[str, Any]:
        if not getattr(self, "midl_test_authorized", False):
            raise DataProviderError("MIDL test requires sealed group authorization")
        return self._eval("test", stage)

    def _eval(self, split: str, stage: str) -> Dict[str, Any]:
        return {
            source: build_source_loader(
                self._dataset(source, stage, split, "evaluation"),
                batch_size=self.eval_batch_size,
                shuffle=False,
            )
            for source in self.spec.source_names
        }

    # -- provenance --------------------------------------------------------
    def has_placeholders(self) -> bool:
        """True once any volume has been served from the placeholder path.

        The formal-run preflight must consult this. A placeholder is physically
        coherent air, which is exactly why it would not announce itself in a
        loss curve.
        """
        return any(getattr(loader, "placeholders_served", 0) for loader in self.loaders.values())

    def preflight_quarantine(self) -> Dict[str, Any]:
        """Check the budget from the manifests **before** the first forward pass.

        Every cohort the protocol declares is enumerated -- train, dev and test
        across all three stages -- and each row's ``qc_status`` is turned into a
        ledger entry. Nothing is decoded and no volume is opened, so this costs
        one Parquet read per manifest, all of which the run is about to do
        anyway. That is the entire argument for it: the manifest already knows
        the answer at second zero, and a ledger accumulated during training only
        reaches its final value at the end of an epoch. A run that will breach
        its ceiling should not discover that on the twelfth epoch.

        Raises :class:`QuarantineError` on a breach. Returns the report,
        including any warning-band lines, otherwise.
        """
        # The cohort list comes from the protocol's own binding rather than from
        # a stage/source/split product: the binding *is* the set of manifests
        # this run is allowed to read, so enumerating it cannot miss one and
        # cannot invent one.
        cohorts: Dict[str, list] = {}
        missing: list[str] = []
        for name in sorted(self.spec.data_binding.manifest_sha256):
            if not name.endswith(("_train", "_dev")):
                continue
            if not (self.manifest_dir / f"{name}.parquet").is_file():
                missing.append(name)
                continue
            cohorts[name] = [
                (row.qc_status, row.positive_classes) for row in self._rows(name)
            ]
        if missing:
            raise DataProviderError(
                "the protocol declares manifests that are not present, so the "
                "budget cannot be pre-flighted over the cohorts this run will "
                f"use: {missing}"
            )
        report = preflight_ledger(cohorts).assert_within(self.quarantine_budget)
        report["cohorts_checked"] = sorted(cohorts)
        return report

    def assert_quarantine_within_budget(self) -> Dict[str, Any]:
        """Hard-fail if this run saw less data than its manifests declare.

        Called at the end of a stage and before any metric is trusted. The
        failure it exists to prevent is not a crash but its absence: a run that
        quietly serves fewer samples still produces a number, and that number is
        then compared with another run whose quiet losses were different.
        """
        return self.quarantine.assert_within(self.quarantine_budget)

    def is_formal_run_ready(self) -> tuple[bool, list[str]]:
        """``(ready, reasons)``. Every reason is a hard blocker, not advice."""
        reasons: list[str] = []
        if self.spec.data_binding.preprocessing_version.upper() in {"PENDING", "PROVISIONAL"}:
            reasons.append("protocol preprocessing_version is not frozen")
        for source, loader in self.loaders.items():
            if loader.cache_root is None:
                reasons.append(f"{source} processed cache is not configured")
        if self.preprocessing_id == PROVISIONAL_PREPROCESSING:
            reasons.append("preprocessing_id is still PROVISIONAL (WP-7 open)")
        loader3d = self.loaders["native_3d"]
        if (
            loader3d.intensity_policy == "apply_intercept"
            and loader3d.intercepts is None
        ):
            reasons.append("apply_intercept policy with no RescaleIntercept table")
        if loader3d.allow_missing:
            reasons.append("allow_missing_volumes is enabled")
        if self.has_placeholders():
            reasons.append("placeholder volumes have been served")
        unfrozen = [
            name
            for name, digest in self.spec.data_binding.manifest_sha256.items()
            if not digest
        ]
        if unfrozen:
            reasons.append(f"{len(unfrozen)} manifest digests are unfrozen")
        if not self.verify_supervision_mask:
            reasons.append("supervision-mask verification is disabled")
        if self.limit_rows is not None:
            reasons.append(f"limit_rows={self.limit_rows} truncates every manifest")
        return (not reasons, reasons)

    def assert_formal_ready(self):
        """Reject incomplete releases before model construction or result writes."""
        ready, reasons = self.is_formal_run_ready()
        if not ready:
            raise DataProviderError("formal admission refused: " + "; ".join(reasons))
        for name in self.spec.data_binding.manifest_sha256:
            rows = self._rows(name)
            source = "native_2d" if name.startswith("mimic_") else "native_3d"
            root = self.loaders[source].cache_root
            for row in rows:
                if not row.processed_path or not row.processed_checksum:
                    raise DataProviderError(f"{name}: included sample lacks processed binding")
                if row.qc_status in {"", "pending", "file_absent", "decode_failure", "shape_invalid", "instrument_invalid"}:
                    raise DataProviderError(f"{name}: unresolved/invalid included sample: {row.qc_status}")
                if not (root / row.processed_path).is_file():
                    raise DataProviderError(f"{name}: bound processed file is absent")
        return True

    def describe(self) -> Dict[str, Any]:
        ready, reasons = self.is_formal_run_ready()
        return {
            "provider": self.name,
            "manifest_dir": str(self.manifest_dir),
            "roots": {name: str(path) for name, path in self.roots.items()},
            "test_cohort": self.test_cohort,
            "eval_batch_size": self.eval_batch_size,
            "preprocessing_id": self.preprocessing_id,
            "hu_intercept_table": (
                str(self._intercept_path) if self._intercept_path else None
            ),
            "verify_supervision_mask": self.verify_supervision_mask,
            "limit_rows": self.limit_rows,
            "formal_run_ready": ready,
            "formal_run_blockers": reasons,
            "loaders": {
                name: loader.describe() for name, loader in self.loaders.items()
            },
            "quarantine": self.quarantine.to_dict(self.quarantine_budget),
        }
