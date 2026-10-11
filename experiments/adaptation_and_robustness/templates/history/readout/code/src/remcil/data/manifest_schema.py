"""The manifest column contract (brief §7.1) and its encodings.

A manifest row is one **image** on the 2D side and one **reconstruction** on the
3D side -- the finest unit the release ships -- even though the *sample* unit is
the study and the scan respectively. That is deliberate: §7.1 requires that an
image or reconstruction which was not selected is **not deleted** but carried
with an ``exclusion_reason``. A row is part of the benchmark iff its
``exclusion_reason`` is empty.

**Label vectors are fixed-width strings, not lists.** An 18-character string of
``0``/``1`` in the protocol's ``global_classes`` order survives CSV, Parquet, a
text diff and a human's eye identically, and it cannot silently reorder itself
the way a list column can when a reader changes. The cost is that a consumer
must index it; the benefit is that the manifest hash means what it says.

**Target and mask never share a column** (brief §3). ``global_target_vector``
carries the value, and the mask columns carry whether that value is evidence.
Where a mask bit is 0 the target bit is written ``0`` and means nothing -- an
uncertain (-1) CheXpert label and an explicit negative are therefore
indistinguishable in the target column and distinguishable only via the mask,
which is the correct way round: nothing downstream can mistake one for the other
without first ignoring the mask.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

#: brief §7.1, in order. This tuple is the contract; a builder that emits a
#: different set of columns is a bug, not a variant.
MANIFEST_COLUMNS: tuple[str, ...] = (
    "benchmark_version",
    "protocol_id",
    "source_dataset",
    "source_version",
    "native_dimension",
    "patient_id",
    "study_id",
    "dicom_id",
    "scan_id",
    "reconstruction_id",
    "raw_path",
    "processed_path",
    "official_split",
    "benchmark_split",
    "stage_id",
    "global_target_vector",
    "source_valid_label_mask",
    "introduced_label_mask",
    "train_supervision_mask",
    "shared_class_mask",
    "label_source",
    "label_version",
    "selected_view",
    "selected_reconstruction",
    "qc_status",
    "exclusion_reason",
    "preprocessing_id",
    "raw_checksum",
    "processed_checksum",
    # Appended 2026-09-07 by ruling, after §7.1's 29. The air-peak check that
    # overturned DM-007 is a per-volume physical assertion, and a per-volume
    # result belongs on the per-volume row rather than in a side file that can
    # drift away from the manifest it describes. Empty until WP-7 runs it;
    # "pass"/"fail" afterwards, and "n/a" on every 2D row.
    "hu_air_peak_qc",
    # Appended 2026-09-07 with the DM-009 ruling. `body_iso` resamples every scan
    # to one tensor shape, so the physical size of a voxel stops being visible to
    # the network. These two columns keep what the resampling discards: the
    # source voxel spacing and the measured physical extent of the body box, both
    # "S|A|R" in millimetres. Per-axis normalisation factor = body_extent_mm/112.
    # They cost nothing and they turn "the network cannot learn absolute size"
    # from an objection into a falsifiable claim -- a later analysis can ask
    # directly whether Lymphadenopathy's AP varies with them. Discarding the
    # information irreversibly would have been the actual error.
    "source_spacing_mm",
    "body_extent_mm",
    # Appended 2026-09-07 by ruling. Three of the 94 rehearsal volumes were about
    # half air inside a body box that passed its plausibility check; arms at the
    # sides is the obvious candidate and it was not confirmed. Extrapolated the
    # tail is ~3.2% of the corpus, too large to leave as a remark in a memo.
    # Recording it per row -- the move R1 made for the normalisation factors --
    # turns an unexplained tail into a query someone can run later against
    # outcomes, without characterising it now on n=3.
    #
    # Definition: the share of voxels inside the body bounding box that the mask
    # called **not** body, i.e. 1 - BodyBox.fill. Hole filling is done per
    # **axial** slice (the S axis of the (S, A, R) canonical array), so it closes
    # the interior and leaves the trachea alone. The bounding box is invariant to
    # hole filling -- holes are interior and cannot push the box outward -- so
    # this column is the only thing the fill policy moves; the geometry that
    # enters the tensor does not depend on it.
    "body_box_air_fraction",
)

#: the §7.1 columns as originally written, kept so the amendment stays visible
BRIEF_7_1_COLUMNS: tuple[str, ...] = MANIFEST_COLUMNS[:29]

#: columns WP-7 fills in later; empty is legal now and illegal at the freeze gate
DEFERRED_COLUMNS: tuple[str, ...] = (
    "processed_path",
    "preprocessing_id",
    "processed_checksum",
    "hu_air_peak_qc",
    "source_spacing_mm",
    "body_extent_mm",
    "body_box_air_fraction",
)

#: legal values of ``hu_air_peak_qc``; "" only before WP-7 has run
AIR_PEAK_QC_VALUES: frozenset[str] = frozenset({"", "pass", "fail", "n/a"})

#: **Pre-registered whitelist of the columns WP-7's bulk conversion may change.**
#:
#: Committed *before* the conversion runs, and that ordering is the whole point.
#: The plan was to convert, re-freeze, and assert "only the deferred columns
#: changed" -- but if the list of deferred columns were written after the
#: conversion, it would be a list copied from the observed diff being used to
#: check that diff. The assertion would pass by construction and prove nothing.
#: So the list is fixed here first, and :func:`assert_only_backfill_changed`
#: checks the conversion against *this constant*, not against what happened.
#:
#: Anything absent from this tuple must come out of the conversion bit-identical.
#: Two entries are not in :data:`DEFERRED_COLUMNS` and are called out because
#: they are the ones a careless reading would miss:
#:
#: * ``qc_status`` -- WP-7 turns "pending" into a verdict, so it changes on every
#:   row. Omitting it would have made the assertion fail on the first run and
#:   invited someone to widen the list *after* seeing the failure, which is the
#:   same circularity by a slower route.
#: * ``raw_checksum`` -- empty for CT-RATE today because the volumes are still
#:   arriving. It is allowed to be **filled** and never to be **edited**; see the
#:   fill-only rule in :func:`assert_only_backfill_changed`.
WP7_BACKFILL_COLUMNS: tuple[str, ...] = (
    "processed_path",
    "processed_checksum",
    "preprocessing_id",
    "hu_air_peak_qc",
    "source_spacing_mm",
    "body_extent_mm",
    "body_box_air_fraction",
    "qc_status",
    "raw_checksum",
)

#: separator for the three-axis physical columns (31-32), in (S, A, R) order
AXIS_SEPARATOR = "|"


def format_axis_triple(values: Sequence[float]) -> str:
    """``[303.0, 301.3, 420.3]`` -> ``"303|301.3|420.3"``, in (S, A, R) order.

    Columns 31 and 32 are declared as pipe-joined ``"S|A|R"`` strings in
    millimetres, for the same reason the label vectors are fixed-width strings
    rather than lists: a delimited triple survives CSV, Parquet, a text diff and
    a human's eye identically, and cannot silently reorder itself.

    The formatter is here rather than in the conversion script because the
    *contract* is here. A converter that wrote ``"[303.0, 301.3, 420.3]"`` would
    still round-trip through a CSV and would still look like data, while meaning
    something the column does not declare (brief §3 law 16).
    """
    if len(values) != 3:
        raise ManifestSchemaError(f"expected three axis values, got {values!r}")
    return AXIS_SEPARATOR.join(f"{float(v):.4g}" for v in values)


def parse_axis_triple(text: str) -> tuple[float, float, float]:
    """The inverse, so a later analysis can read the normalisation factors back."""
    parts = str(text).split(AXIS_SEPARATOR)
    if len(parts) != 3:
        raise ManifestSchemaError(f"not an S|A|R triple: {text!r}")
    return tuple(float(part) for part in parts)  # type: ignore[return-value]


#: columns that may only go from empty to a value, never from one value to another
FILL_ONLY_COLUMNS: tuple[str, ...] = ("raw_checksum",)


#: The five columns that together identify a manifest row.
#:
#: One tuple, used in two places that must agree: the backfill check matches rows
#: on it, and :func:`sidecar_row_key` builds a join key out of it. A 2D row has an
#: empty ``reconstruction_id`` and a 3D row an empty ``dicom_id``, so the five
#: together are unique across both sides of the corpus while neither is alone.
ROW_IDENTITY_COLUMNS: tuple[str, ...] = (
    "source_dataset",
    "patient_id",
    "study_id",
    "dicom_id",
    "reconstruction_id",
)

#: **The manifest column set closes after WP-7's bulk-conversion re-freeze.**
#:
#: Ruled 2026-09-07. Columns 30-33 were added in two re-freezes on consecutive
#: days, each one correct in procedure -- prove the widened files are the frozen
#: ones, assert the pre-existing columns bit-identical including row order, then
#: write -- and that is exactly why the rule is needed: a procedure cheap enough
#: to repeat is a procedure that will be repeated, and a binding that is re-frozen
#: whenever someone has a good idea is not a binding.
#:
#: Every later QC quantity goes into a **sidecar keyed by row identity** instead:
#: a separate Parquet under ``<benchmark>/qc_sidecars/<name>.parquet`` carrying
#: :func:`sidecar_row_key` plus its own columns. It joins onto the manifest, it
#: costs nothing, and it moves neither the manifest hash nor ``data_binding``.
#: The manifest answers "what is in the benchmark"; a sidecar answers "what did we
#: later measure about it", and only the first needs to be frozen.
QC_SIDECAR_DIRNAME = "qc_sidecars"


def sidecar_row_key(row: Mapping[str, object]) -> str:
    """Join key for a post-closure QC sidecar: the identity columns, pipe-joined.

    Deliberately not a hash. A key a human can read is a key whose mismatch is
    diagnosable, and these five fields are already in the manifest the sidecar
    sits beside, so hashing them would hide nothing that is not already there.
    """
    missing = [name for name in ROW_IDENTITY_COLUMNS if name not in row]
    if missing:
        raise ManifestSchemaError(f"row is missing identity columns: {missing}")
    return AXIS_SEPARATOR.join(str(row[name] or "") for name in ROW_IDENTITY_COLUMNS)


def assert_only_backfill_changed(
    before: Sequence[Mapping[str, object]],
    after: Sequence[Mapping[str, object]],
    allowed: Sequence[str] = WP7_BACKFILL_COLUMNS,
) -> dict:
    """Check a backfilled manifest against the **pre-registered** whitelist.

    Raises :class:`ManifestSchemaError` on the first violation rather than
    returning a report of them, because a manifest that changed a column it was
    not allowed to change is not a manifest with a finding -- it is one that
    cannot be used.

    Three things are checked, and the third is the one that catches a re-derived
    cohort rather than a backfill:

    1. the row count is unchanged;
    2. row *order* is unchanged, matched on the identity columns, so a stable
       sort that silently reordered would be caught;
    3. every column outside ``allowed`` is bit-identical, and every
       :data:`FILL_ONLY_COLUMNS` entry only went from empty to a value.

    Returns a report-safe summary: which allowed columns actually changed, and
    on how many rows. No identifier appears in it (brief §11).
    """
    if len(before) != len(after):
        raise ManifestSchemaError(
            f"row count changed during backfill: {len(before)} -> {len(after)}; "
            "a backfill adds no rows and removes none"
        )
    allowed_set = set(allowed)
    unknown = allowed_set - set(MANIFEST_COLUMNS)
    if unknown:
        raise ManifestSchemaError(f"whitelist names unknown columns: {sorted(unknown)}")
    changed: dict[str, int] = {}
    for index, (old, new) in enumerate(zip(before, after, strict=True)):
        for column in ROW_IDENTITY_COLUMNS:
            if old.get(column) != new.get(column):
                raise ManifestSchemaError(
                    f"row {index} is not the same row after backfill: "
                    f"{column!r} moved. Row order is part of the contract."
                )
        for column in MANIFEST_COLUMNS:
            if old.get(column) == new.get(column):
                continue
            if column not in allowed_set:
                raise ManifestSchemaError(
                    f"column {column!r} changed on row {index} but is not in the "
                    "pre-registered WP-7 backfill whitelist; the conversion "
                    "altered something it was not permitted to alter"
                )
            if column in FILL_ONLY_COLUMNS and str(old.get(column) or ""):
                raise ManifestSchemaError(
                    f"column {column!r} was overwritten on row {index}; it may "
                    "only be filled from empty, never edited"
                )
            changed[column] = changed.get(column, 0) + 1
    return {
        "rows": len(before),
        "whitelist": list(allowed),
        "columns_changed": dict(sorted(changed.items())),
        "columns_unchanged": [name for name in MANIFEST_COLUMNS if name not in changed],
    }


#: **The three fields that must be identical across every converted volume.**
#:
#: The bulk conversion runs in batches, because volumes arrive over a day and
#: converting the landed ones while the rest download is free wall-clock. The
#: one real risk that batching adds is a **mixed cache**: batch 1 written by one
#: pipeline, batch 2 by another, and nothing in the tensors themselves says
#: which. Brief §3 law 11 says to catch that with an assertion on the product
#: rather than an assumption that nobody changed anything in between.
#:
#: Two of the three are declared versions and one is not, deliberately. A
#: declared version only catches a change whose author remembered to bump it,
#: which is the same assumption wearing a different hat;
#: ``pipeline_code_sha256`` is a digest of the source that decides the bytes, so
#: it moves whether or not anyone meant it to.
CONVERSION_IDENTITY_COLUMNS: tuple[str, ...] = (
    "preprocessing_id",
    "texture_stats_version",
    "pipeline_code_sha256",
)


def assert_uniform_conversion(
    rows: Sequence[Mapping[str, object]],
    cached_ids: Iterable[str] | None = None,
) -> dict:
    """Check that a batched bulk conversion produced **one** cache, not several.

    ``rows`` is the union of every batch sidecar. Four things are checked:

    1. every row carries all of :data:`CONVERSION_IDENTITY_COLUMNS`, non-empty;
    2. each of those columns has exactly **one** distinct value across the union;
    3. a reconstruction appearing in two batches has the same
       ``processed_checksum`` in both -- re-converting is allowed, disagreeing
       about the result is not;
    4. if ``cached_ids`` is given, the sidecar union and the cache directory
       cover **each other exactly**.

    The fourth is the one that catches the failure this function exists for. A
    cached tensor with no sidecar row is not merely undocumented: the conversion
    skips a destination that already exists, so a volume converted by an earlier
    pipeline is silently carried into the manifest, and there is no longer any
    evidence of which pipeline made it. The remedy is to delete that tensor and
    convert it again -- never to narrow the check.

    Returns a report-safe summary. No identifier appears in it (brief §11).
    """
    if not rows:
        raise ManifestSchemaError("no conversion rows: nothing to backfill")
    values: dict[str, set[str]] = {name: set() for name in CONVERSION_IDENTITY_COLUMNS}
    checksums: dict[str, str] = {}
    duplicates = 0
    for index, row in enumerate(rows):
        for name in CONVERSION_IDENTITY_COLUMNS:
            value = str(row.get(name) or "")
            if not value:
                raise ManifestSchemaError(
                    f"conversion row {index} has no {name!r}; a batch that cannot "
                    "say which pipeline produced it cannot be proved uniform"
                )
            values[name].add(value)
        key = str(row.get("reconstruction_id") or "")
        checksum = str(row.get("processed_checksum") or "")
        if key in checksums:
            duplicates += 1
            if checksums[key] != checksum:
                raise ManifestSchemaError(
                    "the same reconstruction was converted twice with different "
                    "results; the cache holds bytes from two pipelines"
                )
        checksums[key] = checksum
    for name, distinct in values.items():
        if len(distinct) != 1:
            raise ManifestSchemaError(
                f"{name!r} is not uniform across the conversion: "
                f"{len(distinct)} distinct values. The cache is mixed. Re-convert "
                "the minority batch; do not relax this check."
            )
    summary = {
        "rows": len(rows),
        "distinct_reconstructions": len(checksums),
        "reconverted_rows": duplicates,
        **{name: sorted(values[name])[0] for name in CONVERSION_IDENTITY_COLUMNS},
    }
    if cached_ids is not None:
        cached = set(cached_ids)
        recorded = set(checksums)
        unrecorded = cached - recorded
        if unrecorded:
            raise ManifestSchemaError(
                f"{len(unrecorded)} cached tensors have no sidecar row, so which "
                "pipeline produced them cannot be established; they would be "
                "skipped as already-cached and carried in unproven. Delete them "
                "and convert again"
            )
        uncached = recorded - cached
        if uncached:
            raise ManifestSchemaError(
                f"{len(uncached)} sidecar rows name a tensor that is not in the "
                "cache; the sidecar describes a cache that does not exist"
            )
        summary["cached_tensors"] = len(cached)
    return summary


class ManifestSchemaError(ValueError):
    """Raised when a manifest does not satisfy the §7.1 contract."""


def encode_bits(values: Iterable[object]) -> str:
    """Render an iterable of truthy/falsy values as a fixed-width bit string."""
    return "".join("1" if bool(value) else "0" for value in values)


def encode_target(values: Mapping[str, object], classes: Sequence[str]) -> str:
    """Target bits in ``classes`` order; anything not exactly 1 becomes ``0``.

    Uncertain (-1) and blank both render ``0`` **and** carry mask bit 0. The
    target value where the mask is 0 is not a claim about the patient, and this
    function refuses to encode it as one by, say, propagating -1 into the string.
    """
    bits = []
    for name in classes:
        value = values.get(name)
        bits.append("1" if value == 1 or value == 1.0 else "0")
    return "".join(bits)


def encode_observed(values: Mapping[str, object], classes: Sequence[str]) -> str:
    """Mask bits: 1 only where the source states an observed 0 or 1.

    Brief §3 law 1. ``-1`` (uncertain) and blank are **both** unobserved, and
    this is the single place that decision is implemented for the manifests.
    """
    bits = []
    for name in classes:
        value = values.get(name)
        observed = value == 0 or value == 1 or value == 0.0 or value == 1.0
        bits.append("1" if observed else "0")
    return "".join(bits)


def intersect_bits(left: str, right: str) -> str:
    """Bitwise AND of two equal-length bit strings."""
    if len(left) != len(right):
        raise ManifestSchemaError(
            f"bit strings of different width: {len(left)} vs {len(right)}"
        )
    return "".join(
        "1" if a == "1" and b == "1" else "0" for a, b in zip(left, right, strict=True)
    )


def validate_columns(columns: Sequence[str]) -> None:
    """Assert the column set is exactly §7.1's, in order."""
    if tuple(columns) != MANIFEST_COLUMNS:
        missing = [name for name in MANIFEST_COLUMNS if name not in columns]
        extra = [name for name in columns if name not in MANIFEST_COLUMNS]
        raise ManifestSchemaError(
            f"manifest columns do not match §7.1: missing={missing} extra={extra} "
            f"(order matters)"
        )


def validate_bit_widths(rows: Iterable[Mapping[str, object]], n_classes: int) -> None:
    """Every bit-string column must be exactly ``n_classes`` wide on every row.

    A short mask is the defect that would silently truncate the class set, so it
    is checked per row rather than per column dtype.
    """
    bit_columns = (
        "global_target_vector",
        "source_valid_label_mask",
        "introduced_label_mask",
        "train_supervision_mask",
        "shared_class_mask",
    )
    for index, row in enumerate(rows):
        for column in bit_columns:
            value = str(row[column])
            if len(value) != n_classes:
                raise ManifestSchemaError(
                    f"row {index}: {column} is {len(value)} bits, want {n_classes}"
                )
            if set(value) - {"0", "1"}:
                raise ManifestSchemaError(
                    f"row {index}: {column} contains a non-bit character"
                )
