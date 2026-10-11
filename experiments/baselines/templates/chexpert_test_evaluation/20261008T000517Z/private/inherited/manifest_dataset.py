"""Datasets that read the frozen benchmark manifests (G1).

The synthetic path proved the training machinery; this is the path that reads
real MIMIC-CXR-JPG images and real CT-RATE volumes. Everything the benchmark
decided in WP-4 through WP-6 arrives here as manifest columns, so this module
makes **no** protocol decisions of its own -- it reads rows, loads pixels, and
refuses to guess.

Three refusals are deliberate and are the reason this module is not shorter:

* **No default HU intercept.** DM-007 established that ``RescaleIntercept`` is
  ``-1024`` for Philips/PNMS/``SIEMENS`` and ``-8192`` for
  ``Siemens Healthineers``, that the two Siemens strings are different, and that
  two scans disagree *within* the scan. A default would be right 70.8% of the
  time and silently 7,168 HU wrong the rest. So a volume load without an
  intercept table raises.
* **No silent placeholder.** A missing volume can be substituted by a
  deterministic zero tensor -- the CT download is 8.22 TB and still in flight,
  and the interface has to be exercisable before it lands -- but only when the
  caller asks for it, and the substitution is counted and reported so it cannot
  reach a formal run unnoticed.
* **No unstamped preprocessing.** ``preprocessing_id`` defaults to
  ``"PROVISIONAL"`` because WP-7 has not frozen the input geometry. A formal run
  must pass a real one.

The label path re-derives supervision from the protocol via
:mod:`remcil.data.labels` and then **asserts** that the result matches the
manifest's own ``train_supervision_mask``. Two independent implementations of
the same rule agreeing is worth more than either one being trusted; a
disagreement means the manifest and the protocol have drifted apart, which is
exactly the failure that would otherwise surface as an inexplicable metric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from remcil.data.labels import encode_evaluation_labels, encode_sample_labels
from remcil.data.quarantine import (
    BLOCKING_REASONS,
    QC_STATUS_REASONS,
    QuarantineLedger,
)
from remcil.protocol import ProtocolSpec

#: manifest columns this module needs; a manifest missing one of them is a bug
REQUIRED_FIELDS: Tuple[str, ...] = (
    "patient_id",
    "study_id",
    "dicom_id",
    "scan_id",
    "reconstruction_id",
    "raw_path",
    "global_target_vector",
    "source_valid_label_mask",
    "train_supervision_mask",
    "exclusion_reason",
    "stage_id",
)

SUPERVISION_SCOPE = "supervision"
EVALUATION_SCOPE = "evaluation"


class ManifestDatasetError(ValueError):
    """Raised when a manifest row cannot be turned into a sample."""


class MissingIntensityCalibrationError(ManifestDatasetError):
    """Raised when a CT volume is loaded with no rescale intercept available.

    Separate from the generic error because it is the one failure that would
    otherwise be invisible: the tensor would load, training would run, and 29.17%
    of the corpus would sit 7,168 HU away from the rest.
    """


# ---------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ManifestRow:
    """One included manifest row, with the bit strings already decoded."""

    patient_id: str
    study_id: str
    dicom_id: str
    scan_id: str
    reconstruction_id: str
    raw_path: str
    observations: Mapping[str, Optional[int]]
    supervision_bits: str
    stage_id: str
    #: WP-7's cached tensor, relative to the cache root; "" before the backfill
    processed_path: str = ""
    #: sha256 of that file, so the cache cannot drift from the manifest unseen
    processed_checksum: str = ""
    #: WP-7's per-row verdict: "pending" before it runs, then "ok", an advisory
    #: flag, or a blocking status. Carried so the quarantine budget can be
    #: pre-flighted from the manifest without opening a single file.
    qc_status: str = ""

    @property
    def sample_key(self) -> str:
        """The identifier of the *sample*, which is the study or the scan.

        Brief §3 law 2: a reconstruction is not an independent case. So the key
        is the scan on the 3D side and the study on the 2D side, never the
        reconstruction and never the image, even though a row names both.
        """
        return self.scan_id or self.study_id

    @property
    def positive_classes(self) -> Tuple[str, ...]:
        """Classes this row is an *observed* positive for.

        Used by the quarantine ledger's per-class floor: a global loss budget can
        pass while every lost row happened to carry the positives of one scarce
        class, which is the failure the aggregate check cannot see.
        """
        return tuple(name for name, value in self.observations.items() if value == 1)


def decode_observations(
    target_bits: str,
    mask_bits: str,
    classes: Sequence[str],
) -> Dict[str, Optional[int]]:
    """``{class: 1 | 0 | None}`` from a target/mask bit-string pair.

    ``None`` where the mask bit is 0, and that covers **both** an uncertain (-1)
    and a blank source label -- brief §3 law 1 makes them the same thing here,
    and the manifest encoding already collapsed them into mask bit 0.
    """
    if len(target_bits) != len(classes) or len(mask_bits) != len(classes):
        raise ManifestDatasetError(
            f"bit strings are {len(target_bits)}/{len(mask_bits)} wide for "
            f"{len(classes)} classes"
        )
    observations: Dict[str, Optional[int]] = {}
    for name, target, observed in zip(classes, target_bits, mask_bits, strict=True):
        observations[name] = int(target) if observed == "1" else None
    return observations


def rows_from_records(
    records: Sequence[Mapping[str, Any]],
    classes: Sequence[str],
) -> List[ManifestRow]:
    """Included rows only, decoded. Excluded rows are dropped here, once.

    A row is part of the benchmark **iff** ``exclusion_reason`` is empty (§7.1).
    Filtering in one place means no downstream consumer can forget to.
    """
    rows: List[ManifestRow] = []
    for index, record in enumerate(records):
        for field_name in REQUIRED_FIELDS:
            if field_name not in record:
                raise ManifestDatasetError(
                    f"row {index} is missing manifest column {field_name!r}"
                )
        if str(record["exclusion_reason"]):
            continue
        rows.append(
            ManifestRow(
                patient_id=str(record["patient_id"]),
                study_id=str(record["study_id"]),
                dicom_id=str(record["dicom_id"]),
                scan_id=str(record["scan_id"]),
                reconstruction_id=str(record["reconstruction_id"]),
                raw_path=str(record["raw_path"]),
                observations=decode_observations(
                    str(record["global_target_vector"]),
                    str(record["source_valid_label_mask"]),
                    classes,
                ),
                supervision_bits=str(record["train_supervision_mask"]),
                stage_id=str(record["stage_id"]),
                processed_path=str(record.get("processed_path") or ""),
                processed_checksum=str(record.get("processed_checksum") or ""),
                qc_status=str(record.get("qc_status") or ""),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------
#: The 2D geometry constant, ruled 2026-09-08 (freeze report §28.1). Absolute,
#: not tuned: it is the one value under which "the pad is not anatomy" is a
#: statement about the pixels rather than about an intention.
PAD_VALUE = 0


class Letterboxed(NamedTuple):
    """A squared radiograph and the width of the border that squared it."""

    array: Any  # (size, size) uint8 ndarray
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int

    @property
    def pad_pixels(self) -> int:
        return (self.pad_left + self.pad_right + self.pad_top + self.pad_bottom) * len(
            self.array
        ) - (self.pad_left + self.pad_right) * (self.pad_top + self.pad_bottom)


def letterbox_uint8(image, size: int = 224, pad_value: int = PAD_VALUE) -> Letterboxed:
    """PIL "L" image -> square uint8 array, aspect preserved, nothing cropped.

    Candidate C of freeze report §28.1: the aspect ratio is an *inherited*
    property of the acquisition, and squashing it away (candidate A) converts it
    into a distortion of the anatomy that is correlated with AP/PA and cannot be
    measured afterwards. Here it survives as a border of a stated width, which
    can be recorded per row and controlled for.

    **Resize first, then pad -- not pad then resize.** Ruled 2026-09-08, after
    the first wording of the ruling said the opposite and the order was put back
    with a measurement. The difference is not cosmetic: padding in source space
    puts the resampling kernel across the anatomy/border boundary, so the
    constant is mixed into the outermost anatomy pixels and, symmetrically,
    anatomy leaks into the nominal border. Measured on 120 seeded images
    (2026-09-08 17:31):
    pad-then-resize leaves non-zero pixels inside the nominal pad region on
    **107 of 120** images, 3.669% of all pad pixels, reaching one pixel deep;
    resize-then-pad leaves the pad region exactly ``pad_value`` on **113 of
    113** padded images. The two differ by up to **171 grey levels** at the
    boundary. Only this order makes the law 11 assertion absolute instead of
    absolute-except-a-one-pixel-band, and only this order keeps the synthetic
    constant from touching the anatomy at all -- which is the same objection
    that rules out reflection padding, one pixel wide instead of many.

    This is now the ruled order, not a flagged deviation: freeze report §28.2,
    DM-011 §5.
    """
    import numpy as np
    from PIL import Image

    scale = size / max(image.size)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    inner = image.resize((width, height), Image.BILINEAR)
    canvas = Image.new("L", (size, size), pad_value)
    left = (size - width) // 2
    top = (size - height) // 2
    canvas.paste(inner, (left, top))
    array = np.frombuffer(canvas.tobytes(), dtype=np.uint8).reshape(size, size)
    # A copy, because `frombuffer` aliases a buffer PIL owns and will free.
    return Letterboxed(
        array.copy(), left, top, size - width - left, size - height - top
    )


def assert_pad_is_pad(array, pads, pad_value: int) -> int:
    """Brief §3 law 11, on the pixels: the border is the constant, or it is not a border.

    The transform is derived from metadata -- the source's width and height --
    so it owes a data-layer assertion, and this is it. It is absolute, with no
    tolerance and no band, which is only possible because the resize happens
    *before* the pad: pad-then-resize runs the resampling kernel across the
    boundary and leaves the nominal border non-zero on 89% of images. Returns
    the number of padded pixels, which is zero for an already-square source.
    """
    import numpy as np

    left, top, right, bottom = pads
    if not any(pads):
        return 0
    size = array.shape[0]
    mask = np.ones((size, size), dtype=bool)
    mask[top : size - bottom, left : size - right] = False
    offending = int(np.count_nonzero(array[mask] != pad_value))
    if offending:
        raise ValueError(
            f"{offending} of {int(mask.sum())} padded pixels differ from the "
            f"declared pad value {pad_value}; the border is not a border"
        )
    return int(mask.sum())


def decode_radiograph_uint8(path: Path, size: int = 224):
    """JPEG on disk -> ``(size, size)`` uint8 ndarray. The only place 2D pixels are made.

    Pulled out of :class:`Radiograph2DLoader` so the cache builder and the
    loader cannot drift: the cache holds exactly what this returns, and the
    un-cached path calls the same function. A cache that is *almost* what the
    loader would have produced is worse than no cache, because nothing in a
    training run would ever say so.

    ``preprocessing/mimic_2d_v1.yaml`` is the written form of what happens here;
    the digest in `mimic_2d_v1` covers both this module and that file.
    """
    from PIL import Image

    with Image.open(path) as handle:
        # "L" and not "1": the release stores 8-bit grayscale, and mode "1"
        # would binarise it.
        return letterbox_uint8(handle.convert("L"), size).array


@dataclass
class Radiograph2DLoader:
    """MIMIC-CXR-JPG image -> ``[1, size, size]`` float32.

    The release's JPGs are already lossy; re-encoding them would compound that,
    so they are decoded and resampled but never written back (brief §WP-7).
    ``in_channels=1`` in the frozen architecture, so the image stays single
    channel rather than being tiled to three.

    With ``cache_root`` set the loader reads WP-7's cached uint8 array instead
    of the JPEG. The cache holds the *resampled pixels*, not the normalised
    tensor: ``mean`` and ``std`` are declared constants of the training
    configuration rather than properties of the data, and baking them into the
    bytes would both quadruple the cache and make a change to them a
    re-conversion.
    """

    size: int = 224
    mean: float = 0.5
    std: float = 0.25
    resample: str = "bilinear"
    #: root of WP-7's 2D cache. When set, **the cache is authoritative**: see
    #: the comment in ``__call__`` for why this differs from the 3D loader.
    cache_root: Optional[Path] = None
    #: verify each cached array against its manifest sha256 on first read
    verify_processed_checksum: bool = True
    allow_missing: bool = False
    #: counts substituted images; a formal run must see this at zero
    placeholders_served: int = field(default=0, init=False)
    #: set by the dataset, so a substituted image is a *recorded* loss
    ledger: Optional[object] = field(default=None, init=False, repr=False)
    cohort: str = field(default="", init=False, repr=False)

    def __call__(self, root: Path, row: ManifestRow) -> torch.Tensor:
        if self.cache_root is not None:
            # Deliberately unlike Volume3DLoader, which falls back to the NIfTI
            # when ``processed_path`` is empty. Once a 2D cache exists, an empty
            # ``processed_path`` does not mean "not converted yet" -- it means
            # the builder was given this row and could not produce an array for
            # it. Re-reading the JPEG would silently retry a file the builder
            # already failed on and serve it with nothing recorded, which is
            # exactly the quiet under-training brief §3 law 10 exists to stop.
            return self._from_cache(row)
        path = root / row.raw_path
        if not path.is_file():
            return self._unservable(row, "file_absent")
        return self._normalise(decode_radiograph_uint8(path, self.size))

    def _normalise(self, array) -> torch.Tensor:
        tensor = torch.as_tensor(array).reshape(1, self.size, self.size)
        return (tensor.to(torch.float32) / 255.0 - self.mean) / self.std

    def _from_cache(self, row: ManifestRow) -> torch.Tensor:
        """Read the cached uint8 array, checking it is the one declared."""
        import io

        import numpy as np

        if not row.processed_path:
            return self._unservable(row, "file_absent")
        path = Path(self.cache_root) / row.processed_path
        if not path.is_file():
            return self._unservable(row, "file_absent")
        payload = path.read_bytes()
        if self.verify_processed_checksum and row.processed_checksum:
            import hashlib

            digest = hashlib.sha256(payload).hexdigest()
            if digest != row.processed_checksum:
                self._record_loss(row, "checksum_mismatch")
                raise ManifestDatasetError(
                    f"cached image {path.name} has sha256 {digest[:16]}… but the "
                    f"manifest declares {row.processed_checksum[:16]}…; the cache "
                    "and the manifest disagree about what this sample is"
                )
        array = np.load(io.BytesIO(payload), allow_pickle=False)
        if tuple(array.shape) != (self.size, self.size):
            self._record_loss(row, "shape_invalid")
            raise ManifestDatasetError(
                f"cached image {path.name} has shape {tuple(array.shape)}, "
                f"expected {(self.size, self.size)}"
            )
        if array.dtype != np.uint8:
            # Not a quarantine reason: a wrong dtype under a matching checksum
            # indicts the builder, not the row, and quarantining the row would
            # put the blame on the wrong object (brief §3 law 16).
            raise ManifestDatasetError(
                f"cached image {path.name} has dtype {array.dtype}, expected "
                "uint8; the cache was written by the wrong code"
            )
        return self._normalise(array)

    def _unservable(self, row: ManifestRow, reason: str) -> torch.Tensor:
        if not self.allow_missing:
            raise ManifestDatasetError(f"radiograph not on disk: {row.raw_path}")
        self.placeholders_served += 1
        self._record_loss(row, reason)
        return self._placeholder()

    def _placeholder(self) -> torch.Tensor:
        """A deterministic stand-in, in the same units the loader returns.

        Mid-grey before normalisation rather than zeros: a black frame is a
        plausible radiograph and would not look wrong anywhere downstream. This
        is still counted and reported; it is not data.
        """
        grey = torch.full((1, self.size, self.size), 0.5)
        return (grey - self.mean) / self.std

    def _record_loss(self, row: ManifestRow, reason: str) -> None:
        if self.ledger is not None:
            self.ledger.record(self.cohort, reason, row.positive_classes)

    def describe(self) -> Dict[str, Any]:
        return {
            "loader": "Radiograph2DLoader",
            "size": self.size,
            "mean": self.mean,
            "std": self.std,
            "recompresses_source": False,
            "cache_root": str(self.cache_root) if self.cache_root else "",
            "verify_processed_checksum": self.verify_processed_checksum,
            "placeholders_served": self.placeholders_served,
        }


#: the two intensity policies, kept as data rather than as a branch comment
#: because DM-007 was ruled on the second one and the volumes then said the
#: first one is correct.  Both stay implemented so the comparison is measurable.
POLICY_ALREADY_HU = "already_hu"
POLICY_APPLY_INTERCEPT = "apply_intercept"

#: Hounsfield value of air, by definition of the scale
AIR_HU = -1000.0

#: Physical floor of a chest CT in Hounsfield units. Nothing in a thorax reads
#: below roughly -1024; anything that does is out-of-field padding, not tissue.
#: Measured across 119 landed volumes, the padding value takes **17 distinct
#: stored values** in the Siemens Healthineers group alone -- -8192, the int16
#: floor at -32767, and a dozen others -- so a per-vendor lookup does not
#: predict it and a physical floor does.
HU_FLOOR = -1024.0


def blocking_reason_for(row: "ManifestRow") -> Optional[str]:
    """The pre-registered blocking reason this row already declares, if any.

    An empty ``processed_path`` under a configured cache has two very different
    meanings and they must not be merged. If ``qc_status`` names a **blocking**
    reason, WP-7 already ruled on this row: it is quarantined, counted against
    DM-010's budget, and the loader serves a recorded loss. If ``qc_status``
    says nothing of the kind, then nothing anywhere explains why the row has no
    tensor -- the release is simply not bound -- and that is a fault of the run,
    not of the row.

    No new reason is invented here: the vocabulary is
    :data:`remcil.data.quarantine.BLOCKING_REASONS`, and reasons are
    pre-registered (DM-010). Borrowing ``file_absent`` for a row whose file is
    present is the defect freeze report §20.1 records, one layer up.
    """
    reason = QC_STATUS_REASONS.get(row.qc_status)
    return reason if reason in BLOCKING_REASONS else None


@dataclass
class Volume3DLoader:
    """CT-RATE NIfTI -> ``[1, D, H, W]`` float32 in Hounsfield units.

    **The measured finding that decides this.** The ``_fixed`` volumes are
    **already in Hounsfield units**: in every volume inspected, the air peak in
    the peripheral band sits at -1000 or within a voxel of it, and soft tissue
    in the central box sits near 0. What the metadata's manufacturer-dependent
    ``RescaleIntercept`` (-1024 vs -8192) actually corresponds to in these files
    is the **out-of-field padding value** -- the int16 floor the vendor writes
    outside the reconstruction circle. It is the *mode* of the whole volume,
    which is why a metadata-only reading of DM-007 could not distinguish "the
    intercept has not been applied" from "the intercept is the padding value".

    So the hazard DM-007 identified is real and is still manufacturer-dependent
    and still per-reconstruction -- but it is a **padding** hazard, not a rescale
    hazard. Left as stored, 29.17% of the corpus carries a -8192 floor against
    -1024 for the rest: a 7,168-unit outlier that would dominate any
    normalisation and any window, in exactly the population DM-007 flagged.

    ``intensity_policy``:

    * ``"already_hu"`` (default) -- trust the stored HU and raise anything below
      ``hu_floor`` up to it. The out-of-field padding is "no data", not -8192 HU
      of something, and left alone it is a vendor-correlated 7,168-unit spike in
      29.17% of the corpus -- i.e. a manufacturer watermark, and manufacturer
      correlates with site and therefore with prevalence.
    * ``"apply_intercept"`` -- DM-007 as originally ruled. Retained rather than
      deleted because the comparison is the evidence: measured on 119 landed
      volumes, the air peak passes the +-50 HU check **117/119 as stored** and
      **0/119 with the intercept applied**.

    Set ``hu_floor=None`` to disable the clamp and take the stored values
    untouched.

    No window clamp is applied under either policy: windowing is a runtime
    transform (DM-007 R2) and baking it in would be irreversible.
    """

    shape: Tuple[int, int, int] = (112, 112, 112)
    intercepts: Optional[Mapping[str, float]] = None
    #: root of WP-7's processed cache. When set and a row carries a
    #: ``processed_path``, the cached int16 tensor is read instead of the NIfTI.
    #: This is the WP-7 seam -- but it is **not** a seam a row may cross
    #: silently: with a cache configured, an unbound row is refused, never
    #: served from the NIfTI (see ``__call__``).
    cache_root: Optional[Path] = None
    #: explicit opt-in to `whole_resize`, DM-009's rejected candidate. Default
    #: False, and ``ManifestSourceProvider`` does not plumb it through, so the
    #: rejected geometry is unreachable from any run configuration.
    allow_uncached_whole_resize: bool = False
    #: verify each cached tensor against its manifest sha256 on first read
    verify_processed_checksum: bool = True
    allow_missing: bool = False
    intensity_policy: str = POLICY_ALREADY_HU
    air_hu: float = AIR_HU
    hu_floor: Optional[float] = HU_FLOOR
    #: counts substituted volumes; a formal run must see this at zero
    placeholders_served: int = field(default=0, init=False)
    #: set by the dataset so a substituted volume is a *recorded* loss, not a
    #: silent one. Without it, ``allow_missing`` is a way to under-train quietly.
    ledger: Optional[object] = field(default=None, init=False, repr=False)
    cohort: str = field(default="", init=False, repr=False)

    def __post_init__(self):
        if self.intensity_policy not in (POLICY_ALREADY_HU, POLICY_APPLY_INTERCEPT):
            raise ManifestDatasetError(
                f"unknown intensity_policy {self.intensity_policy!r}"
            )

    def __call__(self, root: Path, row: ManifestRow) -> torch.Tensor:
        if self.cache_root is not None:
            # **The fallback is a refusal, ruled 2026-09-08.** Until then this
            # read `cache_root is not None and row.processed_path`, so a row
            # with no `processed_path` fell through to the NIfTI below -- and
            # the NIfTI path is not the same preprocessing. It is a plain
            # trilinear resample of the whole volume: `whole_resize`, DM-009's
            # **rejected** candidate A, with no canonical SAR and no body
            # bounding box. With `processed_path` empty on all 25,692 CT rows of
            # the current release, every 3D sample a run served would come from
            # the rejected geometry while every document said `body_iso`, and
            # nothing anywhere would record the substitution.
            #
            # Same rule as `Radiograph2DLoader` -- and it is that loader's
            # comment this one should have inherited hours earlier. Once a cache
            # is configured, an empty `processed_path` does not mean "not
            # converted yet": it means either a row WP-7 already ruled on, or a
            # release that is not bound. `_from_cache` separates those two
            # instead of serving a different transform under the same name.
            return self._from_cache(row)
        if not self.allow_uncached_whole_resize:
            raise ManifestDatasetError(
                "no volume cache is configured, and the un-cached path applies "
                "`whole_resize` -- the candidate DM-009 rejected (no canonical "
                "SAR, no body bounding box). It stays implemented for the "
                "fixtures and the rehearsal, but it must be asked for by name: "
                "pass allow_uncached_whole_resize=True. No run configuration "
                "reaches it, which is the point."
            )
        path = root / row.raw_path
        if not path.is_file():
            if not self.allow_missing:
                raise ManifestDatasetError(f"volume not on disk: {row.raw_path}")
            self.placeholders_served += 1
            self._record_loss(row, "file_absent")
            return self._placeholder()
        import nibabel

        image = nibabel.load(str(path))
        raw = torch.as_tensor(image.dataobj[...].astype("float32", copy=False))
        if self.intensity_policy == POLICY_APPLY_INTERCEPT:
            hounsfield = raw + self._intercept_for(row)
        elif self.hu_floor is None:
            hounsfield = raw
        else:
            # A physical floor rather than a per-vendor lookup: the padding
            # value is not predictable from the metadata (17 distinct stored
            # minima in the -8192 group), but "below -1024 HU is not tissue" is
            # true regardless of vendor.  Real air noise dips to about -1030, so
            # this moves genuine voxels by at most a few HU.
            hounsfield = torch.clamp_min(raw, self.hu_floor)
        return self._resample(hounsfield)

    def _intercept_for(self, row: ManifestRow) -> float:
        """The per-reconstruction value, used only by ``apply_intercept``.

        Kept per-reconstruction because DM-007 R1's reasoning still holds for
        whatever the value is used for: ``SIEMENS`` and ``Siemens Healthineers``
        are different strings, and 2 scans disagree within the scan.
        """
        if self.intercepts is None:
            raise MissingIntensityCalibrationError(
                "no RescaleIntercept table supplied; the CT-RATE value is "
                "manufacturer-dependent (-1024 vs -8192), `SIEMENS` and "
                "`Siemens Healthineers` are different strings, and 2 scans "
                "disagree within the scan, so a default would be wrong for "
                "29.17% of the corpus (DM-007)"
            )
        try:
            return float(self.intercepts[row.reconstruction_id])
        except KeyError as error:
            raise MissingIntensityCalibrationError(
                f"no RescaleIntercept for reconstruction {row.reconstruction_id!r}"
            ) from error

    def _resample(self, volume: torch.Tensor) -> torch.Tensor:
        """Trilinear resample of the whole volume -- this is ``whole_resize``.

        **Superseded as the input geometry.** The paragraph that used to stand
        here argued for resample-with-no-crop as the right choice; DM-009 then
        ruled `body_iso` (canonical SAR, then the label-free body bounding box,
        then resample), because a pure whole-volume resample makes the physical
        voxel size vary from patient to patient and bakes field-of-view --
        vendor -- site -- prevalence into the image scale. The argument was left
        in place after the ruling went the other way, which is how this path
        went on quietly serving the rejected candidate; it is corrected rather
        than deleted so the reversal is visible (freeze report §29.2).

        The function stays because the fixtures and the rehearsal need a path
        that reads a NIfTI, and it is reachable only via
        ``allow_uncached_whole_resize``.
        """
        while volume.ndim < 3:
            volume = volume.unsqueeze(0)
        resized = torch.nn.functional.interpolate(
            volume[None, None].to(torch.float32),
            size=self.shape,
            mode="trilinear",
            align_corners=False,
        )
        return resized[0]

    def _placeholder(self) -> torch.Tensor:
        """A deterministic stand-in for a volume that has not downloaded yet.

        Air rather than zeros: -1000 HU is what an empty chest CT would read, so
        a placeholder that leaked into a real computation would at least be
        physically coherent instead of looking like water. It is still counted
        and reported; it is not data.
        """
        return torch.full((1, *self.shape), self.air_hu, dtype=torch.float32)

    def describe(self) -> Dict[str, Any]:
        return {
            "loader": "Volume3DLoader",
            "shape": list(self.shape),
            "intensity_policy": self.intensity_policy,
            "air_hu": self.air_hu,
            "hu_floor": self.hu_floor,
            "hu_intercept_table": self.intercepts is not None,
            "window_clamp_applied": False,
            "allow_missing": self.allow_missing,
            "placeholders_served": self.placeholders_served,
            "cache_root": None if self.cache_root is None else str(self.cache_root),
            "verify_processed_checksum": self.verify_processed_checksum,
            # In the run manifest, so "which geometry did this run actually
            # serve" is a recorded field rather than an inference from configs.
            "allow_uncached_whole_resize": self.allow_uncached_whole_resize,
            "input_geometry": (
                "body_iso_cache"
                if self.cache_root is not None
                else ("whole_resize" if self.allow_uncached_whole_resize else "refused")
            ),
        }

    def _from_cache(self, row: ManifestRow) -> torch.Tensor:
        """Read WP-7's cached int16 tensor, checking it is the one declared.

        The checksum is verified rather than trusted. A cache is a second copy
        of the data, and a second copy that nobody checks is a way for a run to
        train on a stale tensor while the manifest says otherwise.
        """
        import numpy as np

        if not row.processed_path:
            reason = blocking_reason_for(row)
            if reason is None:
                raise ManifestDatasetError(
                    f"row {row.sample_key} has no processed_path and its "
                    f"qc_status ({row.qc_status!r}) gives no blocking reason. "
                    "Under a configured cache that is an unbound release, not a "
                    "quarantined row, and it is refused rather than served: the "
                    "un-cached path applies `whole_resize`, the geometry DM-009 "
                    "rejected, and substituting it here would change what the "
                    "run trains on with nothing recording it. Run the WP-7 "
                    "backfill, or quarantine the row with a reason."
                )
            return self._unservable(row, reason)
        path = Path(self.cache_root) / row.processed_path
        if not path.is_file():
            if not self.allow_missing:
                raise ManifestDatasetError(f"cached volume not on disk: {path.name}")
            self.placeholders_served += 1
            self._record_loss(row, "file_absent")
            return self._placeholder()
        payload = path.read_bytes()
        if self.verify_processed_checksum and row.processed_checksum:
            import hashlib

            digest = hashlib.sha256(payload).hexdigest()
            if digest != row.processed_checksum:
                self._record_loss(row, "checksum_mismatch")
                raise ManifestDatasetError(
                    f"cached volume {path.name} has sha256 {digest[:16]}… but the "
                    f"manifest declares {row.processed_checksum[:16]}…; the cache "
                    "and the manifest disagree about what this sample is"
                )
        import io

        array = np.load(io.BytesIO(payload), allow_pickle=False)
        if tuple(array.shape) != tuple(self.shape):
            self._record_loss(row, "shape_invalid")
            raise ManifestDatasetError(
                f"cached volume {path.name} has shape {tuple(array.shape)}, "
                f"expected {tuple(self.shape)}"
            )
        return torch.as_tensor(array.astype("float32", copy=False))[None]

    def _unservable(self, row: ManifestRow, reason: str) -> torch.Tensor:
        """A row WP-7 already ruled unusable: counted, never quietly replaced."""
        if not self.allow_missing:
            raise ManifestDatasetError(
                f"volume {row.sample_key} is quarantined ({reason}) and "
                "allow_missing is False"
            )
        self.placeholders_served += 1
        self._record_loss(row, reason)
        return self._placeholder()

    def _record_loss(self, row, reason: str) -> None:
        """Route an unservable row into the quarantine ledger (brief §3 law 10).

        A placeholder that nobody counts is the failure mode the ledger exists
        for: the run completes, the number looks fine, and it was computed on
        less data than the manifest declares.
        """
        if self.ledger is not None:
            self.ledger.record(self.cohort, reason, row.positive_classes)


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
class ManifestSourceDataset(Dataset):
    """One source, one stage, one split, read from one manifest.

    Emits exactly the sample dict the synthetic path emits, so the runner, the
    engine and every method see no difference between synthetic and real data:
    ``x``, ``target``, ``valid_label_mask``, ``sample_id``, ``patient_id``,
    ``study_id``, ``source``, ``source_stage``, ``split``.
    """

    def __init__(
        self,
        spec: ProtocolSpec,
        stage: str,
        source: str,
        rows: Sequence[ManifestRow],
        root: Path,
        loader,
        split: str,
        scope: str = SUPERVISION_SCOPE,
        verify_supervision_mask: bool = True,
        ledger: Optional[QuarantineLedger] = None,
        cohort: str = "",
    ):
        if scope not in (SUPERVISION_SCOPE, EVALUATION_SCOPE):
            raise ManifestDatasetError(f"unknown scope {scope!r}")
        self.spec = spec
        self.stage = spec.get_stage(stage)
        self.source = spec.get_source(source)
        self.rows = list(rows)
        self.root = Path(root)
        self.loader = loader
        self.split = split
        self.scope = scope
        self.verify_supervision_mask = verify_supervision_mask
        self.cohort = cohort or f"{source}_{stage.lower()}_{split}"
        # One ledger for every way a row can be declared and not served. It is
        # attached to the loader too, because the loader is where a missing file
        # is discovered and a placeholder would otherwise be substituted with
        # nobody counting (brief §3 law 10).
        self.ledger = ledger if ledger is not None else QuarantineLedger()
        for target in (self.loader,):
            if hasattr(target, "ledger"):
                target.ledger = self.ledger
                target.cohort = self.cohort
        if not self.rows:
            raise ManifestDatasetError(
                f"no included rows for {source} at {stage} ({split}); an empty "
                "training pool is a protocol error, not an empty epoch"
            )

    def declare(self) -> None:
        """Tell the ledger how many rows, and how many positives, this cohort has.

        Called by whoever owns the ledger, before iteration. Separate from
        ``__init__`` so that several datasets can share one ledger and each
        declares itself into it.
        """
        positives: Dict[str, int] = {}
        for row in self.rows:
            for name in row.positive_classes:
                positives[name] = positives.get(name, 0) + 1
        self.ledger.declare(self.cohort, len(self.rows), positives)

    @property
    def ndim(self) -> int:
        return int(self.source.tensor_rank)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.rows[index]
        if self.scope == SUPERVISION_SCOPE:
            encoded = encode_sample_labels(
                self.spec, self.stage, self.source, row.observations
            )
            if self.verify_supervision_mask:
                self._check_mask_agreement(row, encoded.valid_label_mask)
        else:
            encoded = encode_evaluation_labels(
                self.spec, self.stage, self.source, row.observations
            )
        return {
            "x": self.loader(self.root, row),
            "target": encoded.target,
            "valid_label_mask": encoded.valid_label_mask,
            "sample_id": row.sample_key,
            "patient_id": row.patient_id,
            "study_id": row.study_id,
            "source": self.source.name,
            "source_stage": self.stage.name,
            "split": self.split,
        }

    def _check_mask_agreement(self, row: ManifestRow, mask: torch.Tensor) -> None:
        """The manifest and the protocol must agree about what is supervised.

        The manifest builder computed ``source_valid_label_mask ∩ domain``
        independently of :mod:`remcil.data.labels`. If the two ever disagree,
        one of them is wrong and the resulting loss would be quietly taken over
        the wrong classes.
        """
        from_protocol = "".join("1" if bit else "0" for bit in mask.tolist())
        if from_protocol != row.supervision_bits:
            raise ManifestDatasetError(
                "supervision mask disagreement between manifest and protocol "
                f"for stage {self.stage.name} source {self.source.name}: "
                f"manifest {row.supervision_bits} vs protocol {from_protocol}"
            )

    def patient_ids(self) -> Tuple[str, ...]:
        """Every patient in this dataset, for leakage checks and bootstrap."""
        return tuple(row.patient_id for row in self.rows)

    def describe(self) -> Dict[str, Any]:
        loader_info = self.loader.describe() if hasattr(self.loader, "describe") else {}
        distinct_patients = len(set(self.patient_ids()))
        distinct_samples = len({row.sample_key for row in self.rows})
        return {
            "rows": len(self.rows),
            "distinct_samples": distinct_samples,
            "distinct_patients": distinct_patients,
            "rows_per_patient": (
                round(len(self.rows) / distinct_patients, 4)
                if distinct_patients
                else math.nan
            ),
            "stage": self.stage.name,
            "source": self.source.name,
            "split": self.split,
            "scope": self.scope,
            "root": str(self.root),
            **loader_info,
        }
