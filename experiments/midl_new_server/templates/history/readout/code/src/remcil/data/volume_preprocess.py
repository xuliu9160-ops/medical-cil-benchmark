"""WP-7 -- turning a CT-RATE NIfTI into the frozen 112x112x112 input tensor.

Four things happen here, in this order, and the order is the contract:

1. **Orientation is made canonical** before anything else looks at an axis.
   Every later step names axes ("the peripheral band of an axial slice", "crop
   the superior-inferior extent"), so a volume whose axes are permuted or
   flipped would silently get a different transform. Canonicalisation is by the
   affine, never by the array shape.
2. **The HU floor is applied**, and what it clamped is *measured*.
3. **Resample, then deterministic pad/crop** -- in that order, as brief §WP-7
   requires. Resampling after cropping would make the physical size of a voxel
   depend on how much of the patient was in the field of view.
4. **int16**, because the values are Hounsfield units and Hounsfield units are
   integers with a range that fits.

**No window clamp is applied anywhere in this module.** Windowing is a
runtime-configurable transform (DM-007 R2); baking it into a cache is
irreversible and would violate brief §3.

**No step here reads a label**, and no crop is driven by a finding. The body
bounding box in :func:`body_bounding_box` thresholds on intensity alone -- it
cannot know what the volume is a picture of.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .volume_qc import AIR_HU

#: DM-007 R5. A single floor for every vendor, justified as **confound removal**:
#: untreated, the out-of-field padding is a constant border whose value is
#: decided by the scanner manufacturer, and manufacturer correlates with site,
#: site with case mix, case mix with prevalence. That is a shortcut to the label
#: with no anatomy in it. Physical fidelity is *not* the argument -- real air
#: noise dips to about -1030, so the floor does move a few genuine voxels.
HU_FLOOR = -1024.0

#: intensity above which a voxel is treated as "inside the patient" for the
#: label-free body bounding box. Air is -1000, lung parenchyma about -800, fat
#: about -100; -300 sits in the empty part of the histogram between lung and
#: soft tissue and is deliberately not tuned per volume.
BODY_THRESHOLD_HU = -300.0


class VolumePreprocessError(ValueError):
    """Raised when a volume cannot be prepared without guessing."""


@dataclass(frozen=True)
class ClampReport:
    """What the HU floor actually did to this volume (DM-007 R6).

    Recorded per volume because without it "we removed the vendor watermark" is
    an assertion rather than a measurement. A 30% clamped fraction is padding; a
    0.01% fraction is noise; a clamped-value histogram that is not one constant
    is neither, and wants looking at.
    """

    floor: float
    total_voxels: int
    clamped_voxels: int
    #: histogram of the values that were clamped, {stored value: count}
    clamped_values: Dict[int, int] = field(default_factory=dict)
    #: share of clamped voxels within N in-plane voxels of the array edge, {N: share}
    near_edge_share: Dict[int, float] = field(default_factory=dict)
    #: median in-plane distance of a clamped voxel to the nearest array edge
    median_edge_distance: Optional[float] = None

    @property
    def clamped_fraction(self) -> float:
        return self.clamped_voxels / self.total_voxels if self.total_voxels else 0.0

    @property
    def is_single_valued(self) -> bool:
        """True when everything clamped shared one value, i.e. plain padding."""
        return len(self.clamped_values) <= 1

    def to_dict(self) -> dict:
        return {
            "floor": self.floor,
            "total_voxels": self.total_voxels,
            "clamped_voxels": self.clamped_voxels,
            "clamped_fraction": round(self.clamped_fraction, 8),
            "clamped_values": {
                str(k): v for k, v in sorted(self.clamped_values.items())
            },
            "single_valued": self.is_single_valued,
            "near_edge_share": {
                str(k): v for k, v in sorted(self.near_edge_share.items())
            },
            "median_edge_distance": self.median_edge_distance,
        }


@dataclass(frozen=True)
class Canonical:
    """A volume in a named, checked orientation."""

    #: axes are (superior-inferior, anterior-posterior, left-right)
    array: np.ndarray
    #: millimetres per voxel along the same three axes
    spacing: Tuple[float, float, float]
    #: the orientation code the file arrived in, kept for the QC record
    original_orientation: str


def canonicalise(image) -> Canonical:
    """Reorient a nibabel image to (S, A, R) and report the spacing.

    Uses ``nibabel.as_closest_canonical`` to reach RAS+, then transposes so that
    axis 0 indexes axial slices from inferior to superior. Doing this by the
    affine rather than by shape is the whole point: two CT-RATE volumes with the
    same array shape can disagree about which axis is which, and a shape-based
    guess would be right most of the time, which is the worst failure mode
    available.
    """
    import nibabel

    canonical = nibabel.as_closest_canonical(image)
    array = np.asanyarray(canonical.dataobj)
    if array.ndim != 3:
        raise VolumePreprocessError(f"expected 3 dimensions, got {array.shape}")
    zooms = canonical.header.get_zooms()[:3]
    # RAS+ array axes are (R, A, S); we want (S, A, R).
    array = np.transpose(array, (2, 1, 0))
    spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
    if any(value <= 0 or not np.isfinite(value) for value in spacing):
        raise VolumePreprocessError(f"non-physical voxel spacing {spacing}")
    return Canonical(
        array=array,
        spacing=spacing,
        original_orientation="".join(nibabel.aff2axcodes(image.affine)),
    )


#: distances (in-plane voxels from the array edge) reported for clamped voxels
EDGE_DISTANCE_BINS = (4, 8, 16, 32)


def _edge_distance_map(rows: int, cols: int) -> np.ndarray:
    """In-plane distance of each (A, R) position to the nearest array edge."""
    r = np.minimum(np.arange(rows), rows - 1 - np.arange(rows))
    c = np.minimum(np.arange(cols), cols - 1 - np.arange(cols))
    return np.minimum(r[:, None], c[None, :])


def _edge_distance_stats(below: np.ndarray) -> Tuple[Dict[int, float], Optional[float]]:
    """Where the clamped voxels sit relative to the edge of the field.

    This is what separates the two things a sub-floor value can be:

    * **out-of-field padding**, which lives outside the reconstruction circle and
      therefore hugs the edges and corners of every slice, and
    * **noise below air**, which is scattered inside the reconstructed field.

    They deserve different sentences in the dataset card, and until now the card
    could only say "values below -1024" without saying which. A distance-to-edge
    histogram settles it, costs one 2D map per volume, and needs no connected
    components.

    The count is accumulated over the slice axis first, so the histogram is built
    from a (A, R) grid rather than from every clamped voxel individually -- a
    volume can hold tens of millions of them.
    """
    total = int(below.sum())
    if total == 0:
        return {}, None
    per_position = below.sum(axis=0).astype(np.int64)
    distance = _edge_distance_map(below.shape[1], below.shape[2])
    counts = np.bincount(distance.ravel(), weights=per_position.ravel())
    cumulative = np.cumsum(counts)
    shares = {
        int(n): round(float(cumulative[min(n, len(cumulative) - 1)] / total), 6)
        for n in EDGE_DISTANCE_BINS
    }
    half = cumulative.searchsorted(total / 2.0)
    return shares, float(min(half, len(counts) - 1))


def apply_hu_floor(
    array: np.ndarray, floor: float = HU_FLOOR
) -> Tuple[np.ndarray, ClampReport]:
    """Clamp from below and report exactly what was clamped."""
    below = array < floor
    clamped = array[below]
    values, counts = (
        np.unique(np.rint(clamped).astype(np.int64), return_counts=True)
        if clamped.size
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    )
    shares, median_distance = _edge_distance_stats(below)
    report = ClampReport(
        floor=float(floor),
        total_voxels=int(array.size),
        clamped_voxels=int(below.sum()),
        clamped_values={int(v): int(c) for v, c in zip(values, counts, strict=True)},
        near_edge_share=shares,
        median_edge_distance=median_distance,
    )
    return np.maximum(array, floor), report


@dataclass(frozen=True)
class BodyBox:
    """The label-free body bounding box, with the numbers needed to audit it."""

    slices: Tuple[slice, slice, slice]
    #: physical extent of the box, mm, along (S, A, R)
    extent_mm: Tuple[float, float, float]
    #: physical extent of the whole acquired volume, mm, along (S, A, R)
    source_extent_mm: Tuple[float, float, float]
    #: share of voxels inside the box that the mask called body
    fill: float
    #: axes on which the box reaches the edge of the acquired volume
    touches_edge: Tuple[bool, bool, bool]

    @property
    def verdict(self) -> str:
        """Physical plausibility, pre-registered bounds, no percentile tuning.

        A percentile rule would flag a fixed share of scans whatever the data
        looked like, which is not a check. These are bounds on an adult thorax,
        chosen before the distribution was examined and wide enough that a
        normal scan cannot trip them.
        """
        superior, anterior, right = self.extent_mm
        if not 100.0 <= superior <= 900.0:
            return "implausible_superior_inferior_extent"
        if not 120.0 <= anterior <= 420.0:
            return "implausible_anterior_posterior_extent"
        if not 180.0 <= right <= 600.0:
            return "implausible_left_right_extent"
        # The scanner table enters the field of view from behind. If the mask
        # still spans the whole anterior-posterior extent of the acquisition
        # after the largest-component step, the table was most likely in contact
        # with the patient and got kept.
        if (
            self.touches_edge[1]
            and self.extent_mm[1] >= 0.99 * self.source_extent_mm[1]
        ):
            return "box_spans_full_anterior_posterior_field"
        return "pass"

    @property
    def air_fraction(self) -> float:
        """Share of the box the mask called **not** body: ``1 - fill``.

        Recorded per row (manifest column 33) rather than argued about. Three of
        the 94 rehearsal volumes sat near 0.5 here while passing every extent
        bound -- arms at the sides is the obvious candidate and it was **not**
        confirmed, so nothing is inferred from the number here. Extrapolated the
        tail is ~3.2% of the corpus, which is too large to leave as a remark in a
        memo and too small to characterise on n=3.

        The fill policy moves this statistic and nothing else: hole filling
        closes interior voids, and an interior void cannot push the bounding box
        outward, so :attr:`slices` -- the only thing that reaches the tensor --
        is invariant to it. Filling is done per **axial** slice (the S axis of
        the (S, A, R) canonical array); a 3D fill would close the trachea.
        """
        return 1.0 - self.fill

    def to_dict(self) -> dict:
        return {
            "box": [[s.start, s.stop] for s in self.slices],
            "extent_mm": [round(v, 1) for v in self.extent_mm],
            "source_extent_mm": [round(v, 1) for v in self.source_extent_mm],
            "fill": round(self.fill, 5),
            "air_fraction": round(self.air_fraction, 5),
            "hole_fill_plane": "axial",
            "touches_edge": list(self.touches_edge),
            "verdict": self.verdict,
        }


def body_mask(array: np.ndarray, threshold: float = BODY_THRESHOLD_HU) -> np.ndarray:
    """Deterministic, table-resistant body mask (DM-009 requirement 2).

    **Fixed HU threshold, then the largest connected component, then hole
    filling** -- pinned in that order, with no per-volume adaptation, so two runs
    on the same voxels produce the same mask forever.

    The threshold alone is not enough and that is the whole reason for the other
    two steps. CT-RATE acquisitions routinely include the **scanner table** in
    the field of view, and the table top and mattress sit well above -300 HU. A
    naive threshold therefore produces a mask that reaches down and back into the
    table, and a bounding box computed from it is inflated posteriorly and
    inferiorly -- silently, on a subset of scans, in a direction correlated with
    the scanner. Keeping only the largest connected component drops the table
    whenever it is a separate object.

    **The residual failure mode is stated rather than papered over:** where the
    patient is in physical contact with the mattress, table and body are one
    component and the largest-component step keeps both. That case is caught
    downstream by :attr:`BodyBox.verdict`, which quarantines a box that spans the
    full anterior-posterior field. It is not corrected here, because correcting
    it would need an erosion whose radius is a tuned parameter, and a tuned
    parameter in a label-free mask is how label-dependent behaviour creeps in.

    Hole filling is per axial slice, not 3D. It is the cheaper operation by a
    wide margin and it is the correct one: the holes that matter are lungs and
    airways, which are enclosed within their slice, while a 3D fill would also
    close the trachea at the top of the volume, which is genuinely open.

    Threshold on intensity only. This function cannot see a label, a report or a
    class (brief §WP-7 forbids label-dependent crops).
    """
    from scipy import ndimage

    mask = array > threshold
    if not mask.any():
        return mask
    structure = ndimage.generate_binary_structure(3, 1)  # 6-connectivity
    labels, count = ndimage.label(mask, structure=structure)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(sizes.argmax())
    del labels
    for index in range(mask.shape[0]):
        mask[index] = ndimage.binary_fill_holes(mask[index])
    return mask


def body_bounding_box(
    array: np.ndarray,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    threshold: float = BODY_THRESHOLD_HU,
    margin: int = 2,
    mask: Optional[np.ndarray] = None,
) -> BodyBox:
    """Tightest box containing the body mask, with its physical extent.

    Returns the full extent along any axis where the mask is empty, rather than
    an empty box -- a volume with no soft tissue at all is a data problem for the
    caller to see, not something to silently reduce to nothing.
    """
    if mask is None:
        mask = body_mask(array, threshold)
    slices, extents, touches = [], [], []
    for axis in range(3):
        others = tuple(i for i in range(3) if i != axis)
        present = np.where(mask.any(axis=others))[0]
        if present.size == 0:
            low, high = 0, array.shape[axis]
        else:
            low = max(int(present[0]) - margin, 0)
            high = min(int(present[-1]) + 1 + margin, array.shape[axis])
        slices.append(slice(low, high))
        extents.append((high - low) * float(spacing[axis]))
        touches.append(low == 0 and high == array.shape[axis])
    box = tuple(slices)
    inside = mask[box]
    return BodyBox(
        slices=box,  # type: ignore[arg-type]
        extent_mm=tuple(extents),  # type: ignore[arg-type]
        source_extent_mm=tuple(
            size * float(step) for size, step in zip(array.shape, spacing, strict=True)
        ),  # type: ignore[arg-type]
        fill=float(inside.sum()) / max(inside.size, 1),
        touches_edge=tuple(touches),  # type: ignore[arg-type]
    )


def resample(
    array: np.ndarray, shape: Sequence[int], mode: str = "trilinear"
) -> np.ndarray:
    """Resample to ``shape`` with a float32 interpolation, returning float32.

    Interpolation happens in float, never in int16: averaging Hounsfield units as
    integers accumulates a bias towards zero that is small per voxel and
    systematic over a volume.
    """
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    resized = torch.nn.functional.interpolate(
        tensor[None, None],
        size=tuple(int(v) for v in shape),
        mode=mode,
        align_corners=False,
    )
    return resized[0, 0].numpy()


def resample_to_spacing(
    array: np.ndarray, spacing: Sequence[float], target: float
) -> np.ndarray:
    """Resample to isotropic ``target`` mm voxels, preserving physical extent."""
    shape = [
        max(int(round(size * source / target)), 1)
        for size, source in zip(array.shape, spacing, strict=True)
    ]
    return resample(array, shape)


def pad_or_crop(
    array: np.ndarray, shape: Sequence[int], fill: float = AIR_HU
) -> np.ndarray:
    """Centre the volume in ``shape``, padding with air and cropping centrally.

    Deterministic: no random offset, no "pad the larger side first". Padding with
    air rather than zero matters -- zero is water, and a border of water around
    a chest is an anatomically false structure that a network can key on.
    """
    out = np.full(tuple(int(v) for v in shape), fill, dtype=array.dtype)
    src_slices, dst_slices = [], []
    for axis, target in enumerate(shape):
        source = array.shape[axis]
        target = int(target)
        if source >= target:
            start = (source - target) // 2
            src_slices.append(slice(start, start + target))
            dst_slices.append(slice(0, target))
        else:
            start = (target - source) // 2
            src_slices.append(slice(0, source))
            dst_slices.append(slice(start, start + source))
    out[tuple(dst_slices)] = array[tuple(src_slices)]
    return out


def to_int16(array: np.ndarray) -> np.ndarray:
    """Round to int16 after asserting the values fit.

    Hounsfield units for a chest CT live roughly in [-1024, 3071]; anything
    outside int16 means the pipeline produced something that is not HU, and that
    must raise rather than wrap around silently.
    """
    lo, hi = float(array.min()), float(array.max())
    if lo < np.iinfo(np.int16).min or hi > np.iinfo(np.int16).max:
        raise VolumePreprocessError(
            f"values [{lo}, {hi}] do not fit in int16; this is not a Hounsfield "
            "volume and must not be cached as one"
        )
    return np.rint(array).astype(np.int16)


@dataclass(frozen=True)
class InputConfig:
    """One candidate input configuration for the WP-7 comparison.

    The output shape is **not** a free parameter: brief §1.3 freezes the 3D
    tokenizer at 112x112x112 with 16x16x16 patches. What the candidates actually
    differ in is *which cubic millimetres of the patient those 112 samples span*
    -- which is the substantive choice, and the one that "just make it fit in
    VRAM" would skip over.
    """

    name: str
    shape: Tuple[int, int, int] = (112, 112, 112)
    #: None = fit the whole (possibly cropped) volume into `shape` by resizing;
    #: a number = resample to that isotropic spacing, then pad/crop to `shape`
    isotropic_mm: Optional[float] = None
    #: crop to the label-free body bounding box before resampling
    crop_to_body: bool = False
    hu_floor: float = HU_FLOOR
    description: str = ""


def prepare(
    canonical: Canonical,
    config: InputConfig,
    box: Optional[BodyBox] = None,
) -> Tuple[np.ndarray, dict]:
    """Run one candidate configuration end to end. Returns (int16 volume, record).

    The record carries the **normalisation factors** -- the source voxel spacing
    and the measured physical extent of the body box, both in mm. They cost
    nothing to keep and they are what turns "the network cannot learn absolute
    size" from an objection into a falsifiable claim: with the factors on the
    row, a later analysis can ask directly whether Lymphadenopathy's AP varies
    with them. Throwing that information away irreversibly is the actual error;
    resampling away the metric scale while recording it is not.
    """
    array = np.asarray(canonical.array, dtype=np.float32)
    floored, clamp = apply_hu_floor(array, config.hu_floor)
    spacing = canonical.spacing

    # The mask is the expensive step (about 4 s on a 303x512x512 volume), and it
    # does not depend on the candidate, so a caller comparing several candidates
    # on one volume passes it in once.
    if box is None:
        box = body_bounding_box(floored, spacing)
    if config.crop_to_body:
        floored = floored[box.slices]
        kept = float(floored.size) / max(array.size, 1)
    else:
        kept = 1.0

    if config.isotropic_mm is None:
        prepared = resample(floored, config.shape)
        effective = tuple(
            round(size * step / target, 4)
            for size, step, target in zip(
                floored.shape, spacing, config.shape, strict=True
            )
        )
        cropped_physically = False
    else:
        resampled = resample_to_spacing(floored, spacing, config.isotropic_mm)
        prepared = pad_or_crop(resampled, config.shape, fill=config.hu_floor)
        effective = (config.isotropic_mm,) * 3
        cropped_physically = any(
            got > want for got, want in zip(resampled.shape, config.shape, strict=True)
        )

    record = {
        "config": config.name,
        "original_orientation": canonical.original_orientation,
        "source_shape": list(canonical.array.shape),
        "source_spacing_mm": [round(v, 4) for v in spacing],
        "source_extent_mm": [
            round(size * step, 1)
            for size, step in zip(canonical.array.shape, spacing, strict=True)
        ],
        "body_box": box.to_dict(),
        "body_box_verdict": box.verdict,
        "body_extent_mm": [round(v, 1) for v in box.extent_mm],
        "body_box_air_fraction": round(box.air_fraction, 5),
        "voxels_kept_after_body_crop": round(kept, 6),
        # mm per output voxel along each axis: the normalisation factor itself
        "effective_voxel_mm": list(effective),
        "physically_cropped": cropped_physically,
        "clamp": clamp.to_dict(),
    }
    return to_int16(prepared), record


@dataclass(frozen=True)
class OrientationCheck:
    """A physical test that the canonical axes mean what they are named.

    Visual inspection is mandatory (brief §WP-7) and is not sufficient on its
    own: an upside-down volume is perfectly self-consistent, a thumbnail is
    small, and 28,104 scans is more than anyone will look at. So the axis order
    is *also* asserted against anatomy that cannot move:

    * **the vertebral column is posterior.** It is the densest structure in a
      thoracic slice, so the centroid of bone-density voxels must sit at a lower
      anterior-posterior coordinate than the centroid of the body as a whole.

    The check is deliberately one-sided: it catches a flipped or transposed
    anterior-posterior axis, which is the failure that changes what the network
    sees. Left-right cannot be verified this way with any confidence -- situs
    inversus exists, the liver's dominance is slice-dependent, and a test that is
    right 95% of the time is worse than no test because it teaches you to ignore
    it.
    """

    bone_centroid: Optional[float]
    body_centroid: Optional[float]
    bone_voxels: int
    #: per-slice votes, "pass"/"fail", in slice order
    votes: Tuple[str, ...] = ()

    @property
    def verdict(self) -> str:
        if not self.votes:
            return "undefined"
        passes = sum(vote == "pass" for vote in self.votes)
        return "pass" if passes * 2 > len(self.votes) else "fail"

    @property
    def unanimous(self) -> bool:
        return len(set(self.votes)) == 1


def check_orientation(
    array: np.ndarray,
    bone_hu: float = 300.0,
    body_hu: float = BODY_THRESHOLD_HU,
    slices: int = 5,
) -> OrientationCheck:
    """Assert the anterior-posterior axis of an (S, A, R) volume, from anatomy.

    Votes over several slices spread through the central half rather than
    trusting the middle one. A single mid-slice is not reliable here: CT-RATE
    scan ranges run from 203 mm to 700 mm of the body, so the middle slice of a
    long scan can land in the abdomen, where contrast-enhanced liver and aorta
    can outweigh the vertebra and flip the centroid. A majority over five slices
    costs nothing and removes that failure mode.

    It is still a **screen, not a gate**. A minority of real scans will trip it,
    and a flagged volume belongs in front of a human, not in a bin.
    """
    if array.ndim != 3:
        raise VolumePreprocessError(f"expected a 3D volume, got {array.shape}")
    depth = array.shape[0]
    positions = np.linspace(0.3, 0.7, slices) * depth
    votes, bones, bodies, counted = [], [], [], 0
    for position in positions:
        plane = array[min(int(position), depth - 1)]
        bone = np.argwhere(plane > bone_hu)
        body = np.argwhere(plane > body_hu)
        if bone.shape[0] < 50 or body.shape[0] < 50:
            continue
        bone_c = float(bone[:, 0].mean() / plane.shape[0])
        body_c = float(body[:, 0].mean() / plane.shape[0])
        votes.append("pass" if bone_c < body_c else "fail")
        bones.append(bone_c)
        bodies.append(body_c)
        counted += int(bone.shape[0])
    if not votes:
        return OrientationCheck(None, None, 0, ())
    return OrientationCheck(
        bone_centroid=float(np.mean(bones)),
        body_centroid=float(np.mean(bodies)),
        bone_voxels=counted,
        votes=tuple(votes),
    )
