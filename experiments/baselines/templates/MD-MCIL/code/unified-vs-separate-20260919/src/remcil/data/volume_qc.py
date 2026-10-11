"""The air-peak acceptance check: the physical assertion that governs CT intensity.

Every chest CT contains air, and air is **-1000 HU by definition** of the
Hounsfield scale. A correctly scaled chest volume must therefore have an air peak
close to -1000, and one that was not scaled -- or was scaled twice -- cannot.
This is the cheapest physical validation available on this data and it is the
check that separates "the conversion finished" from "the voxel values mean what
we think they mean" (brief §3 law 10, and law 11, which this check is the reason
for).

Two quantities have to be kept apart, and conflating them is exactly what made
the metadata-only reading of DM-007 ambiguous:

* the **out-of-field padding value** -- the integer the vendor writes outside the
  reconstruction circle. It is not air and it is not tissue; it is "no data", it
  is manufacturer-dependent, and because it fills the corners of every slice it
  is the **mode of the whole volume**. A naive mode-based check measures this and
  learns nothing.
* the **air peak** -- real air inside the field of view.

So the check excludes the padding explicitly and then measures the peak in a
peripheral band of the central axial slices, where a chest CT is free air.

**The instrument was wrong from 2026-09-07 to 2026-09-08, and this is what it
got wrong.** The caller identified the padding as ``float(stored.min())``. On
1,339 of 16,558 converted volumes (8.1%) the minimum is a *single voxel* near
the int16 floor -- -28,827 down to -32,768 -- so the -8192 that actually fills
the corners was never excluded and became the mode. On 58 of those the check
returned -8192 as the "air peak" and the row was recorded as an air-peak
failure: a defect in the instrument charged to the volume, and 218 real
failures inflated to 276. The four verdict states that separate those cases
live in ``remcil.data.qc_instrument``; the repair is
:func:`_out_of_field_value`, which identifies the sentinel as the most common
band value that is *not a physical intensity* rather than as the smallest one.
Brief §3 law 16 (a parameter named ``padding`` held the minimum) and law 11
(the assertion was not on the quantity it claimed) in a single line.

**The tolerance is +/-50 HU and it is not tuned to the data.** Air is -1000 by
definition; the band is loose enough to absorb reconstruction-to-reconstruction
variation and tight enough to catch what it exists to catch -- a 7,168 HU offset
and a factor-of-two scaling. The observed median came in at -998/-999, and
tightening the band to match that would be setting a threshold from its own
outcome, which is not a test. The measured distribution is reported *beside* the
declared tolerance, never substituted for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

#: air, by definition of the Hounsfield scale
AIR_HU = -1000.0
#: declared tolerance. Do not narrow this to match an observed distribution.
AIR_TOLERANCE_HU = 50.0
#: fraction of each axial edge treated as the peripheral (free-air) band
PERIPHERAL_BAND = 0.12
#: below this, a stored value is not an intensity. Air is -1000 by definition and
#: the pipeline's own floor (``volume_preprocess.HU_FLOOR``, DM-007) clamps here,
#: so anything at or under it is out-of-field padding or a sentinel *by
#: construction* -- a physical constant, not a threshold fitted to this corpus.
#: The equality with ``HU_FLOOR`` is asserted in the tests rather than imported:
#: ``volume_preprocess`` imports this module, so the dependency runs one way.
OUT_OF_FIELD_FLOOR_HU = -1024.0
#: central fraction of the slice stack used; the extremes clip apex and diaphragm
CENTRAL_SLICES = (0.25, 0.75)


@dataclass(frozen=True)
class AirPeakResult:
    """The verdict plus everything needed to argue with it."""

    #: modal value of the peripheral band, or None if the band held no data
    peak: Optional[float]
    #: voxels the peak was computed from
    band_voxels: int
    #: median of the same band, as a shape check on the peak
    band_median: Optional[float]
    #: the value treated as padding and excluded
    padding: Optional[float]
    tolerance: float
    #: band voxels the padding exclusion removed. A padding value that removes
    #: one voxel is the 2026-09-08 defect made visible: it means the excluded
    #: value was a spike, not the sentinel that fills the corners.
    excluded_voxels: int = 0
    #: the floor below which a value was treated as out-of-field
    floor: float = OUT_OF_FIELD_FLOOR_HU

    @property
    def verdict(self) -> str:
        if self.peak is None:
            return "undefined"
        return "pass" if abs(self.peak - AIR_HU) <= self.tolerance else "fail"

    @property
    def offset(self) -> Optional[float]:
        """Signed distance from -1000, which is what a reader wants to see."""
        return None if self.peak is None else self.peak - AIR_HU


def _out_of_field_value(band: np.ndarray, floor: float) -> Optional[float]:
    """The sentinel to exclude: the modal band value at or below the floor.

    **This is the 2026-09-08 repair.** The caller used to pass
    ``padding=float(stored.min())``, and on 1,339 of 16,558 volumes (8.1%) the
    minimum is a *single voxel* near the int16 floor rather than the sentinel:
    the parameter was named ``padding`` and held the minimum (brief §3 law 16),
    so the -8192 that fills the corners survived and became the mode. On 58 of
    those the returned "air peak" was the padding value itself.

    Two properties make the replacement a criterion rather than a fix aimed at
    58 known rows. It is *absolute* -- ``floor`` is the physical floor of the
    Hounsfield scale as this pipeline clamps it, not a quantile of anything
    (brief §3 law 13). And it is *statable without naming a verdict*: "the most
    common value that is not a physical intensity" is decided before anyone
    knows whether the volume passes.

    Returns ``None`` when the band holds nothing at or below the floor, which is
    a volume with no out-of-field padding in its periphery. Nothing is excluded
    then -- excluding the mode unconditionally would delete the air the check
    exists to measure.
    """
    below = band[band <= floor]
    if below.size == 0:
        return None
    rounded = np.rint(below).astype(np.int64)
    shift = int(rounded.min())
    counts = np.bincount(rounded - shift)
    return float(int(counts.argmax()) + shift)


def air_peak(
    volume: np.ndarray,
    padding: Optional[float] = None,
    tolerance: float = AIR_TOLERANCE_HU,
    slice_axis: int = 2,
    floor: float = OUT_OF_FIELD_FLOOR_HU,
    detect_out_of_field: bool = True,
) -> AirPeakResult:
    """Modal intensity of the peripheral band of the central axial slices.

    ``padding`` is excluded from the band before the mode is taken. Leaving it
    ``None`` detects the sentinel with :func:`_out_of_field_value`; pass a value
    to override that, or ``detect_out_of_field=False`` to measure the band
    as-is, which is only correct on a volume whose padding has already been
    folded into the air floor.

    ``slice_axis`` names the through-plane axis. It defaults to 2 because that is
    NIfTI's native ordering for these volumes; a caller working on a
    already-transposed array must say so, and getting it wrong shows up as a band
    that is anatomy rather than air -- which is a failure, not a silent pass.
    """
    if volume.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {volume.shape}")
    block = np.moveaxis(volume, slice_axis, -1)
    depth = block.shape[-1]
    low = int(depth * CENTRAL_SLICES[0])
    high = max(int(depth * CENTRAL_SLICES[1]), low + 1)
    block = block[:, :, low:high]

    rows, cols = block.shape[0], block.shape[1]
    band_rows = max(int(rows * PERIPHERAL_BAND), 1)
    band_cols = max(int(cols * PERIPHERAL_BAND), 1)
    band = np.concatenate(
        [
            block[:band_rows, :, :].ravel(),
            block[-band_rows:, :, :].ravel(),
            block[:, :band_cols, :].ravel(),
            block[:, -band_cols:, :].ravel(),
        ]
    )
    if padding is None and detect_out_of_field:
        padding = _out_of_field_value(band, floor)
    if padding is not None:
        kept = band[band != padding]
        excluded = int(band.size - kept.size)
        band = kept
    else:
        excluded = 0
    if band.size == 0:
        return AirPeakResult(
            peak=None,
            band_voxels=0,
            band_median=None,
            padding=padding,
            tolerance=tolerance,
            excluded_voxels=excluded,
            floor=floor,
        )

    rounded = np.rint(band).astype(np.int64)
    shift = int(rounded.min())
    counts = np.bincount(rounded - shift)
    peak = float(int(counts.argmax()) + shift)
    return AirPeakResult(
        peak=peak,
        band_voxels=int(band.size),
        band_median=float(np.median(band)),
        padding=padding,
        tolerance=tolerance,
        excluded_voxels=excluded,
        floor=floor,
    )
