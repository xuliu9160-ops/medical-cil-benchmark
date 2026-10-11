"""Half two of the acquisition-side exposure measurement: texture -> vendor.

**Pre-registered 2026-09-07, before a single volume of the bulk conversion was
converted.** The statistic set, the sampling rule, the masking rule and the
classifier used to read them are all fixed here in advance, because a texture
statistic chosen after seeing which one separates manufacturers best is not a
measurement of exposure -- it is a search for the largest number, and brief §3
law 13 forbids exactly that shape.

Why this exists
---------------
DM-003 §11 records a residual risk with no number on it: the canonical
reconstruction is picked by kernel rank, but "soft tissue" on a Siemens scanner
and "soft tissue" on a PNMS scanner are two vendors' answers to the same request,
not the same filter. That residue is *not* what the 296-scan / 1.34% figure
bounds -- that figure bounds the canonical pick flipping -- and it covers the
whole corpus rather than 1.34% of it. Brief §3 law 12 does not let a measurable
question stay closed behind a derived bound, so it is measured.

The measurement is split because the harm needs two links, and either one being
absent closes the channel:

* ``vendor -> prevalence`` -- measured on metadata alone by
  ``scripts/vendor_prevalence_association.py``.
* ``texture -> vendor`` -- this module, riding along with the conversion.

What is measured, and where
---------------------------
Six statistics, computed twice, on two domains that answer two different
questions:

``native_*``
    on the HU-floored source-resolution array. This is what the reconstruction
    kernel actually stamped on the image.
``tensor_*``
    on the converted 112^3 tensor the model will read. Resampling a 512 x 512
    slice down to 112 is a low-pass filter, and it attenuates precisely the band
    a sharp kernel lives in -- so ``tensor_*`` is expected to be the weaker of
    the two, and the *difference between them is itself the finding*: it says how
    much of the vendor signature the frozen input pipeline removes for free.

Both domains use the same slice rule and the same mask rule, because two numbers
computed differently are not a comparison.

The statistics themselves
-------------------------
All six are in-plane. A CT reconstruction kernel is an in-plane filter; slice
thickness is a different acquisition parameter and is already carried by manifest
column 31. Measuring in 3D would mix the two.

1. ``air_sd`` -- HU standard deviation in air *outside* the body, over voxels
   strictly between the floor and -850 HU. Air contains no anatomy, so this is
   nearly pure reconstruction noise. Excluding the floor value itself matters:
   after DM-007's flooring, the out-of-field padding sits exactly at the floor,
   and including it would measure the padding rather than the noise.
2. ``hf_ratio`` -- variance of ``x - boxmean3x3(x)`` over variance of ``x``,
   inside the body. The share of the image's energy that lives above the 3-pixel
   scale.
3. ``lap_sd`` -- standard deviation of the in-plane 4-neighbour Laplacian inside
   the body. The textbook sharpness statistic, kept because it is the one a
   reader will look for.
4. ``noise_p10`` -- the 10th percentile, over non-overlapping 8x8 in-plane
   patches lying entirely inside the body, of the within-patch standard
   deviation. Taking a low percentile is what makes this a *noise* statistic
   rather than an *anatomy* statistic: the most homogeneous patches in a thorax
   are the ones where what varies is the reconstruction, not the patient.
5. ``acorr_r`` -- lag-1 autocorrelation of the high-pass residual along the R
   axis, inside the body. Kernel sharpness changes the correlation length of the
   noise, and unlike the amplitude statistics it is insensitive to dose.
6. ``soft_tissue_robust_sd`` -- IQR/1.349 of HU over voxels in [0, 100] HU inside
   the body. The clinical "image noise" surrogate. Anatomy-contaminated by
   construction, and included anyway as the one statistic a radiologist would
   have named.

Four of the six measure an **amplitude** (``air_sd``, ``lap_sd``, ``noise_p10``,
``soft_tissue_robust_sd``) and two measure a **shape** (``hf_ratio``,
``acorr_r``, both invariant to scaling the image noise). Keeping both kinds is
deliberate: dose and reconstruction sharpness both move the amplitudes, and only
sharpness moves the shape. A set made of amplitudes alone would confound the
scanner's kernel with how hard the tube was driven, which is a different
acquisition-side property with a different disposal.

Sampling and masking, fixed
---------------------------
* **Slices** -- ``SLICE_SAMPLES`` evenly spaced positions strictly inside the
  body box along the S axis, endpoints dropped. The end slices of a thorax
  acquisition are routinely truncated, and a truncated slice is a different
  imaging condition.
* **Mask** -- the body mask eroded in-plane by ``MASK_EROSION`` pixels. The
  body/air boundary is the sharpest edge in the image by a wide margin and would
  dominate every gradient statistic, so it is cut away rather than argued about.
* **Missing values** -- a statistic that has no voxels to stand on returns NaN
  and is recorded as NaN. It is not filled with a plausible number: brief §8.3.2,
  "not measured" and "measured and normal" are different facts.

How they will be read
---------------------
Also fixed here, in advance:

* per-manufacturer distribution (median and IQR) of each of the twelve;
* **separability** -- a multinomial logistic regression on the twelve
  standardised statistics, patient-grouped 5-fold cross-validation, reported as
  balanced accuracy and macro one-vs-rest AUC against the three-class chance
  baseline. Fitted on the **train pools only** (§3 law 4);
* **the exposure** -- for each class ``c``, the AUC of the score
  ``sum_v P(vendor = v | texture) * prevalence(c, v)``, where the prevalences are
  the ones half one already measured. That score is what a model could extract
  about the label through the vendor channel and nothing else: it collapses to
  the vendor-only AUC when texture recovers the vendor perfectly, and to 0.5 when
  texture says nothing about the vendor. The plain product of the two halves is
  reported beside it as the cruder cross-check.

**This measurement is for disclosure, not for intervention.** No remedy is
available after the fact -- kernel harmonization would introduce a tuned
transform of its own (§3 law 13) and rebalancing a frozen split by vendor is not
possible. Looking for one after seeing the number would be moving the goalposts.
The deliverable is that DM-003 §11.3 stops saying ``UNMEASURED``.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

#: bumped only if a statistic, the slice rule or the mask rule changes; written
#: into every sidecar row so a later reader never has to guess which set it has
TEXTURE_STATS_VERSION = "v1"

#: evenly spaced axial positions inside the body box, endpoints dropped
SLICE_SAMPLES = 16

#: in-plane erosion of the body mask, in pixels, before any gradient is taken
MASK_EROSION = 2

#: side of the non-overlapping in-plane patch used by ``noise_p10``
PATCH_SIDE = 8

#: percentile over patch standard deviations; low on purpose -- see the module
#: docstring, this is what makes it noise rather than anatomy
NOISE_PERCENTILE = 10.0

#: air voxels for ``air_sd`` are strictly inside this band, outside the body
AIR_BAND_HU = (-1024.0, -850.0)

#: HU window for ``soft_tissue_robust_sd``
SOFT_TISSUE_HU = (0.0, 100.0)

#: IQR of a normal distribution, in standard deviations
IQR_TO_SD = 1.349

STATISTIC_NAMES: tuple[str, ...] = (
    "air_sd",
    "hf_ratio",
    "lap_sd",
    "noise_p10",
    "acorr_r",
    "soft_tissue_robust_sd",
)

DOMAINS: tuple[str, ...] = ("native", "tensor")

#: every column a texture sidecar row carries, besides the row key
TEXTURE_COLUMNS: tuple[str, ...] = tuple(
    f"{domain}_{name}" for domain in DOMAINS for name in STATISTIC_NAMES
) + ("texture_stats_version", "texture_slices_used")


def _erode_in_plane(mask: np.ndarray, iterations: int) -> np.ndarray:
    """4-neighbour in-plane erosion, in numpy, on a (S, A, R) boolean array.

    Written out rather than taken from ``scipy.ndimage`` so this module imports
    with no optional dependency: the conversion needs scipy for the connected
    component pass, but the analysis that reads these numbers back should not.
    """
    out = mask
    for _ in range(iterations):
        keep = out.copy()
        keep[:, 1:, :] &= out[:, :-1, :]
        keep[:, :-1, :] &= out[:, 1:, :]
        keep[:, :, 1:] &= out[:, :, :-1]
        keep[:, :, :-1] &= out[:, :, 1:]
        keep[:, 0, :] = False
        keep[:, -1, :] = False
        keep[:, :, 0] = False
        keep[:, :, -1] = False
        out = keep
    return out


def _box_mean_3x3(array: np.ndarray) -> np.ndarray:
    """In-plane 3x3 mean with edge replication, on a (S, A, R) float array."""
    padded = np.pad(array, ((0, 0), (1, 1), (1, 1)), mode="edge")
    total = np.zeros_like(array, dtype=np.float32)
    for da in range(3):
        for dr in range(3):
            total += padded[:, da : da + array.shape[1], dr : dr + array.shape[2]]
    return total / 9.0


def _laplacian_in_plane(array: np.ndarray) -> np.ndarray:
    padded = np.pad(array, ((0, 0), (1, 1), (1, 1)), mode="edge")
    centre = array
    up = padded[:, 0 : array.shape[1], 1 : array.shape[2] + 1]
    down = padded[:, 2 : array.shape[1] + 2, 1 : array.shape[2] + 1]
    left = padded[:, 1 : array.shape[1] + 1, 0 : array.shape[2]]
    right = padded[:, 1 : array.shape[1] + 1, 2 : array.shape[2] + 2]
    return (up + down + left + right - 4.0 * centre).astype(np.float32)


def _slice_indices(low: int, high: int, count: int) -> np.ndarray:
    """``count`` evenly spaced positions strictly inside ``[low, high)``."""
    span = high - low
    if span <= 0:
        return np.empty(0, dtype=int)
    take = min(count, span)
    positions = np.linspace(low, high - 1, take + 2)[1:-1]
    return np.unique(np.rint(positions).astype(int))


def _patch_noise_percentile(plane: np.ndarray, keep: np.ndarray) -> float:
    """Percentile over within-patch standard deviations of whole inside patches."""
    rows = plane.shape[0] // PATCH_SIDE * PATCH_SIDE
    cols = plane.shape[1] // PATCH_SIDE * PATCH_SIDE
    if rows == 0 or cols == 0:
        return float("nan")
    values = plane[:rows, :cols].reshape(
        rows // PATCH_SIDE, PATCH_SIDE, cols // PATCH_SIDE, PATCH_SIDE
    )
    inside = keep[:rows, :cols].reshape(
        rows // PATCH_SIDE, PATCH_SIDE, cols // PATCH_SIDE, PATCH_SIDE
    )
    whole = inside.all(axis=(1, 3))
    if not whole.any():
        return float("nan")
    stds = values.std(axis=(1, 3))
    return float(np.percentile(stds[whole], NOISE_PERCENTILE))


def texture_statistics(
    array: np.ndarray,
    mask: np.ndarray,
    box_slices: Optional[Sequence[slice]] = None,
    prefix: str = "",
) -> Dict[str, float]:
    """The six pre-registered statistics on one volume, as a flat dict.

    ``array`` is (S, A, R) in Hounsfield units and ``mask`` is the body mask on
    the same grid. ``box_slices`` restricts the S range that slices are drawn
    from; without it the whole S axis is used.
    """
    array = np.asarray(array, dtype=np.float32)
    if mask.shape != array.shape:
        raise ValueError(f"mask shape {mask.shape} != array shape {array.shape}")

    low, high = 0, array.shape[0]
    if box_slices is not None:
        low, high = box_slices[0].start, box_slices[0].stop
    indices = _slice_indices(int(low), int(high), SLICE_SAMPLES)

    keys = [f"{prefix}{name}" for name in STATISTIC_NAMES]
    if indices.size == 0:
        return dict.fromkeys(keys, float("nan"))

    sub = array[indices]
    body = _erode_in_plane(mask[indices], MASK_EROSION)

    # 1. air, outside the body, strictly inside the band
    air = (~mask[indices]) & (sub > AIR_BAND_HU[0]) & (sub < AIR_BAND_HU[1])
    air_sd = float(sub[air].std()) if air.any() else float("nan")

    if not body.any():
        stats = dict.fromkeys(keys, float("nan"))
        stats[f"{prefix}air_sd"] = air_sd
        return stats

    residual = sub - _box_mean_3x3(sub)
    inside = sub[body]
    resid_inside = residual[body]

    # 2. share of energy above the 3-pixel scale
    total_var = float(inside.var())
    hf_ratio = float(resid_inside.var() / total_var) if total_var > 0 else float("nan")

    # 3. Laplacian spread
    lap_sd = float(_laplacian_in_plane(sub)[body].std())

    # 4. homogeneous-patch noise, per slice, then the median over slices
    per_slice = [_patch_noise_percentile(sub[i], body[i]) for i in range(sub.shape[0])]
    finite = [v for v in per_slice if np.isfinite(v)]
    noise_p10 = float(np.median(finite)) if finite else float("nan")

    # 5. lag-1 autocorrelation of the residual along R, over pairs both inside
    pair = body[:, :, :-1] & body[:, :, 1:]
    if pair.any():
        left = residual[:, :, :-1][pair]
        right = residual[:, :, 1:][pair]
        denominator = float(left.std() * right.std())
        acorr_r = (
            float(np.mean((left - left.mean()) * (right - right.mean())) / denominator)
            if denominator > 0
            else float("nan")
        )
    else:
        acorr_r = float("nan")

    # 6. clinical noise surrogate in the soft-tissue window
    soft = body & (sub >= SOFT_TISSUE_HU[0]) & (sub <= SOFT_TISSUE_HU[1])
    if soft.sum() >= 100:
        q75, q25 = np.percentile(sub[soft], [75, 25])
        soft_sd = float((q75 - q25) / IQR_TO_SD)
    else:
        soft_sd = float("nan")

    return {
        f"{prefix}air_sd": air_sd,
        f"{prefix}hf_ratio": hf_ratio,
        f"{prefix}lap_sd": lap_sd,
        f"{prefix}noise_p10": noise_p10,
        f"{prefix}acorr_r": acorr_r,
        f"{prefix}soft_tissue_robust_sd": soft_sd,
    }


def texture_sidecar_row(
    native_array: np.ndarray,
    native_mask: np.ndarray,
    native_box: Sequence[slice],
    tensor_array: np.ndarray,
    tensor_mask: np.ndarray,
) -> Dict[str, object]:
    """Both domains for one scan, as the columns a texture sidecar row carries.

    The caller supplies both masks rather than this module computing them: the
    converter already has the native mask in hand (it is the expensive step, and
    ``body_bounding_box`` takes it as an argument for the same reason), and
    keeping the connected-component pass out of here is what lets the analysis
    side import this module without the ``preprocessing`` extra.
    """
    row: Dict[str, object] = {}
    row.update(
        texture_statistics(native_array, native_mask, native_box, prefix="native_")
    )
    row.update(texture_statistics(tensor_array, tensor_mask, None, prefix="tensor_"))
    row["texture_stats_version"] = TEXTURE_STATS_VERSION
    row["texture_slices_used"] = int(
        _slice_indices(
            int(native_box[0].start), int(native_box[0].stop), SLICE_SAMPLES
        ).size
    )
    missing = [name for name in TEXTURE_COLUMNS if name not in row]
    if missing:
        raise ValueError(f"texture row is missing columns: {missing}")
    return row
