"""The frozen canonical-reconstruction rule (DM-003, ruled 2026-09-06).

A CT-RATE scan is often reconstructed more than once from the same acquisition,
with different convolution kernels. Brief §3 law 2 makes the **scan** the sample
unit, so exactly one reconstruction per scan is canonical, and which one must be
decided by a rule that is deterministic, label-independent and stable against
filesystem order.

**The rule: prefer the soft-tissue kernel.** CT-RATE's own documentation gives
the rationale -- "sharper kernels ... improve resolution for lung abnormalities,
whereas smoother kernels are favored for assessing mediastinal issues" -- and 7
of our 18 classes are mediastinal or cardiac calls that depend on undistorted
attenuation values. The argument is strengthened, not weakened, by our input
resolution: the frozen architecture takes 112³ volumes, so an in-plane voxel is
≈3 mm, and a sharp kernel's sub-millimetre advantage is not merely attenuated by
that downsampling but unrecoverable, while its edge-overshoot distortion is a
bias in the voxel values that downsampling carries through. See DM-003 §10.

**Vendor sharpness conventions are graded E4.** No primary source in our
reference registry documents them. 296 of 22,156 multi-reconstruction train
scans (1.34%) have an ordering that rests on an uncertain classification --
almost all the PNMS ``EA``/``SA`` pair. Those scans are **kept**, ordered by
best guess and flagged: an uncertain selection and an unusable sample are
different things, and per-sample predictions are persisted, so a later
correction is a recomputation rather than a data loss.

This module is deliberately free of pandas so that the rule is importable by the
library and testable without the audit extra.
"""

from __future__ import annotations

import ast
import re
from typing import Tuple

#: ``train_10100_a_1.nii.gz`` -> patient ``train_10100``, scan ``a``, recon ``1``
VOLUME_NAME = re.compile(r"^((?:train|valid)_\d+)_([a-z]+)_(\d+)\.nii\.gz$")

# Siemens modern naming: <body><target><sharpness><mode>, e.g. Br40f, Bl56f.
#   target letter  r = regular/body, v = vascular, c = cardiac, l = lung
#   sharpness      higher is sharper
SIEMENS_MODERN = re.compile(r"^([A-Z])([rlvc])(\d+)([a-z])$")
#: Siemens legacy naming: B31s, B70s -- the number is sharpness.
SIEMENS_LEGACY = re.compile(r"^B(\d+)([a-z])$")

#: Philips filter letters naming a standard/soft-tissue body reconstruction, in
#: increasing sharpness. ``L``/``Y*``/``U*`` are detail (lung/bone) filters.
PHILIPS_STANDARD = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
PHILIPS_DETAIL = frozenset({"L", "YA", "YB", "YC", "UA", "UB"})

#: PNMS (Philips-Neusoft) filters. ``LungB`` is self-describing; the ``E*``/``S*``
#: families are not documented in any primary source we hold, so they are
#: classified on the reading E = standard, S = sharp and flagged uncertain.
PNMS_STANDARD = {"EA": 0, "EB": 1}
PNMS_DETAIL = frozenset({"SA", "SB", "LungB"})

#: Sharpness threshold separating a body kernel treated as soft-tissue from one
#: treated as sharp. Siemens numbering runs roughly 30 (smooth) to 70 (very
#: sharp); 50 is the conventional midpoint. Named so the value is auditable.
SIEMENS_SOFT_MAX = 50

RANK_SOFT = 0
RANK_UNCLASSIFIED = 1
RANK_DETAIL = 2

#: written for a reconstruction that lost to the canonical one in its own scan
NOT_CANONICAL_REASON = "not_canonical_reconstruction"
#: written for a reconstruction on the release's non-chest listing
NON_CHEST_REASON = "listed_non_chest"


def normalise_kernel(raw: object) -> str:
    """CT-RATE stores some kernels as a stringified Python list.

    ``"['Br40f', '3']"`` and ``"Br36d"`` both occur for the same kind of value,
    so the list form is unwrapped to its first element before anything else
    looks at it. A kernel left in list form would fall through every pattern and
    be silently ranked unclassified.
    """
    if raw is None:
        return ""
    if isinstance(raw, float) and raw != raw:  # NaN, without importing pandas
        return ""
    text = str(raw).strip()
    if text in {"nan", "None"}:
        return ""
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
        if isinstance(parsed, (list, tuple)) and parsed:
            return str(parsed[0]).strip()
        return text
    return text


def classify_kernel(raw: object) -> Tuple[int, int, str, bool]:
    """Return ``(rank, sharpness, family, uncertain)``.

    ``rank`` is the primary preference (lower is preferred), ``sharpness`` orders
    within a rank, ``family`` is a readable bucket for the audit report, and
    ``uncertain`` marks a classification not backed by a primary source. An
    unrecognised kernel ranks **between** soft and detail rather than last: it
    is not known to be sharp, so it should beat a known-sharp kernel and lose to
    a known-soft one.
    """
    kernel = normalise_kernel(raw)
    if not kernel:
        return (RANK_UNCLASSIFIED, 999, "missing", True)

    modern = SIEMENS_MODERN.match(kernel)
    if modern:
        target, number = modern.group(2), int(modern.group(3))
        if target == "l":
            return (RANK_DETAIL, number, "siemens_lung", False)
        if number <= SIEMENS_SOFT_MAX:
            return (RANK_SOFT, number, "siemens_body_soft", False)
        return (RANK_DETAIL, number, "siemens_body_sharp", False)

    legacy = SIEMENS_LEGACY.match(kernel)
    if legacy:
        number = int(legacy.group(1))
        if number <= SIEMENS_SOFT_MAX:
            return (RANK_SOFT, number, "siemens_legacy_soft", False)
        return (RANK_DETAIL, number, "siemens_legacy_sharp", False)

    if kernel in PHILIPS_STANDARD:
        # D and E are the sharp end of the standard family. Keeping them at
        # RANK_SOFT with a high sharpness means they are chosen only when
        # nothing smoother exists in the scan.
        return (
            RANK_SOFT,
            PHILIPS_STANDARD[kernel],
            "philips_standard",
            kernel in {"D", "E"},
        )
    if kernel in PHILIPS_DETAIL:
        return (RANK_DETAIL, 0, "philips_detail", False)
    if kernel in PNMS_STANDARD:
        return (RANK_SOFT, PNMS_STANDARD[kernel], "pnms_standard", True)
    if kernel in PNMS_DETAIL:
        return (RANK_DETAIL, 0, "pnms_detail", kernel != "LungB")

    return (RANK_UNCLASSIFIED, 999, "unclassified", True)


def canonical_reconstruction_key(kernel: object, volume_name: str) -> tuple:
    """The total order over a scan's reconstructions. Lowest wins.

    ``volume_name`` last guarantees a unique winner and makes the choice
    independent of the order rows are read in. It decides only 78 of 22,156
    multi-reconstruction train scans (0.35%); the kernel rank decides 99.04%.
    """
    rank, sharpness, _family, _uncertain = classify_kernel(kernel)
    return (rank, sharpness, str(volume_name))


def parse_volume_name(name: str) -> Tuple[str, str, str]:
    """``(patient_id, scan_id, reconstruction_id)`` from a ``VolumeName``.

    Raises rather than returning a partial result: an unparsable name means the
    release layout is not what the protocol assumes, which is a stop condition,
    not something to guess past.
    """
    match = VOLUME_NAME.match(str(name))
    if not match:
        raise ValueError(f"unparsable CT-RATE VolumeName: {name!r}")
    patient, scan, recon = match.groups()
    return (patient, f"{patient}_{scan}", f"{patient}_{scan}_{recon}")
