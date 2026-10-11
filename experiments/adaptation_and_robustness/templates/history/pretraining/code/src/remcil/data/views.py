"""The frozen 2D view-selection rule (DM-006, ruled 2026-09-06).

MIMIC-CXR contains lateral, oblique and decubitus radiographs alongside the
frontal ones, and a frontal chest radiograph is a different imaging problem from
a lateral. The benchmark keeps only studies that contain at least one explicit
**frontal** projection, and within such a study exactly one frontal image is
canonical.

Two constraints came with the ruling and both are load-bearing:

* **The projection is read from ``ViewPosition`` metadata only.** It is never
  inferred from pixels. Inferring it would move a modelling decision inside the
  data protocol, and would make the split depend on a model.
* **The rule is applied to every split, test included** (Option 1). The
  alternative -- leaving test unfiltered to preserve its size -- would put
  studies in test whose only images are lateral or view-unknown, i.e. would
  evaluate the model on a projection distribution that does not exist in
  training. That is a worse defect than losing 6.97% of test studies.

Tokenisation is on **whitespace, not substrings**, and that choice is not
cosmetic. ``PA LLD`` is a PA projection acquired in left lateral decubitus:
``LLD`` is a patient-position modifier, not a projection. A substring test would
find ``LL`` inside ``LLD``, call the value self-contradictory and discard the
image. Nine images across ``PA LLD``, ``AP LLD``, ``AP RLD`` and ``PA RLD``
turn on this, and the token reading is the radiologically correct one.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

#: the two explicit frontal projection tokens, in canonical preference order
FRONTAL_TOKENS: Tuple[str, ...] = ("PA", "AP")

#: tokens that positively identify a non-frontal projection
NON_FRONTAL_TOKENS = frozenset({"LATERAL", "LL", "RL"})

#: the four states a ``ViewPosition`` value can resolve to
FRONTAL_PA = "frontal_pa"
FRONTAL_AP = "frontal_ap"
NON_FRONTAL = "non_frontal"
VIEW_UNKNOWN = "view_unknown"

#: the ``exclusion_reason`` written for an image whose projection is unresolved
VIEW_UNKNOWN_REASON = "view_unknown"

#: the ``exclusion_reason`` written for a resolved but non-frontal image
NON_FRONTAL_REASON = "not_frontal_view"

#: the ``exclusion_reason`` written for a study with no frontal image at all
NO_FRONTAL_REASON = "study_has_no_frontal_view"

#: the ``exclusion_reason`` written for a frontal image that lost the
#: canonical-selection tie to another frontal image in the same study
NOT_CANONICAL_REASON = "not_canonical_frontal"


def _tokens(raw: object) -> frozenset:
    """``ViewPosition`` split into upper-case whitespace tokens.

    A missing value -- ``NaN``, ``None`` or blank -- yields the empty set, which
    resolves to :data:`VIEW_UNKNOWN` rather than to any projection. 15,769 of
    MIMIC-CXR's 377,110 images have no recorded ``ViewPosition``, and treating
    those as frontal would be the same epistemic error as encoding a blank label
    as a negative.
    """
    if raw is None:
        return frozenset()
    text = str(raw).strip().upper()
    if not text or text in {"NAN", "NONE"}:
        return frozenset()
    return frozenset(text.split())


def classify_view(raw: object) -> str:
    """Resolve one ``ViewPosition`` value to one of the four states.

    A value carrying both a frontal and a non-frontal token is **ambiguous and
    therefore unknown**, not resolved in favour of either. No such value occurs
    in MIMIC-CXR 2.1.0, but the rule has to say what it would do, because
    silently preferring one token would be an unrecorded decision.
    """
    tokens = _tokens(raw)
    frontal = [tok for tok in FRONTAL_TOKENS if tok in tokens]
    non_frontal = bool(tokens & NON_FRONTAL_TOKENS)
    if frontal and non_frontal:
        return VIEW_UNKNOWN
    if frontal:
        return FRONTAL_PA if frontal[0] == "PA" else FRONTAL_AP
    if non_frontal:
        return NON_FRONTAL
    return VIEW_UNKNOWN


def is_frontal(raw: object) -> bool:
    """True only for an explicitly frontal projection."""
    return classify_view(raw) in (FRONTAL_PA, FRONTAL_AP)


def canonical_frontal_key(view_class: str, dicom_id: str) -> Tuple[int, str]:
    """Sort key selecting one frontal image from a study. Lowest wins.

    ``PA`` before ``AP`` because a PA film is taken standing at full inspiration
    with the scapulae rotated clear and a shorter heart magnification, and is the
    projection a chest radiograph is *meant* to be; AP is the portable/supine
    fallback. ``dicom_id`` breaks the remaining ties and is a stable identifier
    from the release, so the selection cannot depend on filesystem order.
    """
    if view_class == FRONTAL_PA:
        rank = 0
    elif view_class == FRONTAL_AP:
        rank = 1
    else:
        raise ValueError(f"not a frontal view class: {view_class!r}")
    return (rank, str(dicom_id))


def select_canonical_frontal(
    candidates: Iterable[Sequence[object]],
) -> Tuple[object, ...]:
    """Pick the canonical frontal image from ``(dicom_id, view_position)`` rows.

    Returns the winning row. Raises when the study has no frontal image, because
    such a study must have been dropped by the study-level filter before this is
    ever reached; reaching it means the caller applied the rule out of order.
    """
    frontal = [
        (canonical_frontal_key(classify_view(view), dicom_id), (dicom_id, view))
        for dicom_id, view in candidates
        if is_frontal(view)
    ]
    if not frontal:
        raise ValueError("study has no frontal image; it should have been dropped")
    frontal.sort(key=lambda item: item[0])
    return frontal[0][1]
