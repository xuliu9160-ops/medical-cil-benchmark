"""Instrument validity: the fourth state a check can be in.

A quality check on a converted volume can be in four states, and three of them
were already named. The fourth was not, so it was being folded into the third:

* **unchecked** -- no verdict exists yet (``qc_status`` is ``pending``);
* **checked and clean** -- the check ran and the volume passed;
* **checked and failed** -- the check ran and the volume failed;
* **checked, instrument invalid** -- the check ran, returned a value, and the
  value is not a measurement of the quantity the check names.

The fourth is not a failure of the volume. Counting it as one charges the
instrument's defect to the data and inflates the failure count, which is the
same error as folding "unchecked" into "checked and clean" -- the one DM-010
§6.2 already refuses -- run in the other direction.

**The legitimacy rule for an invalidity criterion.** A criterion that carves
rows out of a failure count is one edit away from being a way to make failures
go away. The rule that separates the two: *an invalidity criterion must be
statable without mentioning the verdict it would change.* It has to be a
property of the instrument or of its output as a physical quantity, decidable on
a passing volume and a failing one alike, and it has to be pre-registered and
applied to the whole corpus rather than to the rows someone went looking at.

## The air-peak instrument

``remcil.data.volume_qc.air_peak`` measures the modal intensity of the
peripheral band of the central axial slices, having first excluded the
out-of-field padding value. Its docstring is explicit that the padding is "not
air and not tissue" and that "a naive mode-based check measures this and learns
nothing".

The caller in ``scripts/wp7_convert_ct.py`` passes ``padding=float(stored.min())``
-- the volume minimum, as a stand-in for the sentinel. On 1,339 of the 16,558
volumes converted in batch 1 (8.1%) that stand-in is wrong: the minimum is a
**single voxel** somewhere near the int16 floor (-28,827 to -32,768 observed),
so the real sentinel -- -8192, with millions of voxels -- is never excluded. On
1,282 of those the air voxels in the band still outnumber the sentinel and the
measurement survives anyway. On the other **57** it does not, and the check
returns -8192: the padding, measured and reported as air. One further volume
fails the same way with a two-voxel minimum, so **58** in all.

That is brief §3 law 16 (the parameter is named ``padding`` and holds the
minimum) and law 11 (the check claims to assert on air and asserts on padding)
in one line.

**The criterion, pre-registered here:** a returned air peak at or below
:data:`AIR_PEAK_INSTRUMENT_INVALID_BELOW_HU` is not a physical intensity.
Air is -1000 HU by definition, the conversion clamps at -1024, and nothing in a
chest CT is below that. A mode of -8192 is not a cold reading of air; it is not
a reading of air. The criterion names no band, no tolerance, no verdict and no
observed distribution, and it is evaluated on every row.

**Why not the stricter, precondition-side criterion.** "The value excluded as
padding is not the sentinel" is the defect itself and is even more obviously
verdict-free -- but it fires on all 1,339 rows, 1,282 of which returned a
demonstrably good air peak (-999, -1000, -998). Marking those unmeasured would
discard 1,282 valid readings to catch 57. The precondition violation is the
thing to **fix**; the returned value is the thing that says whether this
particular reading was destroyed by it. Both numbers are on the record
(``PROTOCOL_FREEZE_REPORT.md`` §18.2) so that the 8.1% is not hidden behind the
0.34%.
"""

from __future__ import annotations

from typing import Optional

#: A returned air peak at or below this is not a physical HU value, so the
#: measurement is of something other than air. Not a tolerance and not tuned:
#: air is -1000 by definition and the pipeline's own floor is -1024, so any
#: value here is an out-of-field sentinel that survived exclusion. Do not move
#: this to make a count come out differently -- brief §3 law 13.
AIR_PEAK_INSTRUMENT_INVALID_BELOW_HU: float = -2000.0

#: the four states, in the order they are reported
AIR_PEAK_STATES: tuple[str, ...] = ("pass", "fail", "instrument_invalid", "undefined")


def air_peak_state(verdict: str, peak: Optional[float]) -> str:
    """The four-state air-peak verdict for one row.

    ``verdict`` and ``peak`` are ``hu_air_peak_qc`` and ``air_peak_as_stored``
    as the conversion journal records them. Applied to every row, not only to
    failing ones: a criterion applied to the failures alone is a criterion
    chosen by its outcome.

    ``undefined`` (the band held no data) is kept apart from
    ``instrument_invalid`` (the band held data and the instrument reported
    something that is not air). Both mean "no measurement", for different
    reasons, and the reason is what says whether fixing the instrument would
    produce one.
    """
    if peak is None or str(verdict) == "undefined":
        return "undefined"
    if float(peak) <= AIR_PEAK_INSTRUMENT_INVALID_BELOW_HU:
        return "instrument_invalid"
    text = str(verdict)
    if text not in {"pass", "fail"}:
        raise ValueError(
            f"unknown air-peak verdict {text!r}; the four states are {AIR_PEAK_STATES}"
        )
    return text
