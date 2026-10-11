"""The method registry: the one place that knows all six baselines exist.

Two rules shape this module.

**The core must not know about methods.** Nothing under ``remcil.training`` may
import ``remcil.methods`` (D-G5), so the mapping from a name to an adapter has
to live above both -- here.

**A method's identity comes from its config file, not from the command line.**
``--method configs/methods/ewc.json`` names a file whose ``method`` field says
``"ewc"``; the registry reads that field and builds the matching adapter with
the matching config class. There is deliberately no separate ``--method-name``
flag to disagree with the file, because a run that used EWC's adapter with MAS's
hyperparameters -- or with a file whose ``lambda`` field the adapter silently
ignored -- would look perfectly normal in every artifact it wrote.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple, Union

from remcil.compensation.t0 import SharedT0, T0Config
from remcil.methods.cr import CR, CRConfig
from remcil.methods.rb import RB, RBConfig
from remcil.methods.derpp import DERPP, DERPPConfig
from remcil.methods.er import ER, ERConfig
from remcil.methods.ewc import EWC, EWCConfig
from remcil.methods.lwf import LwF, LwFConfig
from remcil.methods.mas import MAS, MASConfig
from remcil.methods.vanilla import Vanilla, VanillaConfig
from remcil.training.method import MethodAdapter


class RegistryError(ValueError):
    """Raised when a method config names something the registry cannot build."""


@dataclass(frozen=True)
class MethodEntry:
    """One baseline: how to read its config and how to build its adapter."""

    name: str
    config_class: Any
    adapter_class: Any
    mechanism: str
    summary: str

    def from_dict(self, data: Mapping[str, Any]) -> MethodAdapter:
        return self.adapter_class(self.config_class.from_dict(data))


#: every baseline, in the order the results table reports them
REGISTRY: Dict[str, MethodEntry] = {
    entry.name: entry
    for entry in (
        *(MethodEntry("rb_"+v, RBConfig, RB, "source-local ranking budget", "exploratory RB-"+v) for v in ("pair","instance","profile")),
        MethodEntry("shared_t0", T0Config, SharedT0, "auxiliary T0 capture", "single common T0 trajectory with exact online states"),
        *(MethodEntry("cr_"+v, CRConfig, CR, "common-head compensation", "exploratory CR-"+v) for v in ("mean","moment","scale")),
        MethodEntry(
            "vanilla",
            VanillaConfig,
            Vanilla,
            "none",
            "the control condition: sequential fine-tuning, no mechanism",
        ),
        MethodEntry(
            "er",
            ERConfig,
            ER,
            "replay",
            "experience replay from an online reservoir over a fixed budget",
        ),
        MethodEntry(
            "derpp",
            DERPPConfig,
            DERPP,
            "replay + stored logits",
            "ER plus a dark term against encounter-time pre-update logits",
        ),
        MethodEntry(
            "lwf",
            LwFConfig,
            LwF,
            "teacher",
            "per-label Bernoulli distillation from the previous stage's model",
        ),
        MethodEntry(
            "ewc",
            EWCConfig,
            EWC,
            "parameter importance",
            "multi-anchor quadratic penalty on an empirical diagonal Fisher",
        ),
        MethodEntry(
            "mas",
            MASConfig,
            MAS,
            "parameter importance",
            "accumulated Omega against the most recent anchor",
        ),
    )
}


def known_methods() -> Tuple[str, ...]:
    return tuple(REGISTRY)


def entry_for(name: str) -> MethodEntry:
    try:
        return REGISTRY[name]
    except KeyError:
        raise RegistryError(
            f"unknown method {name!r}; known methods: {list(REGISTRY)}"
        ) from None


def build_method(path: Union[str, Path]) -> Tuple[MethodAdapter, MethodEntry]:
    """Read a method config file and build the adapter it names.

    The file's own ``method`` field selects the adapter, so the config and the
    code that consumes it can never be mismatched.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RegistryError(f"no method config at {path}") from None
    except json.JSONDecodeError as exc:
        raise RegistryError(f"{path} is not valid JSON: {exc}") from None
    if not isinstance(data, Mapping):
        raise RegistryError(f"{path} must contain a JSON object")
    name = data.get("method")
    if not isinstance(name, str):
        raise RegistryError(
            f"{path} has no 'method' field, so there is nothing to build; "
            f"known methods: {list(REGISTRY)}"
        )
    entry = entry_for(name)
    return entry.from_dict(data), entry


def describe_methods() -> str:
    """A human-readable listing for ``--list-methods``."""
    name_width = max(len(e.name) for e in REGISTRY.values()) + 2
    mech_width = max(len(e.mechanism) for e in REGISTRY.values()) + 2
    lines = [
        "method".ljust(name_width) + "mechanism".ljust(mech_width) + "summary",
        "-" * (name_width - 2)
        + "  "
        + "-" * (mech_width - 2)
        + "  "
        + "-" * max(len(e.summary) for e in REGISTRY.values()),
    ]
    for entry in REGISTRY.values():
        lines.append(
            entry.name.ljust(name_width)
            + entry.mechanism.ljust(mech_width)
            + entry.summary
        )
    return "\n".join(lines)
