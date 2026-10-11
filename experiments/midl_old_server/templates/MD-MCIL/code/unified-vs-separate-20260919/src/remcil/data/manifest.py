"""Binding the protocol to concrete manifest files, without reading them.

A manifest is a file listing the samples of one logical group -- one source, one
stage, one split. What its *columns* are is the real-data adapters' business
(and is not settled yet). What is settled, and can be built and tested now, is
the binding: which manifests the protocol declares, whether they are frozen, and
whether the files on disk are the ones the protocol was bound to.

The whole module therefore treats a manifest as **bytes**. Its fingerprint is
the sha256 of the file, not of anything parsed out of it, so freezing a manifest
means freezing exactly what the run will read -- including a stray whitespace
change that a column-aware hash would forgive but that would still alter the
data a run sees if the reader were ever changed.

Three states matter, and they are deliberately different errors:

* **declared and frozen** -- the protocol carries a 64-hex digest, and a file
  either matches it or is rejected;
* **declared but not frozen** -- the protocol carries ``""``. Legal during
  synthetic development; the formal-run preflight refuses it;
* **not declared** -- a file the protocol never mentioned, which is not
  something to silently accept, because the whole point of the binding is that
  a run's inputs are enumerable from the protocol alone.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union

from remcil.protocol import ProtocolSpec

#: how much of a manifest file to hash at a time
_CHUNK = 1 << 20


class ManifestError(ValueError):
    """Raised when a manifest file disagrees with what the protocol declares."""


class ManifestNotFrozenError(ManifestError):
    """Raised when a formal run is attempted against an unfrozen binding."""


@dataclass(frozen=True)
class LoadedManifest:
    """One manifest file, identified and verified but not parsed."""

    name: str
    path: Path
    sha256: str
    num_bytes: int

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "path": str(self.path),
            "sha256": self.sha256,
            "num_bytes": self.num_bytes,
        }


def manifest_sha256(path: Union[str, Path]) -> str:
    """The sha256 of a manifest file's bytes, read in chunks.

    Chunked because a manifest for CT-RATE's training split is large enough that
    reading it whole to hash it is a waste, and because this has to work the
    same way on a login node as in a job.
    """
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"no manifest file at {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def declared_manifests(spec: ProtocolSpec) -> Mapping[str, str]:
    """Logical manifest name -> declared digest (``""`` when not yet frozen)."""
    return spec.data_binding.manifest_sha256


def unfrozen_manifests(spec: ProtocolSpec) -> Tuple[str, ...]:
    """The declared manifests that have no digest yet, in the protocol's order.

    ``ProtocolSpec`` normalises its manifest list, so this is that normalised
    order rather than the order they were written in the JSON file.
    """
    return tuple(
        name for name, digest in spec.data_binding.manifests if not _is_frozen(digest)
    )


def assert_binding_frozen(spec: ProtocolSpec) -> None:
    """The formal-run preflight gate.

    A run whose protocol still says ``""`` for any manifest cannot be reproduced
    from the protocol, because nothing pins down which files it read.
    """
    if not spec.data_binding.manifests:
        raise ManifestNotFrozenError(
            f"protocol {spec.protocol_id!r} declares no manifests at all, so "
            "there is nothing binding it to any data"
        )
    pending = unfrozen_manifests(spec)
    if pending:
        raise ManifestNotFrozenError(
            f"protocol {spec.protocol_id!r} has {len(pending)} manifest(s) "
            f"declared but not frozen: {list(pending)}. Freeze them (record "
            "each file's sha256 in data_binding.manifest_sha256) before a "
            "formal run."
        )


def verify_manifest(
    spec: ProtocolSpec,
    name: str,
    path: Union[str, Path],
    *,
    allow_unfrozen: bool = False,
) -> LoadedManifest:
    """Check that the file at ``path`` is the manifest the protocol declares.

    With ``allow_unfrozen`` the digest of a not-yet-frozen manifest is computed
    and returned rather than compared -- which is how a manifest gets frozen in
    the first place.
    """
    declared = spec.data_binding.manifest_sha256
    if name not in declared:
        raise ManifestError(
            f"protocol {spec.protocol_id!r} declares no manifest named "
            f"{name!r}; declared: {sorted(declared)}"
        )
    path = Path(path)
    digest = manifest_sha256(path)
    expected = declared[name]

    if not _is_frozen(expected):
        if not allow_unfrozen:
            raise ManifestNotFrozenError(
                f"manifest {name!r} is declared but not frozen; pass "
                "allow_unfrozen=True to compute its digest, or freeze it first"
            )
    elif digest != expected:
        raise ManifestError(
            f"manifest {name!r} at {path} has sha256 {digest}, but the protocol "
            f"is bound to {expected}. Either the file changed or the run is "
            "pointed at a different realization of the data."
        )

    return LoadedManifest(
        name=name, path=path, sha256=digest, num_bytes=path.stat().st_size
    )


def verify_binding(
    spec: ProtocolSpec,
    paths: Mapping[str, Union[str, Path]],
    *,
    allow_unfrozen: bool = False,
    require_all: bool = True,
) -> Dict[str, LoadedManifest]:
    """Verify a whole set of manifest files against the protocol's binding.

    ``paths`` maps logical manifest names to files. Every declared manifest must
    be supplied (``require_all``), and nothing undeclared may be: a run's inputs
    have to be enumerable from the protocol alone, so both a missing file and a
    surprise one are errors rather than warnings.
    """
    declared = set(spec.data_binding.manifest_sha256)
    supplied = set(paths)

    undeclared = supplied - declared
    if undeclared:
        raise ManifestError(
            f"manifest(s) {sorted(undeclared)} are not declared by protocol "
            f"{spec.protocol_id!r}; declared: {sorted(declared)}"
        )
    if require_all:
        missing = declared - supplied
        if missing:
            raise ManifestError(
                f"protocol {spec.protocol_id!r} declares manifest(s) "
                f"{sorted(missing)} but no file was supplied for them"
            )

    return {
        name: verify_manifest(spec, name, paths[name], allow_unfrozen=allow_unfrozen)
        for name in sorted(supplied)
    }


def freeze_binding(
    spec: ProtocolSpec, paths: Mapping[str, Union[str, Path]]
) -> Dict[str, str]:
    """Compute the digests to write into a protocol's ``manifest_sha256``.

    This does not edit the protocol: freezing a binding is a deliberate,
    reviewable change to a committed file, so the digests are returned for a
    human to paste in rather than written behind their back.
    """
    verified = verify_binding(spec, paths, allow_unfrozen=True, require_all=True)
    return {name: loaded.sha256 for name, loaded in sorted(verified.items())}


def describe_binding(
    spec: ProtocolSpec, verified: Optional[Mapping[str, LoadedManifest]] = None
) -> dict:
    """What a run manifest should record about the data it was bound to."""
    payload = {
        "preprocessing_version": spec.data_binding.preprocessing_version,
        "label_version": spec.data_binding.label_version,
        "declared": dict(spec.data_binding.manifest_sha256),
        "all_frozen": spec.data_binding.all_manifests_frozen,
        "unfrozen": list(unfrozen_manifests(spec)),
    }
    if verified is not None:
        payload["verified"] = {
            name: loaded.to_dict() for name, loaded in sorted(verified.items())
        }
    return payload


def _is_frozen(digest: str) -> bool:
    return isinstance(digest, str) and len(digest) == 64 and _is_hex(digest)


def _is_hex(value: str) -> bool:
    return all(c in "0123456789abcdef" for c in value)
