#!/usr/bin/env bash
# Off-machine backup of the repository history (freeze report §24.1).
#
# `code/RE-MCIL` has no remote by policy (brief §11: MIMIC and CT-RATE are not
# redistributable) and lives on an NFS export with no snapshots, so version
# control here protects against an overwrite and not against the filesystem.
# A bundle is one file, carries the whole history rather than a snapshot,
# restores with `git clone <bundle> <dir>`, and holds no imaging data.
#
# Run after every re-freeze, and whenever the record documents change
# materially.  Then copy the bundle off this machine.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-@WORKSPACE@/MD-MCIL/backups}"
STAMP="$(date +%Y%m%d_%H%M)"
BUNDLE="${OUT_DIR}/re-mcil_${STAMP}.bundle"

mkdir -p "${OUT_DIR}"
cd "${REPO}"

if [ -n "$(git status --porcelain)" ]; then
    echo "WARNING: working tree is dirty; the bundle carries commits only." >&2
    git status --short >&2
fi

git bundle create "${BUNDLE}" --all
git bundle verify "${BUNDLE}"

echo
echo "bundle   ${BUNDLE}"
echo "bytes    $(stat -c %s "${BUNDLE}")"
echo "sha256   $(sha256sum "${BUNDLE}" | cut -d' ' -f1)"
echo "tip      $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
echo
echo "restore with:  git clone --branch md/integration ${BUNDLE} re-mcil-restored"
echo "               then chmod 444 re-mcil-restored/MD-MCIL_MASTER_BRIEF.md"
echo "               (git carries the exec bit only, not mode 444)"
