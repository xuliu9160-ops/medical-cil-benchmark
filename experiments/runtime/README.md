# Shared runtime and template sources

The experiments used several versions of `remcil`. Their common files live in
`base/remcil/`; differing files live in `variants/`. `catalog.json` records each
version's exact file set, overrides, checksums and destination paths.

The experiment preparation commands automatically restore the appropriate version
into each new workspace **before** binding paths or freezing a run. No runtime
imports another experiment's package. The consolidation preserves every original
source byte; it does not change training, preprocessing or evaluation algorithms.

Identical configurations and helper scripts are stored once in `template_files/`,
with readable filenames. `template_catalog.json` maps each shared file to its
original workspace paths and executable modes. Files used in only one place
remain in that experiment's `templates/` directory. The preparation commands
restore both sets automatically and check shared-file hashes before writing.
Generated workspaces keep the paths expected by the experiment code.

To inspect an expanded version without installing PyTorch:

```bash
python experiments/runtime/materialize.py baselines /tmp/medical-cil-source-view
```

Use the experiment preparation command for runnable workspaces; this command only
restores the shared source packages. Earlier experiments and complete exports
remain in the
[`archive/pre-submission-cleanup-20261108` tag](https://github.com/xuliu9160-ops/medical-cil-benchmark/tree/archive%2Fpre-submission-cleanup-20261108).
