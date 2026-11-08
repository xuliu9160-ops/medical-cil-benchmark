# Shared runtime sources

The experiments used several versions of `remcil`. Their common files live in
`base/remcil/`; differing files live in `variants/`. `catalog.json` records each
version's exact file set, overrides, checksums and destination paths.

The experiment preparation commands automatically restore the appropriate version
into each new workspace **before** binding paths or freezing a run. No runtime
imports another experiment's package. The consolidation preserves every original
source byte; it does not change training, preprocessing or evaluation algorithms.

To inspect an expanded version without installing PyTorch:

```bash
python experiments/runtime/materialize.py baselines /tmp/medical-cil-source-view
```

Use the experiment preparation command for runnable workspaces; this command only
restores the shared source packages. Original uncondensed exports remain available
in Git commit `44e11795fe853b1e9b7a04970cbb5992bd2799bd`.
