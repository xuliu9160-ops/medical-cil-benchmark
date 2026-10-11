"""RE-MCIL package: remcil/cli (the command-line entry point).

This is the only layer that knows all six methods exist. The core never imports
``remcil.methods`` (D-G5), and no method imports another, so the registry here
is the single place where "which baselines does this benchmark have" is written
down.
"""
