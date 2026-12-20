"""Exploratory hidden Markov model of microstate transition regimes.  NOT part of the registered analysis.

    python -m fsms.exploratory postictal-prepare --config CFG     postictal manifest, quality rule, CSI/CPI
    python -m fsms.exploratory postictal-backfit --config CFG     MATLAB: frozen participant maps -> postictal data
    python -m fsms.exploratory bins --config CFG                  15-s bins of every recording
    python -m fsms.exploratory select --config CFG                cross-validated number of regimes and dwell model
    python -m fsms.exploratory fit --config CFG                   final model and regime posteriors
    python -m fsms.exploratory link --config CFG                  clinical links, figures and report

Everything is written under ``<run_root>/exploratory/hmm``; no registered output is read for writing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fsms.config import Config  # noqa: E402

STEPS = ("postictal-prepare", "postictal-backfit", "bins", "select", "fit", "link")


def root_of(config: Config) -> Path:
    return config.run_root / "exploratory" / "hmm"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fsms.exploratory", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    root = root_of(config)
    if args.step == "postictal-prepare":
        from . import postictal
        postictal.prepare(config, root / "postictal")
    elif args.step == "postictal-backfit":
        from . import postictal
        print(postictal.backfit(config, root / "postictal"))
    else:
        from . import hmm_study
        getattr(hmm_study, args.step)(config, root, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
