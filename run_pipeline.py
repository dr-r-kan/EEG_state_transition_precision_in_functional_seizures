"""Single entry point for the pipeline.

    python run_pipeline.py preflight [--config CFG] [--deep]            environment checks; reads no study data
    python run_pipeline.py run --config CFG --prereg-id ID [--through STAGE] [--force STAGE]
    python run_pipeline.py status --config CFG
    python run_pipeline.py fixture [--work-root DIR]                    build the synthetic-label TUEG test study

Stages, in order: clips_check, heppy, manifest, microstates, autonomic, metrics, labels, release, checkpoint, stats.

``run`` stops at the ``checkpoint`` stage by default: it prints the final number of participants and seizures
that enter the analyses and waits.  ``--prereg-id`` (the preregistration serial, e.g. ``abc12``) is required from
the checkpoint onwards.  Run again with ``--through stats`` to perform the statistics.  Reruns are idempotent.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fsms import pipeline  # noqa: E402
from fsms.checkpoint import CheckpointError  # noqa: E402
from fsms.config import Config, ConfigError  # noqa: E402
from fsms.release import LeakageError  # noqa: E402
from fsms.posthoc.common import PosthocError  # noqa: E402
from fsms.sensitivity import SensitivityError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--config")
    p.add_argument("--deep", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--through", default="checkpoint", choices=pipeline.STAGE_ORDER)
    p.add_argument("--prereg-id", help="preregistration serial (5 characters, or its OSF URL); required from the checkpoint on")
    p.add_argument("--force", choices=pipeline.STAGE_ORDER, help="rerun this stage even if current")
    p = sub.add_parser("sensitivity", help="non-registered sensitivity analysis: exclude seizures with much interpolated EEG")
    p.add_argument("--config", required=True)
    p.add_argument("--prereg-id", required=True)
    p.add_argument("--max-interpolated-fraction", type=float, default=0.10)
    p.add_argument("--statistic", choices=("max", "mean"), default="max")
    p = sub.add_parser("status", help="completion records; with --verify, whether each stage is current (runs nothing)")
    p.add_argument("--config", required=True)
    p.add_argument("--verify", action="store_true", help="recompute fingerprints and compare with the ledger")
    p.add_argument("--prereg-id", help="needed to verify the checkpoint and stats stages")
    p = sub.add_parser("fixture")
    p.add_argument("--work-root", required=True)
    from fsms.posthoc.runner import STEP_ORDER as POSTHOC_STEPS
    from fsms.posthoc.covtrans_runner import STEP_ORDER as COVTRANS_STEPS
    POSTHOC_STEPS = POSTHOC_STEPS + COVTRANS_STEPS          # exploratory covariate transition model (run with --only)
    p = sub.add_parser("posthoc", help="non-registered post hoc analyses (needs a finished stats stage)")
    p.add_argument("--config", required=True)
    p.add_argument("--only", choices=POSTHOC_STEPS, help="run this step and the steps it needs")
    p.add_argument("--force", choices=POSTHOC_STEPS, help="rerun this step even if current")
    p.add_argument("--status", action="store_true", help="report whether each step is current; run nothing")
    args = parser.parse_args(argv)

    try:
        if args.command == "preflight":
            config = Config.load(args.config) if args.config else None
            checks = pipeline.preflight(config, deep=args.deep)
            for name, ok, detail in checks:
                print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
            critical = {"python", "pinned packages", "vendored externals", "matlab on PATH"}
            return 0 if all(ok for name, ok, _ in checks if name in critical) else 1
        if args.command == "status":
            states = pipeline.status(Config.load(args.config), prereg_id=args.prereg_id, verify=args.verify)
            for name, state in states.items():
                print(f"{name:12s} {state}")
            return 1 if args.verify and any("STALE" in s for s in states.values()) else 0
        if args.command == "fixture":
            return pipeline.run_logged([pipeline.PYTHON, "-B", "-m", "fsms.fixture.make_tueg_fixture", "--work-root",
                                        args.work_root], Path(args.work_root) / "fixture_build.log",
                                       Path(__file__).resolve().parent)
        if args.command == "posthoc":
            from fsms.posthoc import runner
            config = Config.load(args.config)
            if args.status:
                states = runner.status(config)
                for name, state in states.items():
                    print(f"{name:18s} {state}")
                return 0 if all(s.endswith("current") for s in states.values()) else 1
            from fsms.posthoc import covtrans_runner
            if args.only in covtrans_runner.STEP_ORDER or args.force in covtrans_runner.STEP_ORDER:
                print(covtrans_runner.run(config, force=args.force, only=args.only or args.force))
                return 0
            print(runner.run(config, force=args.force, only=args.only))
            return 0
        if args.command == "sensitivity":
            from fsms import sensitivity
            summary = sensitivity.run(Config.load(args.config), args.prereg_id, args.max_interpolated_fraction,
                                      args.statistic)
            print({k: v for k, v in summary.items() if k != "removed"})
            return 0
        report = pipeline.run(Config.load(args.config), through=args.through, prereg_id=args.prereg_id, force=args.force)
        print(report)
        if args.through == "checkpoint":
            print("\nCheckpoint written. Review the numbers above, then run again with --through stats.")
        return 0
    except (pipeline.PipelineError, ConfigError, CheckpointError, LeakageError, SensitivityError,
            PosthocError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
