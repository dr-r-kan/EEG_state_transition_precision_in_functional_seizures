"""Step runner for the post hoc analyses, with the same idempotency contract as the registered pipeline.

Each step records a fingerprint (its code, the fingerprints of the registered stages it reads, the analysis
constants and its upstream steps) and its outputs in ``<run_root>/posthoc/state/<step>.done.json``.  A rerun with
nothing changed executes nothing; a changed step reruns and so does everything downstream of it.  The results
folder is audited for source identifiers after every run.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from ..atomic import atomic_write_json, fingerprint, sha256_file
from ..config import Config
from ..ledger import Ledger, Timer
from . import common as C
from .state_data import DATASETS


@dataclass(frozen=True)
class Step:
    name: str
    code: tuple[str, ...]                 # repository globs whose content defines the step
    registered: tuple[str, ...]           # registered stages whose outputs it reads
    upstream: tuple[str, ...]             # post hoc steps it depends on
    run: Callable[[C.Inputs], None]
    outputs: Callable[[C.Inputs], list[Path]]
    uses_database: bool = False


def _files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file())


def _vig_features(i: C.Inputs) -> Path:
    return i.work / "vigilance_features.csv"


def _vig_scored(i: C.Inputs) -> Path:
    return i.work / "vigilance_scored.csv"


def _vig_labels(i: C.Inputs) -> Path:
    return i.work / "vigilance_labels.csv"


def _window_counts(i: C.Inputs) -> Path:
    return i.work / "window_counts.pkl"


def _dataset(i: C.Inputs, name: str) -> Path:
    return i.work / "state_data" / f"{name}.pkl"


def _run_vig_features(i):
    from . import vigilance
    vigilance.features(i, _vig_features(i))


def _run_vig_scoring(i):
    from . import vigilance
    vigilance.score(i, _vig_features(i), _vig_scored(i), _vig_labels(i), i.results)


def _run_window_counts(i):
    from . import state_data
    state_data.dump_window_counts(i, _vig_labels(i), _window_counts(i))


def _run_state_datasets(i):
    from . import state_data
    for name, allowed in DATASETS.items():
        state_data.build_dataset(i, _vig_labels(i), allowed, _dataset(i, name))
        summary = state_data.rerun_registered(_dataset(i, name), i.results / "state_reruns" / name, name)
        print(f"  state rerun {name}: {summary['tensor']}", flush=True)


def _run_autonomic(i):
    from . import autonomic_checks as A
    out = i.results / "autonomic"
    A.by_sleep_state(_vig_scored(i), out)
    A.by_clock_time(i, out)
    A.components(i, out)
    A.beat_to_beat(i, out)


def _run_cardiac(i):
    from . import cardiac_field
    cardiac_field.run(i, i.results / "cardiac_field")


def _run_classifier(i):
    from . import classifier
    classifier.run({name: _dataset(i, name) for name in DATASETS},
                   i.results / "classifier" / "state_classifier_results.csv")


def _run_biomarker(i):
    from . import biomarker
    out = i.results / "biomarker"
    biomarker.classify(_window_counts(i), _dataset(i, "wake"), "wake", out)
    biomarker.classify(_window_counts(i), _dataset(i, "all"), "all", out)
    biomarker.unified(_window_counts(i), _dataset(i, "wake"), out)


def _run_figures(i):
    from . import figures
    figures.microstate_maps(i.config.release_dir, i.results / "figures" / "microstate_maps.png")
    figures.semiology(i.config.release_dir, i.config.results_dir / "tensor" / "tables" / "e1_semiology_between.csv",
                      i.results / "semiology")


STATS_CODE = ("fsms/stats/*.py", "fsms/eligibility.py", "fsms/windows.py", "fsms/metrics.py")
STEPS: dict[str, Step] = {s.name: s for s in [
    Step("vigilance_features", ("fsms/posthoc/vigilance.py", "fsms/windows.py"), ("heppy", "microstates"), (),
         _run_vig_features, lambda i: [_vig_features(i)]),
    Step("vigilance_scoring", ("fsms/posthoc/vigilance.py", "fsms/posthoc/common.py"), ("autonomic", "metrics"),
         ("vigilance_features",), _run_vig_scoring,
         lambda i: [_vig_scored(i), _vig_labels(i), *_files(i.results / "vigilance")], uses_database=True),
    Step("window_counts", ("fsms/posthoc/state_data.py", "fsms/posthoc/common.py", "fsms/windows.py",
                           "fsms/metrics.py"), ("microstates", "autonomic", "release"), ("vigilance_scoring",),
         _run_window_counts, lambda i: [_window_counts(i)]),
    Step("state_datasets", ("fsms/posthoc/state_data.py", "fsms/posthoc/common.py", *STATS_CODE),
         ("microstates", "autonomic", "release"), ("vigilance_scoring",), _run_state_datasets,
         lambda i: [*(_dataset(i, n) for n in DATASETS), *_files(i.results / "state_reruns")]),
    Step("autonomic_checks", ("fsms/posthoc/autonomic_checks.py", "fsms/posthoc/common.py"),
         ("heppy", "microstates", "autonomic", "metrics"), ("vigilance_scoring",), _run_autonomic,
         lambda i: _files(i.results / "autonomic"), uses_database=True),
    Step("cardiac_field", ("fsms/posthoc/cardiac_field.py", "fsms/posthoc/common.py"), ("heppy", "microstates"), (),
         _run_cardiac, lambda i: _files(i.results / "cardiac_field")),
    Step("classifier", ("fsms/posthoc/classifier.py", "fsms/stats/*.py"), (), ("state_datasets",), _run_classifier,
         lambda i: [i.results / "classifier" / "state_classifier_results.csv"]),
    Step("biomarker", ("fsms/posthoc/biomarker.py", "fsms/stats/*.py"), (), ("window_counts", "state_datasets"),
         _run_biomarker, lambda i: _files(i.results / "biomarker")),
    Step("figures", ("fsms/posthoc/figures.py",), ("release", "stats"), (), _run_figures,
         lambda i: [i.results / "figures" / "microstate_maps.png", *_files(i.results / "semiology")]),
]}
STEP_ORDER = tuple(STEPS)


def _code_hash(config: Config, patterns: tuple[str, ...]) -> str:
    items = {}
    for pattern in patterns:
        for path in sorted(config.repo.glob(pattern)):
            if path.is_file() and "__pycache__" not in path.parts:
                items[path.relative_to(config.repo).as_posix()] = sha256_file(path)
    return fingerprint(items)


def step_fingerprint(inputs: C.Inputs, step: Step, ledger: Ledger) -> str:
    upstream = {}
    for name in step.upstream:
        record = ledger.read(name)
        upstream[name] = None if record is None else record["fingerprint"]
    return fingerprint({"code": _code_hash(inputs.config, step.code + ("fsms/posthoc/runner.py",)),
                        "registered": inputs.stage_fingerprints(*step.registered),
                        "upstream": upstream, "analysis": inputs.config.analysis(),
                        "database": sha256_file(inputs.config.database_csv) if step.uses_database else None})


def run(config: Config, force: str | None = None, only: str | None = None) -> dict[str, str]:
    """Run every stale step in order (or only ``only`` and what it needs); ``force`` reruns one step."""
    inputs = C.Inputs(config)
    inputs.record("stats")                                   # the registered pipeline must be complete
    ledger = Ledger(inputs.root / "state")
    wanted = set(STEP_ORDER)
    if only:
        wanted, todo = set(), [only]
        while todo:
            name = todo.pop()
            wanted.add(name)
            todo += STEPS[name].upstream
    report, rerun = {}, set()
    for name in STEP_ORDER:
        if name not in wanted:
            continue
        step = STEPS[name]
        fp = step_fingerprint(inputs, step, ledger)
        current, reason = ledger.verify(name, fp)
        if current and force != name and not rerun.intersection(step.upstream):
            print(f"[SKIP] posthoc {name} (current)")
            report[name] = "skipped"
            continue
        print(f"[RUN ] posthoc {name}  ({reason if not current else 'forced or upstream rerun'})", flush=True)
        with Timer() as timer:
            step.run(inputs)
        ledger.mark_done(name, step_fingerprint(inputs, step, ledger), step.outputs(inputs), seconds=timer.seconds)
        print(f"[DONE] posthoc {name}  ({timer.seconds:.0f}s)", flush=True)
        report[name] = "ran"
        rerun.add(name)
    audit(inputs)
    return report


def status(config: Config) -> dict[str, str]:
    inputs = C.Inputs(config)
    ledger = Ledger(inputs.root / "state")
    result, stale = {}, False
    for name in STEP_ORDER:
        record = ledger.read(name)
        done = "never run" if record is None else f"done {record['completed_utc']}"
        if stale or record is None:
            result[name] = done if record is None else f"{done}; downstream of a stale step"
            stale = True
            continue
        current, reason = ledger.verify(name, step_fingerprint(inputs, STEPS[name], ledger))
        stale = not current
        result[name] = f"{done}; {'current' if current else 'STALE: ' + reason}"
    return result


def audit(inputs: C.Inputs) -> dict:
    """Fail if any file under ``posthoc/results`` contains a source identifier; write a manifest of the results."""
    from .. import release
    from ..pipeline import audit_tokens
    tokens = audit_tokens(inputs.config, pd.read_csv(inputs.config.manifest_mat))
    pseudonyms = set(pd.read_csv(inputs.config.release_dir / "participants.csv").participant_id)
    report = release.audit_directory(inputs.results, tokens, pseudonyms)
    atomic_write_json(inputs.root / "results_manifest.json",
                      {"leakage_audit": report,
                       "files": {p.relative_to(inputs.results).as_posix(): sha256_file(p)
                                 for p in _files(inputs.results)}})
    return report
