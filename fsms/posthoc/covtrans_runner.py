"""EXPLORATORY post hoc steps of the covariate transition model, with the same ledger contract as ``runner``.

    run_pipeline.py posthoc --config CFG --only covtrans_data      per-transition table
    run_pipeline.py posthoc --config CFG --only covtrans_select    label-free model choice -> prespec.json
    run_pipeline.py posthoc --config CFG --only covtrans_test      frozen group tests and robustness checks

The steps are kept apart from ``runner.STEPS`` so that adding them leaves every existing post hoc step's
fingerprint unchanged.  ``covtrans_test`` refuses to run unless the specification written by ``covtrans_select``
has been copied, unchanged, to ``docs/covtrans_prespec.json`` in the repository (and committed) - the record that
the model was fixed before any group comparison.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from ..config import Config
from ..ledger import Ledger, Timer
from . import common as C
from .runner import Step, _files, audit, step_fingerprint

RESULTS = "covariate_transition_model"
PRESPEC_REPO = Path("docs") / "covtrans_prespec.json"


def _transitions(i: C.Inputs) -> Path:
    return i.work / "covtrans" / "transitions"


def _out(i: C.Inputs) -> Path:
    return i.results / RESULTS


def _workers() -> int:
    return max(1, min(14, (os.cpu_count() or 2) - 2))


def _run_data(i):
    from . import covtrans_data
    target = _transitions(i)
    if target.exists():
        shutil.rmtree(target)
    print(covtrans_data.build(i, i.work / "vigilance_labels.csv", target), flush=True)


def _run_select(i):
    from . import covtrans_select as S
    out = _out(i)
    table = S.run_cv(_transitions(i), out, _workers())
    summary, choice = S.summarise(table)
    summary.to_csv(out / "model_choice.csv", index=False)
    S.write_prespec(choice, out / "model_choice.csv", out / "prespec.json")
    from .covtrans_report import model_choice_figure
    (out / "figures").mkdir(parents=True, exist_ok=True)
    model_choice_figure(out / "model_choice.csv", out / "figures" / "heldout_ll_by_model.png")
    print(json.dumps(choice, indent=2), flush=True)


def _run_test(i):
    from . import covtrans_report
    repo_copy = i.config.repo / PRESPEC_REPO
    produced = _out(i) / "prespec.json"
    if not repo_copy.is_file() or repo_copy.read_bytes() != produced.read_bytes():
        raise C.PosthocError(f"Copy {produced} to {PRESPEC_REPO} and commit it before running the group tests")
    covtrans_report.run(i, json.loads(repo_copy.read_text(encoding="utf-8")), _transitions(i), _out(i), _workers())


STEPS = {s.name: s for s in [
    Step("covtrans_data", ("covtrans/cardiac.py", "fsms/posthoc/covtrans_data.py", "fsms/posthoc/common.py",
                           "fsms/windows.py", "fsms/metrics.py"), ("microstates", "autonomic", "release"),
         ("vigilance_scoring",), _run_data, lambda i: [_transitions(i).parent / "transitions_summary.json"]),
    Step("covtrans_select", ("covtrans/model.py", "covtrans/tensor.py", "fsms/posthoc/covtrans_select.py"), (),
         ("covtrans_data",), _run_select,
         lambda i: [_out(i) / "model_choice.csv", _out(i) / "prespec.json",
                    _out(i) / "figures" / "heldout_ll_by_model.png"]),
    Step("covtrans_test", ("covtrans/*.py", "fsms/posthoc/covtrans_test.py", "fsms/posthoc/covtrans_report.py",
                           "docs/covtrans_prespec.json", "fsms/stats/*.py"), (), ("covtrans_select", "state_datasets",
                                                                                  "biomarker"),
         _run_test, lambda i: [p for p in _files(_out(i)) if p.name not in ("model_choice.csv", "prespec.json",
                                                                            "model_choice_folds.csv.gz",
                                                                            "heldout_ll_by_model.png")]),
]}
STEP_ORDER = tuple(STEPS)


def run(config: Config, force: str | None = None, only: str | None = None) -> dict[str, str]:
    inputs = C.Inputs(config)
    inputs.record("stats")
    ledger = Ledger(inputs.root / "state")
    wanted = list(STEP_ORDER[: STEP_ORDER.index(only) + 1]) if only else list(STEP_ORDER)
    report, rerun = {}, set()
    for name in wanted:
        step = STEPS[name]
        missing = [u for u in step.upstream if u not in STEPS and ledger.read(u) is None]
        if missing:
            raise C.PosthocError(f"Run the post hoc steps {missing} first")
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
