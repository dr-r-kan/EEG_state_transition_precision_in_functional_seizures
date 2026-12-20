# EEG state-transition precision before functional seizures

Code for the study *Microstate transition dynamics and cardiac autonomic state before functional (FS) and epileptic
(ES) seizures*. Preregistered on OSF: <https://osf.io/nuf95>.

The analysis asks how the organisation of EEG microstate transitions, and the cardiac sympathetic (CSI) and
parasympathetic (CPI) indices, change in the minutes before a seizure, and whether the change differs between people
who have only functional seizures and people who have only epileptic seizures. Each minute of EEG is compared with
the same person's own interictal (between-seizure) recordings and described by two quantities:

* **deviation (JS)**: how far the minute's pattern of microstate transitions has drifted from the person's
  interictal pattern (Jensen-Shannon divergence with the drift expected by chance subtracted, "excess JS");
* **precision (log kappa)**: how concentrated (predictable) the minute's transitions are relative to that pattern.

Both are computed for the ordinary microstate transition matrix and for a tensor in which every transition is split
by the direction the autonomic indices are moving at the time.

## What is in this repository

| Layer | Command | Reads | Writes |
|---|---|---|---|
| Registered pipeline | `run_pipeline.py run` | EEG/ECG clips, study database | `<run_root>/release/` (de-identified bundle), `<run_root>/results/` |
| Registered statistics only | `python -m fsms.stats` | the release bundle | results tables and figures |
| Sensitivity analysis S1 (added after registration) | `run_pipeline.py sensitivity` | release bundle | `<run_root>/sensitivity/` |
| Post hoc analyses (not registered) | `run_pipeline.py posthoc` | registered outputs | `<run_root>/posthoc/` |
| Exploratory hidden Markov model (not registered) | `python -m fsms.exploratory` | registered outputs, postictal EEG | `<run_root>/exploratory/hmm/` |

```
clips (EDF) -> HEPPy EEG/ECG preprocessing -> manifest
            -> microstates (K = 2..7, free-energy elbow, template matching)      MATLAB + SPM
            -> CSI/CPI native table
            -> window metrics (matrix, tensor, CSI, CPI) -> event labels
            -> de-identified release bundle
            -> inclusion checkpoint   (bound to the preregistration id)
            -> statistics             (reads only the release bundle)
            -> post hoc analyses      (not registered)
```

The patient data are not in this repository and cannot be shared publicly. Every stage reads its inputs from the
paths in a local configuration file (`config/study.json`, ignored by git).

## Requirements

* Windows 10/11, Python 3.12 (exact package versions in `requirements-lock.txt`).
* For the full pipeline only: MATLAB R2025a with [SPM](https://github.com/spm/spm) (`spm_mix`) and EEGLAB on the
  MATLAB path. The statistics and post hoc analyses need Python only.
* Vendored, modified third-party code in `external/` ([HEPPy](https://github.com/dr-r-kan/HEPPy) and
  VG-microstates), pinned by tree hash in `external/PROVENANCE.json`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests      # synthetic tests, no study data
.\run_pipeline.ps1 preflight --config config\study.json --deep    # environment, MATLAB, SPM, EEGLAB
```

## Reproducing the results

Copy `config/study.example.json` to `config/study.json` and set the paths (see `docs/RUNBOOK.md`). Then:

```powershell
# 1. everything up to the inclusion checkpoint; prints the final sample and stops
.\run_pipeline.ps1 run --config config\study.json --prereg-id nuf95
# 2. the registered statistics
.\run_pipeline.ps1 run --config config\study.json --prereg-id nuf95 --through stats
# 3. the (non-registered) sensitivity analysis and post hoc analyses
.\run_pipeline.ps1 sensitivity --config config\study.json --prereg-id nuf95
.\run_pipeline.ps1 posthoc --config config\study.json
# check that every stored output is current with the code and data (runs nothing)
.\run_pipeline.ps1 status --config config\study.json --verify --prereg-id nuf95
.\run_pipeline.ps1 posthoc --config config\study.json --status
```

Every stage is idempotent: it records a fingerprint of its parameters, code and upstream outputs, and a rerun with
nothing changed executes nothing. The statistics refuse to run without an inclusion checkpoint for the same
preregistration id, and refuse to run if the release bundle changed after the checkpoint.

With only the release bundle (for example under a data-sharing agreement), the registered statistics can be rerun
without MATLAB or the raw data; the output is byte-identical to the published results:

```powershell
.\.venv\Scripts\python.exe -B -m fsms.stats --release <release_dir> --out <out_dir> --prereg-id nuf95
```

Running the full pipeline from the clips takes about 12 hours on a workstation (preprocessing about 8 h, microstate
fitting about 3 h); the statistics a few minutes; the post hoc analyses about 40 minutes.

## What the registered statistics do

All analyses are at participant level, FS-only against ES-only participants, with four outcomes (JS, kappa, CSI,
CPI), run separately for the tensor (primary) and the matrix (secondary). See
[`docs/STATISTICAL_ANALYSIS.md`](docs/STATISTICAL_ANALYSIS.md) and the registration text
[`docs/PREREGISTRATION_DETAILS.md`](docs/PREREGISTRATION_DETAILS.md).

1. **A1** mixed ANOVA, group x condition (interictal vs the final minute before onset), with post-hoc tests;
2. **A2** change from the 20-10 minute block to the final minute, FS vs ES;
3. **A3** linear mixed model of the change in JS and kappa over the last ten minutes;
4. **A4** logistic regression of seizure type on the JS change and the autonomic arousal axis a = (CSI - CPI)/2;
5. **E1** (exploratory) hypomotor vs hypermotor functional seizures.

Multiplicity: Holm's procedure over the outcomes within each family.

## Data release and privacy

* `run_root/release/` is a self-contained bundle ([`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md)) with
  pseudonymous identifiers only. A leakage audit scans it, the results and the post hoc results for source
  identifiers, file names, paths, e-mail addresses and dates, and fails if it finds any.
* Never publish `run_root/private/` (pseudonym key), `analysis/`, `heppy_output/`, `vg_microstates/`, `logs/`,
  `posthoc/work/` or `exploratory/hmm/work/`: they contain source identifiers.

## Layout

| Path | Purpose |
|---|---|
| `run_pipeline.py`, `run_pipeline.ps1` | single entry point (the `.ps1` uses the project environment and allows one run at a time) |
| `fsms/pipeline.py`, `config.py`, `ledger.py`, `atomic.py` | stage runner, configuration, idempotency ledger |
| `fsms/heppy/`, `clips/`, `manifest/`, `autonomic.py` | preprocessing, manifest, CSI/CPI native table |
| `fsms/matlab/` | microstate stages (K selection, template matching, hierarchy, exact backfit) |
| `fsms/metrics.py`, `windows.py`, `labels.py` | transition-grammar measures, onset-aligned windows, event labels |
| `fsms/eligibility.py`, `release.py`, `checkpoint.py` | inclusion rules, de-identified bundle, checkpoint |
| `fsms/stats/` | registered statistics |
| `fsms/sensitivity.py` | sensitivity analysis S1 |
| `fsms/posthoc/` | post hoc analyses ([`docs/POSTHOC.md`](docs/POSTHOC.md)) |
| `fsms/exploratory/` | exploratory hidden Markov model ([`docs/EXPLORATORY_HMM.md`](docs/EXPLORATORY_HMM.md)) |
| `fsms/fixture/` | builds a small test study from public Temple University EEG recordings with synthetic labels |
| `external/` | vendored HEPPy and VG-microstates with provenance |
| `docs/` | methods, data dictionary, statistical analysis, registration text, runbook, MATLAB notes |
| `tests/` | synthetic unit and integration tests; opt-in slow fixture test |
