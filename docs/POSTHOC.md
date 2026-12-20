# Post hoc analyses (not preregistered)

These analyses were run after the registered statistics (OSF registration `nuf95`) to understand and extend the
registered results. None of them is part of the registered plan, none changes a registered output, and they should
be reported as post hoc. Code: `fsms/posthoc/`. Outputs: `<run_root>/posthoc/`.

```powershell
.\run_pipeline.ps1 posthoc --config config\study.json            # run every stale step
.\run_pipeline.ps1 posthoc --config config\study.json --status   # what is current, what would rerun
.\run_pipeline.ps1 posthoc --config config\study.json --only biomarker   # one step and what it needs
```

The command refuses to run until the registered `stats` stage has finished. It is idempotent in the same way as the
registered pipeline: each step records a fingerprint of its code, the registered outputs it reads and its upstream
steps in `<run_root>/posthoc/state/`, and a second run with nothing changed executes nothing. After every run the
results folder is audited for source identifiers (same audit as the release bundle) and
`<run_root>/posthoc/results_manifest.json` lists the SHA-256 of every result file.

| Folder | Contents | Publish? |
|---|---|---|
| `posthoc/results/` | tables and figures, pseudonymous identifiers only | yes |
| `posthoc/work/` | per-window tables keyed by source file paths, state-restricted datasets | **no** |

The whole run takes about 40 minutes; almost all of it is `vigilance_features`, which reads every preprocessed FIF.

## Steps

| Step | Question | Main outputs (`posthoc/results/...`) |
|---|---|---|
| `vigilance_features` | spectral features of every 60-s analysis window | (work only) |
| `vigilance_scoring` | is each window awake or asleep? | `vigilance/*.csv` |
| `window_counts` | per-window transition counts for the biomarker | (work only) |
| `state_datasets` | do the registered A1/A2 results hold in waking EEG only? | `state_reruns/{all,wake,wake_uncertain}/` |
| `autonomic_checks` | why is the ES autonomic pattern reversed? | `autonomic/tables`, `autonomic/figures` |
| `cardiac_field` | is any microstate locked to the heartbeat? | `cardiac_field/tables` |
| `classifier` | does sleep/wake state explain FS-vs-ES classification? | `classifier/state_classifier_results.csv` |
| `biomarker` | an exploratory prediction-error biomarker | `biomarker/*.csv` |
| `figures` | microstate maps; hypomotor vs hypermotor FS | `figures/`, `semiology/` |

### Vigilance scoring (`vigilance.py`)

Relative band power (1-45 Hz) over central, posterior, frontal and temporal channels of the preprocessed EEG, on
the registered window grid. A two-component Gaussian mixture on three standardised log ratios (central slow/fast,
central spindle-band/fast, posterior alpha/slow) gives each window a sleep probability; below 0.2 is *wake*, above
0.8 *sleep*, in between *uncertain*. The scoring never sees clock time or heart rate, and is checked against both
(`state_share_by_clock_hour.csv`, `heart_rate_by_state.csv`). Clock time comes from the study database
(`analysis_database.csv`, `time_basis`, `raw_start`, `edf_start`, `start`).

### State-restricted reruns (`state_data.py`)

For a set of allowed vigilance states, windows in other states are removed *before* anything else: the
participant's interictal reference grammar, interictal means and CSI/CPI centring are rebuilt from the allowed
interictal windows, then the registered eligibility rules and the registered A1 and A2 code run unchanged.
`all` keeps every window and reproduces the registered sample, `wake` keeps waking windows only, and
`wake_uncertain` adds the uncertain ones. The sample shrinks sharply in `wake` (most ES final minutes are asleep).

### Autonomic checks (`autonomic_checks.py`)

Final-minute heart rate, CSI and CPI against each patient's interictal level split by the EEG state of that
minute and by clock time of onset (night = 22:00-07:00); CSI/CPI split into heart-rate and variability parts;
raw heart rate at 15-s resolution near onset; beat-to-beat measures with and without ectopic beats.

### Cardiac-field check (`cardiac_field.py`)

For a fixed random sample of 220 recordings, the share of each microstate across the cardiac cycle. Flat shares
mean no heartbeat locking.

### State-corrected classifier (`classifier.py`)

Participant-level FS-only vs ES-only logistic models, leave-one-subject-out with 2000 bootstrap CIs and 100 x
stratified 5-fold, comparing the registered predictor (JS + a) with state-only, state-added and state-residualised
models. Residualisation and standardisation constants are estimated inside each training fold.

### Prediction-error biomarker (`biomarker.py`)

Each patient's own interictal windows (waking only in `wake` mode) define a Dirichlet transition model; the
final three preictal minutes are scored against it (surprise, divergence, own entropy, volatility, arousal, the
part of surprise not explained by arousal, and its 10-minute slope). `unified` splits one joint brain-body
divergence exactly into cortical and coupling terms, or policy and action-conditioned transition terms. Features
were fixed before any testing; the classifier is cross-validated with a permutation p value. This is a candidate
for prospective testing, not a validated marker.

### Figures (`figures.py`)

Global microstate maps with template labels and |r| (from the release bundle), and hypomotor vs hypermotor FS
trajectories with a mixed model and a power table derived from the registered E1 effect sizes.

## Provenance and reproduction

These analyses were first run on 18 December 2026 as scratch scripts. They were moved into this package on
20 December 2026 with the computations unchanged and rerun from the registered outputs. Every table that exists in
both versions (vigilance labels, state reruns, classifier, biomarker, unified divergence, autonomic by state and by
clock time, semiology mixed model) is identical apart from rounding, and the `all` rerun reproduces the registered
A1/A2 tables. Differences from the scratch versions:

* the post hoc semiology power table reads the registered E1 effect sizes and group sizes instead of typed-in
  numbers (current hyper n is 43, not 44);
* the biomarker computes its scale floors in the same run instead of a two-pass run (same values);
* console printouts of the diagnostics are saved as tables;
* the illustrative "equation map" figure (`ai_equation_figure.py`) is not reproduced: its numbers were typed in.
