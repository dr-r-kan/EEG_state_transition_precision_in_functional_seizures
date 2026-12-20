# Exploratory hidden Markov model of microstate transition regimes

**Not preregistered.** Nothing here is part of the registered analysis, changes a registered output, or is used
for inference. Code: `fsms/exploratory/`. Outputs: `<run_root>/exploratory/hmm/`.

## Question

The registered analysis scores each minute against the participant's interictal grammar. This analysis asks a
different question of the same sequences: do the recordings move between a small number of recurring *regimes* of
microstate dynamics, and does the time spent in each regime differ with clinical state (interictal, preictal,
postictal), diagnosis, seizure type and semiology?

## Data

* Recordings: every interictal and preictal recording of the registered run, plus the **postictal** segment of
  every seizure (20 minutes from the end of the seizure).
* Postictal segments are not in the registered pipeline. They are added without refitting anything:
  the same converter writes them to a separate folder; the registered segment quality rule is applied (a segment is
  dropped if any overlapping PyPREP chunk failed or interpolated more than the registered limit of its channels);
  each participant's **existing** microstate maps are backfitted to them (`backfit_frozen_maps.m`); CSI and CPI are
  standardised with the participant's registered interictal mean and SD.
* Participants need the registered interictal reference (at least 300 interictal transitions).
* Each recording is cut into 15-s bins. Preictal bins are aligned to seizure onset, postictal bins to seizure end.

## Model

For bin `b` of participant `p` the model sees

* the K x K counts of microstate changes (K = 4, no self transitions), and
* the log switching rate relative to the participant's interictal rate.

A hidden regime `s` tilts the participant's own interictal grammar:

```
P(to j | from i, regime s, participant p) = softmax_j( log reference_p[i, j] + theta_s[i, j] )
```

`theta_s = 0` is the interictal pattern, so regimes are deviations from each person's own normal and a
participant's individual grammar cannot become a regime. An interictal bin is left out of its own reference.
The switching-rate feature is Gaussian given the regime. CSI and CPI are **not** in the model; they are compared
with the regimes afterwards, so that link is not circular.

Dwell times: an ordinary HMM (geometric dwell) or a hidden semi-Markov model in which every regime is a chain of
2 or 3 sub-states with shared emissions (negative-binomial dwell).

Estimation: EM, several random starts, small ridge penalty on the tilts.

## Choices fixed before looking at results

* Participant-wise 5-fold cross-validated held-out log likelihood.
  * Number of regimes (2 to 7, ordinary HMM): the elbow of the curve, i.e. the largest distance above the chord
    joining the first and last candidate after scaling both axes. This is the rule the registered pipeline uses for
    the number of microstates.
  * Dwell model (1 to 3 phases at that number of regimes): the smallest within one standard error of the best.
  * Deviation from the first plan: a one-standard-error rule was planned for the number of regimes too. On a dry run
    without the postictal data the held-out likelihood rose with every added regime and the rule returned the largest
    candidate. It was replaced by the elbow rule before any clinical link was examined.
* Final model: best of 12 random starts. Regimes are numbered by their share of interictal time (R1 = largest).
* A grammar-only model (no switching-rate feature) is fitted as a check on what drives the regimes.

## Links to clinical features

All at the level of the participant (mean per recording, then mean over the participant's recordings):

| table | content |
|---|---|
| `occupancy_by_participant` | share of time in each regime by period (and seizure type) |
| `group_tests` | FS-only vs ES-only: share in each period and the changes between periods (Welch, Mann-Whitney) |
| `period_tests` | within participants: preictal vs interictal, postictal vs interictal, postictal vs preictal |
| `dd_paired_tests` | participants with both seizure types: their functional vs their epileptic seizures |
| `semiology_tests` | hypomotor vs hypermotor (participants whose seizures of a type are all one kind) |
| `timecourse` | share per minute from 20 minutes before onset to 20 minutes after the end |
| `trend_tests` | slope of the share within the preictal and the postictal 20 minutes |
| `autonomic_tests` | CSI and CPI in each regime relative to R1 |
| `switching_tests` | regime switches per minute |
| `control_other_recording_tests` | participants with two or more interictal recordings: every recording decoded against another single interictal recording, so interictal and peri-ictal recordings are treated alike |
| `reference_size_tests` | FS-only vs ES-only with the amount of interictal reference data as a covariate |

Holm-adjusted p-values are given within the two main tables; everything is exploratory.

## Run

```powershell
.\.venv\Scripts\python.exe -B -m fsms.exploratory postictal-prepare --config config\study.json
.\.venv\Scripts\python.exe -B -m fsms.exploratory postictal-backfit --config config\study.json
.\.venv\Scripts\python.exe -B -m fsms.exploratory bins   --config config\study.json
.\.venv\Scripts\python.exe -B -m fsms.exploratory select --config config\study.json --workers 8
.\.venv\Scripts\python.exe -B -m fsms.exploratory fit    --config config\study.json --workers 8
.\.venv\Scripts\python.exe -B -m fsms.exploratory link   --config config\study.json
```

`work/` holds intermediate files keyed by source identifiers and must not be published. `results/` holds the
report (`hmm_report.md`), figures and pseudonymised tables, and is checked by the same identifier audit as the
registered results.

## Limits

* The reference grammar is built from the interictal recordings, so interictal bins are close to it by
  construction. Preictal and postictal data come from other recordings; much of their distance from the reference is
  recording-to-recording variation. The two reference checks (added after the first results were seen) measure this:
  the interictal versus peri-ictal contrasts in the main tables overstate the change.
* FS-only participants have less interictal data than ES-only participants, and few of them have a second interictal
  recording.
* No quality rule was registered for postictal segments; the interictal/preictal rule is reused.
* Regime shares sum to one, so tests for different regimes are not independent.
