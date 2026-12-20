# Covariate transition model (EXPLORATORY)

**Status: exploratory, not preregistered.** Not part of the registered analysis (OSF `nuf95`). It changes no
registered output. The model was chosen without diagnosis labels, and its specification was committed
(`docs/covtrans_prespec.json`, commit `60c63bf`) before any FS vs ES comparison of its scores was run.

## What it is, in plain words

The registered analysis describes how the brain moves between the four EEG microstates (A, B, C, F) with a
*transition matrix*. For each state, the matrix gives the probability of jumping next to each of the other
three. It then asks whether the final minutes before a seizure use a different matrix from the patient's own
interictal ("normal") recordings.

To bring the heart in, the registered analysis used an "autonomic tensor":

* each transition was split, softly, into four sub-tables according to whether the cardiac
  parasympathetic (CPI) and sympathetic (CSI) indices were rising or falling at that moment;
* each of the four sub-tables was then compared with the patient's reference.

The covariate transition model replaces the four sub-tables with **one** model in which the heart enters as a
continuous number:

    P(next state = j | current state = i, heart)  =  softmax_j( a_ij + b_ij x heart )

* **a** is the ordinary transition matrix, on the log-odds scale.
* **b** says how each transition probability shifts as the heart variable changes. With b = 0 the model *is*
  the ordinary matrix.

The heart variables tried were:

* heart rate;
* a vagal index (ln RMSSD over the same 15-s window as CSI/CPI, after removing ectopic beats), each relative
  to the patient's own waking interictal level;
* their rates of change;
* the cardiac phase, meaning where in the heartbeat cycle the transition happened.

Each patient's model is pulled part of the way towards the average patient. In statistical terms this is
partial pooling: penalised likelihood with a Gaussian prior centred on a diagnosis-blind cohort mean. Patients
with only a few minutes of data then borrow strength instead of producing noisy, extreme estimates.

Each preictal seizure is scored with three measures:

* **Deviation:** how much the brain's switching in the final minutes departs from the patient's interictal
  model *at the same cardiac state*. This is the KL divergence between the interictal model and the same model
  with penalised preictal intercept shifts.
* **Coupling change:** how much better the final minutes are described if the brain-heart slopes b are
  allowed to change as well.
* **Standardised surprise:** how unexpected the final minutes are under the interictal model.

Each score is **calibrated** against the same patient's own interictal minutes, each one scored by a model
refitted without it. The reported value is therefore the excess over what an unremarkable minute of that
patient's interictal data gives.

## Why we did it

1. **The tensor splits the data four ways.** Each sub-table gets about a quarter of the transitions, so every
   quadrant estimate is noisier than the matrix, and the quadrant boundaries are arbitrary.
2. **Gradients are noisy.** The quadrants depend on the *slope* of a 15-s cardiac index, which is a derivative
   of an already noisy estimate. The post hoc work found that cardiac *levels* (heart rate, CSI/CPI level),
   not their direction of change, carry the group differences.
3. **The matrix already gave the tensor's result.** In the registered and post hoc analyses the matrix and
   the tensor led to the same conclusions, and the matrix classified slightly better. The tensor was adding
   noise, not information.
4. **Reference length.** The registered deviation (excess Jensen-Shannon divergence from a count table)
   depends on how long the interictal reference is. A 7-minute reference makes an unchanged brain look more
   deviant than a 23-minute one, and waking references are short (median about 6 minutes). Comparing patients
   with different reference lengths is then unfair. Both the shrinkage and the per-patient calibration are
   designed to remove this.
5. **Reuse.** The model works for any labelled state sequence with R peaks (the `covtrans` package is
   dataset-agnostic). It can therefore be applied unchanged to another cohort, such as the Aybek FND data
   with SDQ-20 scores.

## What was done

| Step | Code | Uses diagnosis? |
|---|---|---|
| Per-transition table: every microstate change in interictal recordings and the final 10 preictal minutes, with heart rate, ln RMSSD (0/5/15 s lags), rates, cardiac phase, R-peak distance, the registered tensor's quadrant weights, CSI/CPI and the EEG sleep probability of the minute | `fsms/posthoc/covtrans_data.py` | no |
| Model choice on waking interictal data only: blocked 5-fold CV (3-minute blocks), held-out log-likelihood per transition, 20 covariate sets x prior grid, plus the registered tensor and matrix as references; fixed choice rule (simplest model within 1 SE of the best) | `fsms/posthoc/covtrans_select.py` | no |
| Prespec written and committed | `docs/covtrans_prespec.json` | no |
| FS vs ES group tests and robustness checks | `fsms/posthoc/covtrans_test.py`, `covtrans_report.py` | yes |

Run with `run_pipeline.py posthoc --config config/study.json --only covtrans_test` (steps `covtrans_data`,
`covtrans_select` and `covtrans_test`, all ledgered like the other post hoc steps). Package tests:
`python -m unittest tests.test_covtrans`. These include recovery of a, b and d on simulated chains, the check
that b = 0 gives the matrix, and the check that a segment drawn from the reference model scores about 0 at
reference lengths from 5 to 25 minutes.

## Results

All results below are **exploratory**. Participants are FS-only vs ES-only (dual diagnosis excluded) and
seizure scores are averaged per participant. AUC > 0.5 means higher in FS. The CI is a stratified participant
bootstrap (2000). The cross-validated AUCs come from a one-feature L2 logistic regression (LOSO, and the
mean of 100 x stratified 5-fold, with the 5th-95th percentile in brackets). Tables and figures:
`C:\Users\Admin\FS_MS_work\covtrans\covariate_transition_model\` (copied to the 18 Dec briefing folder
under `tables\covariate_transition_model\`).

### 1. Model choice (label-free, 134 participants, waking interictal, `model_choice.csv`)

Held-out log-likelihood per 1000 transitions, relative to the partially pooled plain matrix (M0). Each
model uses its best prior.

| Model | Gain vs M0 |
|---|---|
| HR level + cardiac phase (best) | +0.46 |
| cardiac phase only (**chosen**: simplest within 1 SE of the best) | +0.37 |
| HR + vagal level + phase | +0.38 |
| HR level, or HR + vagal level, without phase | +0.01 to +0.09 |
| HR + vagal + rates of change (M4) | -0.15 to +0.24 |
| registered matrix (no pooling) | -0.12 |
| registered soft-quadrant tensor (M1) | **-0.46** (worst of all) |

All differences are tiny: half a nat per thousand transitions. **Heart rate and vagal level add essentially
nothing to the prediction of the next microstate.** The registered tensor predicts *worse* than a plain
matrix, which confirms that the quadrant split adds noise. The only covariate that helps is the cardiac
*phase*, and the artefact check (section 4) shows that this is mainly transitions into and out of map A
in the 100 ms around the R peak, i.e. residual cardiac-field artefact rather than brain-heart coupling.
Lags of 5 or 15 s did not help. The frozen model is therefore the pooled matrix with a cardiac-phase nuisance
term (lam_a 10, lam_b 1000). Heart-rate and vagal coupling is reported descriptively with the HR + vagal
model (same priors).

### 2. FS vs ES group tests (frozen; primary score = calibrated deviation `deviation_kl_excess`)

| Analysis | n FS / ES | g | MW p | AUC [95% CI] | LOSO | 5-fold x100 |
|---|---|---|---|---|---|---|
| Waking, biomarker set | 60 / 18 | 0.55 | 0.003 | 0.73 [0.58, 0.86] | 0.67 | 0.71 (0.69-0.73) |
| Waking, strict rerun set | 60 / 20 | 0.58 | 0.001 | 0.75 [0.61, 0.87] | 0.71 | 0.74 (0.73-0.76) |
| All patients, sleep probability as covariate | 76 / 53 | 0.50 | <0.001 | 0.70 [0.60, 0.79] | 0.66 | 0.69 (0.67-0.70) |
| ... final minutes awake | 72 / 28 | 0.38 | 0.069 | 0.62 [0.49, 0.73] | 0.53 | 0.60 (0.58-0.61) |
| ... final minutes uncertain | 11 / 14 | 0.87 | 0.007 | 0.83 [0.63, 0.97] | 0.70 | 0.78 |
| ... final minutes asleep | 2 / 28 | - | - | not tested (2 FS) | | |

Secondary scores (waking biomarker set):

* standardised surprise: g 0.56, p = 0.009, AUC 0.71 [0.57, 0.83];
* uncalibrated deviation: AUC 0.68;
* ||d||: AUC 0.67;
* coupling change (letting the slopes change preictally): AUC 0.49 [0.34, 0.64], i.e. no group difference.

In the all-patient analysis the coupling change is *higher in ES* (AUC 0.39, p = 0.031). This most likely
reflects sleep (55% of ES final minutes are asleep), because it is absent in waking EEG.

**Against the existing markers, on the same participants** (paired bootstrap of the AUC difference, new
minus old):

| Analysis | vs registered matrix JS change | vs prediction-error marker KL |
|---|---|---|
| Waking, biomarker set | +0.035 [-0.04, 0.11], p = 0.38 (0.73 vs 0.69) | -0.011 [-0.07, 0.04], p = 0.74 (0.73 vs 0.74) |
| Waking, strict set | +0.046 [-0.03, 0.12], p = 0.22 (0.75 vs 0.71) | (KL not available for this set) |
| All patients | +0.036 [-0.02, 0.09], p = 0.19 (0.70 vs 0.66) | -0.001 [-0.05, 0.04] (0.70 vs 0.70) |

The new score separates the groups as well as the earlier markers, a few AUC points above the registered
JS change and level with the prediction-error marker. None of the differences is significant. It does
**not** outperform them.

**Coupling slopes** (descriptive HR + vagal model, waking biomarker set,
`coupling_slopes_descriptive_wake_biomarker.csv`):

* All slopes are tiny: |b| about 0.01 log-odds per SD of heart rate.
* Of 24 FS vs ES slope comparisons, 2 have uncorrected p < 0.05 (A->C with HR, ES more negative; F->C with
  vagal level). This is about what chance gives.
* The slopes do not change preictally in either group: of 48 tests of the preictal change, 2 have
  uncorrected p < 0.05.

### 3. Reference-length stress test (label-free, waking interictal halves; true deviation 0)

`stress_test_summary.csv`, `figures/deviation_vs_reference_length.png`. The reference was the first 5, 7,
10 or 15 waking minutes of the first half of a participant's waking interictal data. The test was the first
3 minutes of the second half.

* In the 15 participants with enough data for every length, **neither the registered excess JSD (about 0.007
  at every length) nor the new deviation (raw about 0.025, calibrated about 0.018) changed with reference
  length.**
* The standardised surprise rose from 0.5 to 1.3 as the reference lengthened.
* The calibrated deviation is not 0 here because the two halves come from different times (often different
  clips). Ordinary within-patient drift is real, so "true deviation 0" does not hold exactly.

This test therefore did **not** reproduce the reference-length fragility that motivated the change. With
only 15 participants having 18 or more waking minutes, it is weak. The simulations in the unit tests show
that the raw deviation is inflated by short references when the covariates drift, and that calibration
removes this.

Equal 10-minute references for everyone left only 14 FS / 9 ES. The primary AUC was 0.63 [0.41, 0.85],
p = 0.33, against 0.635 for both the JS and KL comparators on the same 23 participants. This is too small to
say anything.

### 4. Cardiac artefact check

The chosen model was rerun with cardiac phase and without transitions within 100 ms of an R peak:

* primary AUC 0.735 [0.59, 0.86], g 0.53, p = 0.003, unchanged from 0.73;
* surprise AUC 0.68.

The cardiac-phase slopes involving map A shrink from a mean |b| of 0.022 (cosine term, FS) to 0.004 once the
peri-R transitions are removed. So the phase effect that won the model choice is mostly residual
cardiac-field artefact around the R peak, and the group result does not depend on it.
`artefact_check_slopes_involving_A.csv` lists every slope involving A in each run.

### Bottom line

* Treating the heart as a continuous covariate is the cleaner model, and it shows that heart rate and vagal
  tone carry almost no information about the next microstate (in these data the brain-heart "coupling" the
  tensor was built to capture is close to nil).
* The registered tensor is the worst predictive model of those tried.
* A partially pooled matrix with a calibrated deviation score separates FS from ES about as well as the
  previous markers: AUC about 0.73 waking, 0.70 all patients. It also keeps all 53 ES patients when sleep is
  a covariate, but it does not beat the prediction-error marker.
* The group difference is mostly carried by brain dynamics, not brain-heart coupling.

### Deviations from the plan and data problems

* **Calibration unit.** The plan used held-out 3-minute interictal blocks. I used single minutes
  (leave-one-minute-out, at most 30) because the median waking interictal reference is only about 6 to 8
  minutes, which leaves 0 to 2 such blocks. This was decided and written into the prespec before any group
  test.
* **CV cap.** The model-choice CV used at most the first 30 waking minutes per participant, for speed (two
  participants have more than 300 minutes).
* **Prior weights.** The diagnosis-blind cohort prior includes DD participants, since it uses no labels.
* **Model choice fixes.** The first model-choice run had a numerical bug (an empty-axis einsum in the M0
  model gave NaN for a few folds), so it was fixed and rerun in full before the prespec was written. A
  rare L-BFGS failure is now retried.
* **F: drive.** The F: drive stalled during the run. The group tests were run with the same code
  (`fsms/posthoc/covtrans_report.py`) from copies of the inputs on `C:\Users\Admin\FS_MS_work\covtrans_inputs`
  (driver `run_test_on_c.py` there), and outputs were written to C:, not to the `posthoc` folder on F:. The
  `covtrans_test` ledger record and the results leakage audit have therefore not been run. Identifiers in
  the outputs are the release pseudonyms only (P###, P###_R##).
* **SDQ-20 / DES.** None exist for this cohort. This was checked on 18 Dec: keyfiles, analysis database and
  run outputs.
* **LOSO with one feature.** The LOSO AUC with a single feature is biased downwards and can be 0 for a null
  feature, as in the earlier biomarker work. The 5-fold figures are the better guide.
* **Prior look at the data.** While debugging, I saw per-seizure scores of four FS patients (no group
  comparison) before the prespec was frozen. This did not affect the label-free model choice.
