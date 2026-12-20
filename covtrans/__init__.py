"""covtrans: covariate-dependent microstate transition models with partial pooling.

EXPLORATORY.  Not part of the registered FS_MS analysis (OSF nuf95).

The registered analysis summarised brain-body coupling with an "autonomic tensor": every microstate transition was
split softly into four quadrant tables according to whether the CPI and CSI *gradients* were rising or falling, and
each quadrant table was compared with the patient's interictal reference.  This package replaces the four tables
with one model in which the heart enters as a continuous covariate:

    P(next state = j | current state = i, x)  =  softmax_j( a_ij + b_ij . x ),   j != i

``a`` is the patient's ordinary transition matrix on the logit scale and ``b`` says how each transition probability
moves with the cardiac covariates ``x`` (for example heart rate and a vagal index, z-scored to the patient's own
interictal levels).  With ``b = 0`` the model *is* the plain transition matrix.  Each patient's parameters are
estimated by penalised maximum likelihood, pulled towards a cohort mean (a Gaussian prior, i.e. partial pooling) so
that patients with little data borrow strength from the others; the cohort mean is estimated without diagnosis.

The package is dataset-agnostic (numpy/scipy/pandas only):

* :mod:`covtrans.cardiac`  heart rate and vagal index from R-peak times; covariates at arbitrary times
* :mod:`covtrans.design`   run-length collapse of label sequences and the per-transition design table
* :mod:`covtrans.model`    the penalised multinomial-logit transition model and the cohort prior
* :mod:`covtrans.scores`   deviation, coupling-change and standardised-surprise scores of a test segment
* :mod:`covtrans.tensor`   the registered soft-quadrant tensor as a predictive model (reference only)
* :mod:`covtrans.stats`    group comparison helpers (Hedges g, AUC with bootstrap CI, cross-validated logistic)
"""
from .model import Params, TransitionData, fit_patient, cohort_prior, log_prob, probabilities  # noqa: F401
from .design import collapse_runs, transition_table  # noqa: F401
from .scores import deviation, coupling_change, standardised_surprise  # noqa: F401

__version__ = "0.1.0"
