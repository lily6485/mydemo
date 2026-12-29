# PURSUE 40-trial within-block circular-shift simulation

This is a separate null-simulation procedure. It does not replace or alter the
participant bootstrap in `pursue_loso_model_cv.py`, and it is not the synthetic
AR(1) recovery analysis in `sequence_identifiability.py`.

## Locked randomization unit and order

- The input is the complete trial-level PURSUE table: 200 formal rows per
  participant, represented as five original blocks of 40 trials.
- For each replicate and each participant × original block, draw one integer
  circular offset uniformly from 1 through 39. The identity offset (0) is
  excluded.
- Apply the same offset jointly to all 15 frozen candidate-predictor columns
  in that block. This retains each predictor's circular sequence and the
  cross-predictor alignment while moving the predictor bundle relative to EEG.
- Never move values across participants or original blocks. The complete 40
  rows remain present during rotation, including trials that are excluded from
  the primary EEG analysis.
- Only after rotation, apply the unchanged `included_primary` flag and the
  existing non-missing physical-category restriction. EEG outcomes, trial
  identities, nuisance covariates, and inclusion flags are not shifted.

## Frozen LOSO analysis

The two candidate families remain distinct:

- Target-status family: the nine frozen binary-sequence predictors, with
  `inter_event_interval` as baseline.
- Physical-category family: the six frozen categorical-sequence predictors,
  with `same_category_interval` as baseline.

The primary outcome remains `CzPz_mean_300_600_uV`. LOSO folds preserve the
existing nuisance coding, training-only RT handling, predictor residualization,
within-condition scaling, and model formula. The implementation uses
training-fold sufficient statistics; unit tests compare its predictions and
metrics to the existing `fit_fold` implementation.

## Formal run and audit outputs

The formal run is exactly 2,000 replicates with seed `20261229`. Each
replicate produces one aggregate held-out-participant record per frozen model
(15 records per replicate), plus a per-block offset record for every
participant × block. The run validates complete block structure, iteration
counts, unique model/iteration keys, offset bounds, and output-file hashes.

Expected full-cohort audit dimensions are:

- 270 complete participants and 54,000 original trial rows
- 1,350 participant × block units
- 30,000 iteration/model records
- 2,700,000 replicate/block offset records
- 60 model × metric null-summary rows

The public Actions artifact contains simulation summaries and offset audit
records only. Raw EEG and trial-level EEG data are not uploaded. The private
research repository is the destination for the final report and conclusion.

## Interpretation

This is a within-block sequence-alignment null for the frozen candidate
predictors against the pre-ICA EEG outcome. It is exploratory: it does not
select a winning model or establish a neural mechanism, and it does not close
the blinded ICA-review gate.
