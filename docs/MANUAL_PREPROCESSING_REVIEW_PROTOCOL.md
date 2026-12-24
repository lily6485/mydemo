# Manual EEG preprocessing review protocol (draft; not frozen)

Status: **draft implementation protocol only**. This document does not supply missing scientific thresholds, accept/reject any component or epoch, or authorize confirmatory analysis. Its purpose is to make the source-study manual decisions auditable and keep them separate from connectivity feature extraction.

## Scope and fixed boundaries

- Source dataset: OpenNeuro `ds003838`, version `1.0.6`, Git commit `2b2929557878cbd1278c7ef5281f6f875b74152a`.
- Source method: Kosachenko et al. (2023), *EEG and pupillometric signatures of working memory overload*, Psychophysiology, 60(6), e14275.
- Published sequence to reproduce: 1–45 Hz filtering, average reference, AMICA, removal only of clearly ocular components and components mapped to a single electrode and clearly distinguishable from EEG, -1.5 to +3.5 s item epochs, visual residual-artifact epoch rejection, then the source-paper CSD/Morlet steps.
- The 64-person, nine-complete-block cohort is primary. `sub-094` (eight blocks) stays separate as sensitivity-only. Do not mix the 86-person behavioral cohort into EEG N.
- Do not alter the blueprint's wPLI² network estimand, theta band, split definitions, held-out participant unit, paired reciprocal directions, or participant-level bootstrap.

The short `sub-033` AMICA feasibility windows are engineering diagnostics, not full-recording source preprocessing. A diagnostic fit cannot unlock the cohort pipeline.

## Gate A — admit an AMICA result for human component adjudication

Before a component packet is issued for review, the provenance record must show:

1. Full recording and participant identity, BIDS dataset version/commit, AMICA source commit/binary, channel names/order, sampling rate, declared BIDS channel units and actual AMICA input units.
2. The exact input scaling and numerical parameter file, plus the AMICA log's echoed runtime values for relevant stopping and rank parameters. The echoed values must match the declared values; a parameter file alone is insufficient.
3. Matrix dimensions derived from the actual output files using the pinned upstream reader semantics. Do not force W to equal requested `pcakeep`; record the actual effective dimension and the full data-space S/mean dimensions.
4. Finite-value and matrix-shape checks, an explicit stop reason, iteration count, final log-likelihood and the final reported gradient/update norm.
5. A convergence decision based on an explicitly documented AMICA stopping criterion. Exit code 0, finite matrices, or reaching `max_iter` alone does not establish convergence.

If any item is missing or inconsistent, label the run **not eligible for component adjudication**. Preserve its diagnostic files privately, mark the run superseded or failed as appropriate, and do not pass its maps into a review packet or connectivity preprocessing.

The first short `sub-033` candidate bundle was later found to use MNE volts where the pinned BIDS `channels.tsv` declares microvolts, and its scientific-notation parameter strings were misread by the pinned Fortran fixed-format parser. It is explicitly superseded and must not be used for component adjudication. See the run README and manifest on private branch `results/sub033-official-amica-51552760856`.

## Gate B — human component adjudication

The source criterion is qualitative: remove clearly ocular components and components mapped to a single electrode and clearly distinguishable from EEG. This protocol does not turn that wording into an automated score or numerical cutoff.

For every component, preserve its native W-file component ID and record:

- reviewer and review date;
- decision: clearly ocular / single-electrode and clearly distinguishable / retain as EEG-like or other / uncertain;
- action: remove / retain / defer;
- evidence notes referring to the spatial map, activation spectrum and any available activation time course;
- whether the decision was independently reviewed or required adjudication, according to a review arrangement that must itself be agreed and documented before cohort use.

Kurtosis, activation variance, peak-channel index, energy fraction, or any other descriptive statistic may be shown as supporting information only. None may independently label or remove a component. Do not sort or renumber components without retaining a reversible mapping to the original W-file order.

Reviewers must not use recall score, trigger correctness, prediction output, or group outcome to decide whether a component is an artifact. Uncertain components remain unresolved; do not silently force them into keep/remove categories. No component is removed until a human decision is recorded.

A component-review CSV is an audit record, not a model-selection table. Its blank fields must remain blank until a human reviewer fills them.

Blank record files are provided at `templates/manual_component_adjudication.csv` and `templates/manual_residual_epoch_review.csv`. The component template retains native component IDs; the epoch template preserves source-event/sample provenance. Both are intentionally header-only and contain no automatic decisions.
A blank development QC freeze worksheet is provided at `templates/development_qc_freeze_record.csv`. Every decision field is intentionally empty and begins with `not_frozen`; the engineering pilot's 30-epoch threshold is not a default value.

## Gate C — visual residual-artifact epoch review

This review follows a valid, documented component decomposition and the human component decisions. It is separate from connectivity's fixed equal-count item sampling.

For each participant and each complete block, create a review inventory from the original BIDS task-item event table and the continuous recording. Preserve at least:

- participant, block, trial number, item position and sequence length;
- condition (memory/passive control), source event row and original event sample;
- the rounded sample actually used by MNE and its rounding offset;
- source epoch interval (-1.5 to +3.5 s), channel reference/units, and the preprocessing version;
- reviewer, review timestamp, epoch decision (retain / reject / uncertain), reason and notes.

Review the source-paper epoch interval, not just the later 0.1–1.9 s connectivity crop. Keep all original candidate epochs in the review inventory, including rejected and uncertain rows, so retention can be reconstructed by participant × block × condition × list length. Do not substitute the connectivity extractor's balanced subsample for the source trial inventory.

The visual packet must not show `partialScore`, trigger correctness, later model predictions, or outcome-derived annotations to the reviewer. Candidate reason labels (for example ocular residual, movement/muscle, electrode transient, clipping/dropout, line-noise contamination, other, uncertain) are provisional vocabulary only; the final reason taxonomy and any channel-level handling must be reviewed and frozen before confirmatory processing. Do not introduce an undocumented amplitude, gradient, or kurtosis rejection threshold.

No residual-artifact epoch is rejected by this document or by an automatic script. A human decision must be recorded for each epoch, and the rejected/uncertain rows remain in the audit table.

## Gate D — development QC review and freeze

Before applying preprocessing to the primary cohort, the project must review and freeze:

1. bad-channel definition and the count reported in the QC baseline (including whether the count comes from manual visual review, an automated candidate procedure, or both);
2. resting-signal-quality metric and its exact channels, frequency ranges, windows, aggregation and handling of line noise;
3. artifact reason taxonomy, reviewer procedure, and any channel-level treatment;
4. minimum retained epochs per participant × block × condition × list length (or the exact blueprint-compatible cell definition), including the action when the minimum is not met;
5. the source-item inventory and any event-selection rule used for the connectivity estimator.

The current PyPREP flags, 50-Hz-based resting quality proxy, pooled available-epoch count, and engineering-pilot minimum of 30 epochs are development candidates only. None is a frozen blueprint threshold. A freeze record must state the exact definition, rationale, development data used, date, code/config commit and sign-off; do not tune these choices against recall outcomes or held-out prediction results.

## After these gates

Only after a valid full-recording preprocessing recipe, human component decisions, human residual-epoch review, and QC/artifact/minimum-epoch rules are documented and frozen should the same fixed pipeline be run on all 64 primary participants. Keep `sub-094` in a separate eight-block sensitivity run.

Then report split-half reliability before prediction, compute the memory and passive negative-control comparisons on identical held-out participants, retain both reciprocal directions paired within participant, and use participant-level bootstrap resampling (at least 2,000 replicates). Empirical-condition simulations must use at least 500 replicates per scenario and be calibrated to the final eligible empirical cohort. None of these later steps is authorized by a single-participant diagnostic.

## Audit rules

- Store raw EEG and participant-derived review material only in the private repository; do not create public Actions artifacts.
- Keep immutable source data and AMICA run provenance; a corrected run supersedes but does not erase the earlier failed run.
- Do not upload raw EEG or AMICA input sample arrays in result branches.
- Never interpret a one-participant engineering result as a cohort finding.
- Never change the blueprint's estimator, sample split, validation unit or inference unit while implementing these review stages.
