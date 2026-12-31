# AMICA sub-096 optimizer diagnostic 13

Status: protocol prepared; no optimizer parameters or model arrays have been changed by this document.

## Immutable starting point

- Participant: `sub-096`
- Source checkpoint: `lily6485/cogsci2027-network-stability-13`, branch `checkpoints/amica-sub-096-recovery-1358-13`
- Source commit: `fc6fa7d517b7cb2d8950d87c1b19c3303cab7f0d`
- Captured state: iteration 1358, after evaluating `LL[1358]` and before `update_params`
- Input SHA-256: `c6520e4f0cbb35eb787395fde0738f994bd8b15924c4450375b4ac02001ee973`
- AMICA upstream: `sccn/amica@2b364cd4a995c057a06409de55f0b8ada8a0f1d8`
- Seed / threads: `28387861` / `4`
- The source checkpoint and Stage 5 branch are read-only controls. All diagnostic outputs must use new, isolated experiment branches ending in `13`.

## Evidence motivating the experiment

The validated replay reproduces all 158 historical records from iterations 1201–1358. The best known likelihood remains at iteration 1358:

- `LL[1358] = -2.7239329238471224`
- `nd[1358] = 0.0031697736`
- `lrate = 0.125`, `newtrate = 0.125`

The archived Stage-4 log then shows:

| Iteration | Learning rate shown | Log-likelihood |
|---:|---:|---:|
| 1358 | 0.1250000000 | -2.7239329238 |
| 1359 | 0.1250000000 | -2.7239329248 |
| 1360 | 0.1250000000 | -2.7239329267 |
| 1361 | 0.0625000000 | -2.7241556879 |
| 1362 | 0.0625000000 | -2.7241541681 |
| 1363 | 0.0625000000 | -2.7241549016 |
| 1364 | 0.0625000000 | -2.7241554545 |
| 1365 | 0.0312500000 | -2.7242678464 |
| 1368 | 0.0156250000 | -2.7243252529 |

This localizes the sharp deterioration: the first two decreases are tiny, then the update following iteration 1360 is associated with a much larger likelihood loss. The source code checks the likelihood at the start of each loop, reduces learning-rate controls after a decrease, and only then calls `update_params`. It does **not** restore the previous parameter arrays when a decrease is detected.

At the pinned upstream source:
- likelihood comparison and rate reduction: `amica17.f90`, around lines 1057–1103;
- update application: around lines 1117–1129;
- Newton update of `A`: around lines 1905–1917;
- updates to `mu`, `sbeta`, and `rho`: around lines 1978–2019;
- rescaling and reconstruction: around lines 2022–2044.

The evidence points to the Newton/parameter-update transition as a high-priority hypothesis, not a proven single cause. The likelihood records alone cannot identify which parameter block caused the decline.

## Critical resume-boundary correction

The recovery checkpoint at iteration 1358 is deliberately captured **after LL[1358] is evaluated but before the corresponding `update_params` call**. A normal exact-state resume starts the loop at iteration 1359; by itself, that would skip the pending update that historically produced LL[1359]. Such a run would not be a valid baseline replay.

The diagnostic patcher therefore changes the resume loop coordinate from `resume_iter + 1` to `resume_iter`. This causes each arm to re-enter the native AMICA loop at iteration 1358: it recomputes the boundary likelihood and sufficient statistics, recalculates `Dsum`, executes the original likelihood-decrease and learning-rate decision logic, and reaches the original `update_params` call exactly once. This is preferable to manually invoking a subset of loop operations, which would omit determinant calculation, MPI collectives, or optimizer-control decisions. The saved RNG is restored at the pre-optimizer boundary. The only allowed patched-source fingerprint difference is the expected `amica17.f90` resume-coordinate change; all other source fingerprints and compiler/library checks remain enforced.

The first acceptance test compares the boundary re-evaluation at 1358 and requires the baseline to reproduce historical LL, learning-rate, and `nd` records for 1359–1362 within absolute tolerance `5e-10`. If it does not, stop; do not interpret either ablation. The native-loop replay changes execution position only, not estimator equations.

## Experiment 13-A: one-step controlled attribution

Use the iteration-1358 checkpoint as the identical starting state for every arm. Each arm gets its own fresh work directory and output branch; never resume one arm from another arm.

1. **Baseline replay:** original legacy settings, no estimator changes. Run only far enough to evaluate iterations 1359–1362. Require the baseline LL/lrate/nd records to reproduce the archived Stage-4 log within the established absolute tolerance of `5e-10`. If this fails, stop and investigate before interpreting any ablation.
2. **Newton-off arm:** same checkpoint, seed, data, binary/source profile and runtime; set only `do_newton=0` (or equivalently move `newt_start` beyond the diagnostic horizon, after confirming parser semantics). This tests whether the Newton update path is necessary for the sharp drop.
3. **A-update-off arm:** same baseline, set only `update_A=0`. This tests whether the unmixing-matrix update is necessary for the sharp drop.
4. If the first three arms are valid, add one-factor-at-a-time arms for `update_mu`, `update_beta`, `update_alpha`, `update_gm`, `update_c`, and `do_rho`. Do not combine switches in the initial attribution phase.

Record for each arm: LL at 1358–1362, per-iteration `nd` and learning-rate controls, stop reason, and norms/hashes of each changed parameter array (`A,W,gm,alpha,mu,sbeta,rho,c`). Keep all arms capped at four post-1358 likelihood evaluations; this is a diagnostic, not a convergence run.

## Acceptance and interpretation

- Baseline must reproduce archived values before any ablation result is interpretable.
- A single ablation is suggestive only if it changes the post-update LL trajectory while all other inputs and state are identical.
- A positive one-step LL change is not proof of convergence or model usability.
- Never promote an ablation output to component review or connectivity analysis.
- Do not overwrite the recovery-1358 branch, Stage-5 branch, or iteration-1200 source branch.
- Do not run Stage 6.

## Experiment 13-B: rollback design (not yet implemented)

Only after 13-A identifies the responsible update path, prototype transactional updates in a separate branch. The candidate design must snapshot every mutable model array and optimizer control immediately before `update_params`; evaluate the candidate likelihood; if it decreases beyond a predeclared numerical tolerance, restore the full snapshot, reduce the relevant step controls, and retry using a mathematically valid update. The implementation must account for MPI synchronization, scaling/rescaling, `W` reconstruction, and RNG state. A partial rollback of only `A` or only the scalar learning rate is not acceptable.

Do not implement rollback by merely reducing the learning rate after a decrease: the current source already does that, and it retains the worse parameter state. Do not assume the sufficient statistics can be reused after rollback until source-level mutation analysis proves they remain valid.

## Current status

- Protocol branch created: `experiments/amica-sub096-optimizer-diagnostic-13`.
- The diagnostic patcher is committed at `experiments/amica-sub096-optimizer-diagnostic-13/prepare_optimizer_diagnostic_13.py`.
- A manual-only GitHub Actions workflow is committed on `main`: `.github/workflows/amica-sub096-optimizer-diagnostic-13.yml`.
- The workflow performs baseline first, validates historical 1359–1362 equivalence, then runs Newton-off and A-update-off from separate copies of the same immutable checkpoint.
- The workflow re-enters the native AMICA loop at iteration 1358, recomputes the boundary likelihood and sufficient statistics, applies the original optimizer decision logic, and executes the pending `update_params` exactly once before proceeding to 1359. It whitelists only the expected `amica17.f90` resume-coordinate source fingerprint change; all other source fingerprints, compiler and linked-library environment checks remain enforced.
- Workflow registration is active, but no diagnostic optimizer run has been dispatched or started yet.
- No source checkpoint, Stage-5 checkpoint, or recovery checkpoint has been modified.
