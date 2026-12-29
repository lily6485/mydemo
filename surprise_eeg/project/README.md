# PURSUE Visual Oddball compute mirror

This directory contains a minimal mirror of the private research code for the PURSUE independent-evaluation pipeline.

- Private source repository: `lily6485/cogsci2027-surprise-20`
- Private source branch: `compute/pursue-common-17`
- Private source commit at mirror time: `b6b3d1d13ff53880a7befcde012f4f61ade48d05`
- PURSUE dataset: OpenNeuro ds007056 / NEMAR on007056
- Pinned NEMAR source commit: `e23b1711983de2561c7dc40cc2736ed346a8d651`
- Dataset license recorded in the private manifest: CC0

The pipeline downloads the pinned public source files to the ephemeral GitHub-hosted runner. Raw EEG, trial-level tables, participant-level QC, source manifests, and per-subject model predictions are not committed or uploaded as workflow artifacts. Public Actions logs contain only aggregate run summaries; detailed stdout is redirected to the temporary runner filesystem.

The preprocessing uses the 17-sensor intersection present in all 286 indexed recordings. The primary Cz/Pz 300–600 ms ROI is unchanged. No missing sensor is relabeled or interpolated.
