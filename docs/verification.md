# Numerical verification

The shared core is pinned at
`ba8ac3bc46185bcb812f02bc8346eca9bdd0099d` on both experiment branches.
Verification uses Python 3.11, PyTorch 2.5.1 with CUDA 12.4 and an NVIDIA RTX
5000 Ada Generation GPU. Full numerical records are in
[verification.json](verification.json), with branch-specific records under
`references/release-validation.json`.

## Scope

- 19 focused tests cover schedules, incremental re-noising, dense/GMRES MMPS,
  stabilization, causal observation access, history carryover, immutable
  committed outputs, checkpoint adapters, normalization and metric conventions.
- Short traces match the untouched source implementation bit-for-bit for both
  L63 frequencies and all three SQG observation settings.
- Full checks use one trajectory per reported setting: L63 sample 1 with
  1000 frames and 512 members; SQG trajectory 6 with 100 frames and 20 members.
- L63 full traces match both the original implementation and archived ensembles
  bit-for-bit. SQG comparisons use the archived paper ensembles and metrics.
- Regenerated observation cache arrays match the original L63 cache and all
  ten held-out trajectories in each SQG observation setting.

These checks do not constitute a new evaluation of every held-out trajectory.
Selected paper checkpoints and settings remain unchanged; no paper model was
retrained or retuned. Tiny synthetic training runs only exercise the new CLIs.

| Full trajectory | Comparison with archived paper ensemble |
| --- | --- |
| L63 high frequency, sample 1 | Bit-for-bit match |
| L63 low frequency, sample 1 | Bit-for-bit match |
| SQG sparse, trajectory 6 | Accepted: RMSE -0.75%, CRPS -0.61% |
| SQG multimodal, trajectory 6 | Bit-for-bit match |
| SQG saturating, trajectory 6 | Bit-for-bit match |

## Accepted sparse difference

For SQG sparse trajectory 6, the release gives RMSE 2.88843 and CRPS 1.50915,
compared with archived RMSE 2.91026 and CRPS 1.51844: differences of -0.75% and
-0.61%, respectively. This small metric difference was accepted for release
verification. Individual particles are not numerically identical; the archive
used an NVIDIA L4, while this check uses an RTX 5000 Ada. Identical seeds do not
guarantee identical CUDA random draws across GPU models. The exact
short-trace comparison on one machine checks the extraction independently of
this cross-hardware comparison. Original reference metrics are retained.

## Installation and isolation

Non-editable wheels were installed in a separate environment and their modules
imported from outside the source trees. Training, observation-cache generation,
evaluation and plotting CLIs passed small synthetic workflow checks. Both
experiment installers were also tested from a fresh full Git clone; installed
core Python files match the pinned Git objects byte-for-byte.

Source hashes and the original research Git status were checked before and
after this work and are unchanged. No research checkout imports, private paths,
large artifacts or public remote are included in the candidate. Licensing,
final citation metadata and public artifact hosting still require author
approval; see [release gates](release.md).
