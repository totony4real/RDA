# Core interface

The core accepts a PyTorch module implementing
`model(noisy_window, local_times) -> prediction`. State shape is `[J,L,D]`,
time shape is `[J,L]`, and predictions have the state shape. Models return
epsilon or clean-state predictions according to `RollingVP(objective=...)`.
There is no dataset-specific reshape or model constructor in the core.

`RollingVP(model, (L,D), commit_index=H, beta=...)` owns coefficients and
training times. `sde.loss(clean_windows)` samples the noise profile and Gaussian
noise. `PhysicalVP(sde, scale)` changes state units for inference while keeping
the model in normalized coordinates.

`mmps` takes the noisy window, local times, a clean-window observation function,
its Jacobian-vector action, observed values and noise variance. All observation
functions return `[J,M]`. Choose `solver="dense"` or `solver="gmres"` explicitly.
The return value is an additive epsilon correction, before stabilization and
guidance strength. See `examples/cpu_filter.py` for a complete CPU example.

`RollingFilter` consumes an already-noised initial window and a mapping of
absolute observation times to values. `run(initial_window, observations,
first_time, length)` yields `(time, ensemble)` pairs. Only observations in the
current causal history/current interval reach guidance. Each yielded ensemble
is a clone, while the internal revised window continues into the next step.
An optional callback receives a cloned window; it must not consume random
numbers when exact reproducibility is needed.

Adapters implement startup explicitly. `shift_first=True` is for a window
prepared at the preceding cycle's endpoint, as in the selected L63 experiment.
SQG prepares a window at the restart level and uses `shift_first=False`.
`passes` is the method's renoise/denoise refinement count, not an ablation mode.

Non-finite filtered states raise an error instead of silently producing a
partial successful result. Models and observation operators must be
differentiable with respect to their state inputs for MMPS.
