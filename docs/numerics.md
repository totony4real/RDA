# Numerical conventions

States use `[member, window, flattened_state]`. The core never interprets the
flattened dimensions, except when an explicit spatial shape is supplied for FFTs.
The history length is the commit index H; L=H+1+W. Rolling restart time is 1/(W+1).
History and current slots share the local time; future slots have increasing
offsets. Initialization times are `clamp(u+j/L,0,1)`. Training samples this profile
with probability beta and the rolling profile otherwise. Both random draws are
retained even when beta is zero.

The cosine VP coefficient is `mu(t)=cos(acos(sqrt(eta))*t)^2` and
`sigma(t)=sqrt(1-mu(t)^2+eta^2)`. Incremental re-noising scales the signal by
`mu(b)/mu(a)` and adds variance `sigma(b)^2-r^2*sigma(a)^2`. Endpoint noise is
eta, not exactly zero. The physical wrapper scales both state and marginal noise.

MMPS returns **minus sigma times the likelihood score**, as an additive epsilon
correction. The sampler applies spatial low-pass, per-member RMS clipping, then
guidance strength. Dense and GMRES solvers are explicit alternatives. Dense
jitter and observation-covariance inflation are supplied by the adapter, never
silently imposed on GMRES. GMRES uses float64 Krylov arithmetic with model calls
in the input dtype.

The Fourier cutoff is a fraction of the maximum radial rfft2 frequency. It is
independent for every channel/frame/member. Zero disables filtering. Linear
schedules evaluate progress `(step+1)/steps`, with warmup and exponent retained.
The engine carries the latest revised window forward and clones committed
outputs. Only observations at or before the current physical time are selected.

## Metrics

- SQG: fair pointwise CRPS with pair denominator `2J(J-1)`, then mean over
  channels and space. J=1 reduces to absolute error. Not whole-field energy score.
- RMSE: error of the ensemble mean, averaged over state dimensions before root.
- L63 ES: Euclidean norm across all three coordinates, pair denominator `2J^2`.
- L63 SED: coordinate-marginal energy divergence against weighted BPF quantiles,
  with the original trapezoidal quantile weights and empirical J^2 pair term.
- SSR: unbiased member variance and mean squared error pooled before roots;
  the optional finite-ensemble factor sqrt((J+1)/J) is on by default.
- Aggregation conventions live in the adapters: L63 sample SD; SQG population SD.

L63 and SQG startup distributions intentionally differ. They are explicit in
their experiment adapters and documentation, not hidden defaults of the core.
