# LocalEnsembleDA: dual-resolution control member and hybrid (static-ensemble) GETKF

Branch `mpas-jedi-4.0.1` (oops 1.13.0). Neither feature is part of upstream oops.

## 1. Control member (possibly at higher resolution)

```yaml
geometry: {...}            # ensemble resolution: solver, perturbations, ensemble H(x)
background: {...}
control geometry: {...}    # optional; control resolution (default: `geometry`)
control member: {...}      # single state, same valid time(s) as the background
driver:
  use control member: true
  recentering variables: [...]   # optional (default: state variables)
output control analysis: {...}   # x_c^H + I_{L->H}(mean(x_a) - x_c^L) on `control geometry`
output control increment: {...}  # optional
```

* The background ensemble is recentred on the control interpolated to the ensemble geometry.
  The shift x_c^L - mean(x_b) is applied to all state variables by default, interior points
  only. With a control at another resolution, set `recentering variables` explicitly if the
  model cannot interpolate some state fields (MPAS-JEDI: edge field `u`, integer fields such
  as `ivgtyp`); those would otherwise receive a wrong shift.
* Innovations, QC and obs errors come from H(control) at the control resolution
  (`hofx_control0`, `ombg_control`); obs rejected by the ensemble H(x) stay rejected.
* With `read HX from disk`, `hofx_control0` must have been written by the observer job.

## 2. Hybrid covariance with a static ensemble (deterministic GETKF and LETKF; EAKF: 2.2)

The modulated dynamic ensemble Z_e is augmented with the anomalies X_s of N_s static (e.g.
climatological) states:

    Z = [ sqrt(alpha infl) Z_e , sqrt((1-alpha) f_s (k-1)/(N_s-1)) X_s ]
    Z Z^T/(k-1) = alpha infl C o P_e + (1-alpha) f_s B_s       (infl = inflation.mult)

The mean is updated with the hybrid Kalman gain, `xa = xb + Z wa`. The members are updated
(`perturbation update`) either with the ensemble-only GETKF gain, `Xa = Xb + Z_e Wa_e`
(`ensemble`, default: spread reduced as P_e implies, as in EnVar-hybrid + EnKF systems), or with
the reduced gain of the hybrid covariance, `Xa = Xb + Z Wa` (`hybrid`: when f_s B_s exceeds P_e
the members lose more spread than the ensemble covariance implies). The static ensemble is not
updated. 3D (one valid time) only.
This is the batch (ensemble-space) equivalent of DART's static-ensemble hybrid (El Gharamti 2021)
and of the climatologically augmented LETKF (Kretschmer et al. 2015).

```yaml
local ensemble DA:
  solver: GETKF
  fortran ETKF: false              # required (Fortran core assumes neig*nens columns)
  vertical localization: {...}
  hybrid:
    static members:                # EITHER full states, read like `background`; dates = background
                                   # dates; their mean is removed
    # static perturbations:        # OR perturbation files (e.g. NMC f24 - f12) read as increments;
    #   members from template:     # MPAS-JEDI: stream name: ensemble (nearest time) and
    #     template: {date: ..., filename: ..., stream name: ensemble,
    #                transform model to analysis: false}
    # remove perturbation mean: true
    # static covariance: {...}     # OR samples of N(0, B_s) drawn online (section 2.1)
    # static sample size: 30
    # static perturbation variables: [...]   # subset of increment variables in the files;
    #                                        # the others get zero static perturbation
      members from template:
        template: {...}
        pattern: "%mem%"
        nmembers: 200
    weight: 0.5                    # alpha (weight of the dynamic covariance), prior if adaptive
    adaptive weight: false         # true: posterior mode of alpha given all innovations
    weight sd: 0.1                 # prior sd of alpha (adaptive only)
    weight file: alpha.txt         # optional: prior read from it (if present), posterior written
    scaling: 1.0                   # f_s; < 0: estimated, sum(d^2/R - 1) / sum(HB_sH^T/R)
    # scaling obs spaces: [...]    # obs spaces for f_s (default: those with HB_sH^T > 0)
    # weight obs spaces: [...]     # obs spaces for adaptive alpha (default: all, radar included)
    perturbation update: ensemble  # or hybrid
    modulate static members: false # true: vertical modulation also for the static anomalies
    # static vertical localization:  # optional, own vertical localization for the static
    #   lengthscale: 30               # anomalies (implies modulation); same options as
    #   lengthscale units: levels     # `vertical localization`; a broader lengthscale and a
    #   fraction of retained variance: 0.8   # lower fraction give few eigenvectors
```

* H of the static anomalies: nonlinear `H(xbmean + X_s,j) - H(xbmean)`, or the linearized H when
  `use linear observer: true`. Saved as `hofxs0_<eig>_<j>` (read back with `read HX from disk`).
* Adaptive alpha: maximises the Gaussian likelihood of all assimilated innovations,
  d_i ~ N(0, R_i + alpha HP_eH^T_ii + (1-alpha) f_s HB_sH^T_ii), times the N(weight, weight sd^2)
  prior; global sums count each observation once (Halo distribution safe). Use `weight file` to
  carry alpha from cycle to cycle. Combining adaptive alpha with `scaling < 0` is allowed but
  weakly identified (f_s then makes the static part alone match the innovation variance).
* Multiplicative inflation (`mult`) inflates the dynamic part only (also in the f_s/alpha
  estimates); RTPP/RTPS act on the dynamic members after the update.
* Localization: horizontal localization is the observation-space (R) localization of each obs
  space and applies to both parts alike. Vertically, the static anomalies are not localized
  unless `modulate static members: true` (ensemble's eigenvectors) or `static vertical
  localization` is given (own eigenvectors, typically few: N_s x neig_s static columns).
* Cost: with `perturbation update: ensemble` the mean weights are a Cholesky solve in the smaller
  of ensemble space (neig*k + N_s) and local observation space, and the member weights are the
  plain GETKF eigenproblem (neig*k). With `hybrid` the eigenproblem has size neig*k + N_s.
  The augmented obs-space ensemble is formed locally (no global copy); static perturbations for
  a variable subset are stored for that subset only (unless modulated). N_s (or neig*N_s) extra
  H(x) evaluations per cycle.
* Not available: stochastic GETKF, LETKF, cross validation, spatially varying alpha.
* `driver.save modulated hofx: false` / `driver.save static hofx: false` (default true) skip
  writing `hofxm<iter>_*` / `hofxs<iter>_*` to the obs spaces. Only for one-step runs; the
  observer job of a split run must write them (checked).
* `weight` >= 1 switches the static part off (plain GETKF: no static files read, no static
  H(x)); `keep static part at weight 1: true` runs the hybrid code path at weight 1 anyway,
  e.g. to check it reproduces the GETKF. `weight` <= 0 is an error.
* `minimum weight` (default 0.1, in (0, 1)): lower bound of alpha. `weight` below it is an
  error; a smaller prior read from `weight file`, and the adaptive estimate, are raised to it.
* Separate observation localization for the static part: `hybrid.static localization method:
  Z | R` with `static obs localizations` in each observer (default: its `obs localizations`).
  `Z` attenuates the obs-space perturbations of each part by its own weights with R
  unlocalized (Kotsuki et al. 2022); `R` uses R-localization with the static weights and
  attenuates the ensemble obs-space perturbations by sqrt(f_ens/f_static) (needs the static
  localization at least as broad). The two localizations must be nested. The members are
  updated with the ensemble localization (`perturbation update: ensemble`).
* `hybrid.estimation variances: members` (default) estimates f_s and alpha from the raw member
  perturbations of both parts: `Yb` for the ensemble and `H(xbmean + x_s) - H(xbmean)` for the
  static anomalies, so the estimates do not depend on either vertical localization. With
  modulated static members this needs one more H(x) per static member (`hofxsr<iter>_<j>`),
  computed only when f_s or alpha is estimated (`scaling < 0` or `adaptive weight`). `update`
  uses the columns the update uses (modulated HZb, the static columns as used) instead.
* `vertical localization.normalize level variances: true` (also in `static vertical
  localization`) rescales the truncated eigenvectors so that the localization has unit
  variance on every level; the truncation itself preserves only the trace.
* With `perturbation update: hybrid` the members are the inflated prior perturbations
  sqrt(m) X_b updated with the reduced gain of P_hyb (as in Lei, Wang and Tan 2021). With
  `ensemble` the members follow the upstream GETKF, which uses m in the gain but does not
  inflate the members themselves.

### 2.1 Static members drawn online from a static B (2026-12-28)

Instead of reading `static members` or `static perturbations`, the static anomalies can be
drawn at run time from any covariance model with `randomize` (the `background error` block of
a variational run: SABER BUMP NICAS with StdDev / vertical balance, or a model's own B):

```yaml
  hybrid:
    weight: 0.5
    static covariance:                 # as `background error` of 3DVar
      covariance model: SABER
      saber central block: {saber block name: BUMP_NICAS, read: {...}}
      saber outer blocks: [{saber block name: StdDev, read: {...}}]
    static sample size: 30             # N_s
    # static sample seed: 12345        # default: the analysis time (seconds since 1970)
    # static samples output: {...}     # write them (Increment write config, %{member}%)
    # remove perturbation mean: true
```

* B_s is built on the ensemble geometry for the `static perturbation variables`, about the
  background mean, draws `static sample size` samples B_s^1/2 eta, and is freed. Everything
  else (modulation, static obs localization, f_s / alpha, perturbation update, zero static
  perturbations of the other increment variables) is unchanged.
* IO: the B files (NICAS, standard deviations, ...) are read once instead of N_s state files.
  Cost: N_s randomizations, about N_s / 2 applications of B.
* Seed: by default the analysis time, so every cycle gets fresh samples (sampling noise
  averages out over cycles) and every run of the same cycle (e.g. an observer and a solver
  run) the same ones, with the same number of MPI tasks. `util::ScopedRandomSeed`
  (`oops/util/RandomSeed.h`) seeds the shared generators of `util::NormalDistribution` and
  `util::NormalDistributionField` (SABER's randomization, L95) for the drawing only, one stream
  per task, and restores them afterwards, so no other random numbers of the run change. The
  generators are defined once in liboops so that SABER and the models share them on every
  platform. A model's own generator (e.g. Fortran `random_number`) is not covered: such a
  model's samples do not change from cycle to cycle.
* The samples depend on the number of MPI tasks (each task draws its part of the control
  vector). BUMP NICAS files also depend on it: the EnKF must run on the number of tasks the
  NICAS files were computed for.
* Static H(x) read from disk (`hofxs...`, solver run after an observer run) must come from the
  same draws: same analysis time, seed and number of tasks (warned).
* Mean removed and scaled with N_s - 1 as for the files: unbiased for B_s.
* Checks: L95 `oops_l95_letkf_hybrid_bsample` (20 samples drawn) and `..._read` (the same
  samples written and read back as `static perturbations`: the same analysis to the round-off of
  the files); 2000 L95 samples give the B standard deviation 0.598 (0.6) and lag correlations
  0.605, 0.132, 0.007 (B: 0.607, 0.135, 0.011); `oops_util_random_seed(_1pe)`: restoring the
  generators, reproducible and distinct streams, one per task. MPAS-JEDI:
  `lgetkf_hybrid_bsample` (BUMP B of `parameters_bumpcov`, 1 task).

### 2.2 Hybrid EAKF (2026-12-28)

`solver: EAKF` takes `local ensemble DA.hybrid` (static members, perturbation files or
`static covariance`; weight, adaptive weight, scaling as for the LETKF/GETKF), as DART's hybrid
EAKF (El Gharamti 2021; DART branch `hybrid-main`, `update_from_hybobs_inc`). For each
observation, in the sequential loop:

* prior variance P_h = alpha var_e(y) + (1 - alpha) f_s var_s(y); the EAKF increments of the
  members use it (mean shift P_h/(P_h + R) d, perturbations scaled by sqrt(R/(P_h + R)));
* every regression coefficient, onto the state and onto the observations not assimilated yet,
  is [alpha cov_e + (1 - alpha) f_s cov_s] / P_h, with the same localization; sampling error
  correction (if any) uses the members' correlation and multiplies the hybrid coefficient;
* `update static part: true` (default): the static anomalies, at the grid points and in
  observation space, get the same square-root update as the members' perturbations (scaled by
  sqrt(R / (P_h + R)) at the observation, regressed with the hybrid coefficients), so that
  cov_s is reduced by the observations already assimilated. This is the serial EnSRF of the
  augmented ensemble: without localization its mean is the batch Kalman mean of P_h, the same
  as the hybrid LETKF's (L95, 120 observations: EAKF 1.5e-6, LETKF 5.6e-6 from the exact mean
  for an increment of 1.6). Cost: N_s more columns in the state and obs-prior updates.
* `update static part: false`: the static part stays the prior during the whole loop (DART's
  hybrid EAKF). With dense observations or a dominant static part the same static covariance
  corrects the mean again for every nearby observation and overshoots: L95, alpha 0.1, f_s 20
  / 60: analysis RMSE 0.080 / 0.082 against 0.013 / 0.008 with the update (hybrid LETKF 0.017 /
  0.008); without localization the mean is 0.48 away from the Kalman mean (increment 1.6). In
  MPAS-JEDI eakf_hybrid (alpha 0.1, f_s 61, estimated) the sonde analysis fit (2.96) was worse
  than the background (2.71).
* The prior inflation (mult) applies to the members, as alpha m P_e.

Not with `sequential.probit regression`, the QCEFF solver, `static localization method`,
`modulate static members`, `static vertical localization` or `perturbation update: hybrid`
(refused). The sequential solvers now derive from AugmentedLocalEnsembleSolver (no vertical
modulation), which reads the static part, observes it and estimates alpha and f_s; without
`hybrid` nothing changes (all sequential and QCEFF tests unchanged).

Checks (L95): `oops_l95_eakf_hybrid_noloc` / `letkf_hybrid_noloc` / `hybrid_noloc_compare` (all
observations, no localization: the same mean, 2e-5); `..._sequential_enkf_hybrid_dart` (static part not
updated); `oops_l95_sequential_enkf_hybrid` (alpha 0.5, 20 samples of the L95 B), `..._adaptive`
(alpha and f_s estimated: 0.22 and 1.55);
`..._hybrid_w1(_compare)`: weight 1 with the hybrid path kept equals the plain EAKF (1e-7, float
H(x)); `oops_l95_eakf_hybrid_oneobs` / `letkf_hybrid_oneobs` / `hybrid_oneobs_compare`: one
observation without localization, the hybrid EAKF and the hybrid LETKF give the same mean,
both equal to the Kalman mean with P_h computed from the files (EAKF 1.7e-6, LETKF 1.7e-7 for
an increment of 1.4; the EAKF keeps the H(x) in single precision).

## Scale-dependent localization (scale bands, sum form)

`local ensemble DA.scale dependent localization` (deterministic GETKF, `fortran ETKF: false`,
3D, not with `hybrid`, cross validation or Nerger regulation). The member perturbations are split
into bands, `x_j = x_{1,j} + ... + x_{B-1,j} + x_{res,j}`: the bands are filtered members given
as files (e.g. large and medium scales), the residual (smallest scales) is computed as what they
leave. Each band has its own vertical localization (eigenvectors `E_bk`) and its own observation
localization `rho_b`. The modulated columns of all bands are **summed**, not concatenated
(Buehner and Shlyaeva 2015 form, cross-scale covariances kept, still `Z Z^T`):

    z_jk    = E_k o x_res,j + sum_b E_bk o x_b,j                 (model space, analysis point)
    y_jk(o) = a_res(o) H(E_k o x_res,j) + sum_b a_b(o) H(E_bk o x_b,j)

so the eigenproblem stays `neig*k`, as in the plain GETKF, and mean and members use the usual
GETKF weights. Bands with fewer vertical eigenvectors than the residual are paired by eigenvector
index (missing ones are zero); a band may not have more than the residual.

* `localization method: Z` (default): `a_b = rho_b`, R unlocalized (Kotsuki et al. 2022).
* `localization method: R`: R localized with `rho_max = max_b rho_b`, `a_b = sqrt(rho_b/rho_max)`.
  With identical localizations this is exactly the plain GETKF (test).

H(x): each modulated band is observed, `H(xbmean + E_bk o x_b,j) - H(xbmean)` (or with the linear
observer); the residual as before (`hofxm*`, now relative to H(xbmean)). The bands are written as
`hofxmb<iter>_<band>_<eig>_<mem>` (`driver.save modulated hofx`), so H(x) costs
`(1 + sum_b neig_b/neig) * neig * k` observer calls.

```yaml
local ensemble DA:
  solver: GETKF
  fortran ETKF: false
  vertical localization: {...}            # residual band
  scale dependent localization:
    localization method: Z                # or R
    bands:
    - name: large
      members:                            # filtered states, member j <-> background member j
        members from template: {...}
      # perturbations: {...}              # or filtered perturbation files (mean removed)
      variables: [uReconstructZonal, uReconstructMeridional, theta, qv, surface_pressure]
      vertical localization: {...}        # optional, default the ensemble's
    - name: medium
      members: {...}
observations:
  observers:
  - obs space: {...}                      # e.g. sondes
    obs localizations: [{localization method: Horizontal Gaspari-Cohn, lengthscale: 30e3}]
    band obs localizations:
      large:  [{localization method: Horizontal Gaspari-Cohn, lengthscale: 300e3}]
      medium: [{localization method: Horizontal Gaspari-Cohn, lengthscale: 100e3}]
  - obs space: {...}                      # radar
    obs localizations: [{localization method: Horizontal Gaspari-Cohn, lengthscale: 15e3}]
    band obs localizations:
      large: []                           # empty: this obs space does not see the band
```

Perturbation update (`scale dependent localization.perturbation update`):

* `full` (default): `Xa = Xb + Xc Wa`, then the posterior inflation of `local ensemble DA.inflation`.
* `bands`: `Xa_g = X_g + Z_g Wa` for every band g (residual: `X_res = Xb - sum_b X_b`), the
  posterior inflation of that band (band `inflation: {rtps, rtpp}`, `residual inflation`; default
  the global rtps/rtpp), then `Xa = sum_g Xa_g`. Without inflation this equals `full` (the update
  is linear in the bands); RTPS per band (e.g. stronger for the large scales, whose spread a
  narrow-localization EnKF tends to over-reduce) is not. `mult` stays global (prior).

```yaml
  scale dependent localization:
    perturbation update: bands
    residual inflation: {rtps: 0.7}
    bands:
    - name: large
      inflation: {rtps: 0.9}
      members: {...}
```

A band missing from `band obs localizations` uses the observer's `obs localizations`. Variables
not listed in a band's `variables` are zero in the band, i.e. entirely in the residual
(hydrometeors, reflectivity).

### Bands filtered online (`filter`)

Instead of `members` or `perturbations` files, every band can be filtered online from the
background member anomalies (about the ensemble mean) with the explicit pseudo-diffusion of
`oops::Diffusion` (`oops/generic/Diffusion.h`, the operator behind the SABER `diffusion` block).
`S_b` is a low-pass of Gaussian standard deviation `L_b` (`horizontal length scale`, m): it
conserves the area integral and leaves constants unchanged. The bands are listed from the largest
scales down (`L_b` must decrease) and are differences of successive low-passes,

    x_1 = S_1 x,   x_b = S_b x - S_(b-1) x,   x_res = x - S_(B-1) x

per variable (`S_(b-1)` is the previous band holding that variable), so the bands add up to the
members exactly. Either all bands have a `filter` or none. No band files and no `process_perts`
run are needed; the band variance fractions are written to the log
("fraction of the ensemble variance").

```yaml
  scale dependent localization:
    bands:
    - name: large
      filter:
        horizontal length scale: 300e3   # Gaussian std of the low-pass (m)
    - name: medium
      filter:
        horizontal length scale: 80e3
      variables: [...]                   # optional, as for files
```

Cost: the explicit scheme needs `n = 2 (L_b / dx_min)^2` iterations (rounded up to even; printed
as "Diffusion: horizontal iterations"), each a halo exchange and one pass over the edges and
levels, for every member, band and variable. For a band much wider than the grid spacing (e.g.
300 km on a 3 km mesh, n = 20000) this is expensive; filtering offline (`process_perts`, spectral
filter) or on a coarser mesh is then cheaper. The model geometry must give an atlas NodeColumns
(with mesh) or StructuredColumns function space, ideally with an `area` field (MPAS-JEDI: yes).

## Code structure: hybrid and SDL in both the LETKF and the GETKF

The hybrid and the scale-dependent localization live in a shared base class,
`oops/assimilation/AugmentedLocalEnsembleSolver.h` (between `LocalEnsembleSolver` and the two
deterministic solvers). It holds the columns `Z` and their H(x) (`HZb_`), the static ensemble
and the scale bands, the estimation of f_s/alpha, the augmented weights and the SDL / two-
localization loops. `DeterministicLETKF` and `DeterministicGETKF` derive from it and choose
explicitly in their constructors:

| | columns | member update with the extensions | plain update |
|---|---|---|---|
| `DeterministicGETKF` | members modulated with `vertical localization` | `Xb + Z Wa`, mult in the weights (upstream GETKF) | GETKF (unchanged) |
| `DeterministicLETKF` | the members (`VerticalLocEV` `identity: true`) | `sqrt(m) Xb + sqrt(m) Z Wa` = LETKF transform when Z = Xb | LETKF (unchanged) |

Each solver's local `measurementUpdate` calls the shared `hybridLocalUpdate` when the static
ensemble is in use (`hybridActive()`), otherwise its own plain update. The plain LETKF uses the
common H(x) of `LocalEnsembleSolver` (no column H(x)); the stochastic LETKF/GETKF refuse both
extensions.

LETKF specifics: vertical localization goes in the obs localizations (e.g. `Vertical
localization` or the UFO `channel dependent vertical coordinate`); not allowed are `modulate
static members` / `static vertical localization` and a band `vertical localization` (use
`static obs localizations` / `band obs localizations`); H(x) of the columns: none for the
hybrid (the members), the residual and each band once per member for SDL
(`hofxm<iter>_1_<mem>`, `hofxmb<iter>_<band>_1_<mem>`); `fortran ETKF: false` and no cross
validation with the extensions.

## Notes (review 2026-12-14)

* Posterior observer (`driver.do posterior observer`, iteration 1): only the members' H(x) are
  computed; the modulated, static and band H(x) (`hofxm1_*`, ...) are no longer computed for it
  (they were unused and cost neig times the members' H(x)).
* Dual-resolution control: when the assimilated mask is rebuilt from the control's QC, it is also
  restricted to observations with valid modulated, static and band H(x) perturbations
  (`maskWithSolverPerturbations`), as it is without a control.
* `read HX from disk`: missing values in the read modulated H(x) now remove the observation from
  the assimilated mask, as when they are computed.

## Code structure of AugmentedLocalEnsembleSolver (2026-12-15)

* Setup: `setupHybrid`, `setupScaleBands` (constructor), with the checks shared by both
  extensions in `requireExtensionSupport` (no Fortran core, no cross validation, 3D).
* Reading anomalies: `readAnomalies` (full states minus their mean, or perturbation files with
  the mean removed) and `onIncrementVariables` (subset on the full increment layout), shared by
  the static members and the scale bands. `static members` (full states) now also honour
  `static perturbation variables`.
* Obs-space column perturbations (modulated or member columns, static, raw static, bands) are
  listed once (`columnPerturbations`) for the finite checks, the masking and the control mask.
* Several observation localizations: `groupObsLocalizations` (per-observer key, an empty list =
  the group does not see that obs space) and `localGroups` (local observations = the union of
  the groups' localizations; weights rho_g for Z, sqrt(rho_g / rho_max) with R localized by
  rho_max = max_g rho_g for R), shared by the scale bands and the separate static
  localization. Consequences for `hybrid.static localization method`: the two localizations no
  longer need to be nested; for `R`, R is localized with max(rho_e, rho_s) (identical to the
  previous form when the static localization is the broader one, and no weight above 1
  otherwise); `static obs localizations: []` means the static part does not see that obs space.
* Weights: `augmentedWeights` (hybrid columns: mean, and members for `perturbation update:
  hybrid`) and `columnWeights` (plain GETKF/LETKF weights with either inflation form), shared by
  the single-localization hybrid, the two-localization hybrid and SDL.
* Only the members the derived solvers use are protected (`Wa_`, `wa_`, `nens_`, `vertloc_`,
  `neig_`, `nanal_`, `useSVD_`, `HZb_`, `hybridActive`, `hybridLocalUpdate`); the hybrid and
  SDL state is private.

## Efficiency notes (2026-12-15)

* `DeparturesEnsemble::packEigen(indices)`: packs the local observations from serial indices
  computed once per grid point (`Departures::maskAndSerialIndices`), shared by every ensemble
  packed there (Yb, modulated, static, bands). The mask form deserializes the whole first
  column on each call, i.e. one O(local task observations) pass per pack; it now calls the
  index form.
* `localGroups` takes the group weights straight from the serialized localizations at those
  indices (no Departures per group and grid point).
* Finite checks of the column ensembles: each task checks its values (`allFinite`), one
  reduction per ensemble instead of one global dot product per column and obs space.

## Sparse localization (2026-12-15)

`local ensemble DA.sparse localization: true` (default false) builds each grid point's local
observations as serial indices and factors, without the dense obs-space vectors of the default
loop (a new Departures per grid point, `ones`, the localization over all observations, the
assimilated mask, the packing of omb and the localization of the full R; each O(task
observations)):

* UFO (fork, `mpas-jedi-4.0.1`, fe092ec): `ObsLocalizationBase::computeLocalizationSparse`;
  horizontal localizations (box car, GC99, SOAR; KD-tree or brute force, `max nobs`) return
  the KD-tree's local observations and factors; vertical localizations (incl. `channel
  dependent vertical coordinate`) filter and multiply that list. A vertical localization as the
  first (or only) localization of an obs space, or with `max nobs`, has no sparse form: that
  obs space uses the dense form (only that obs space).
* oops: `ObsLocalization` forwards it when the model's localization has it (SFINAE; other
  models: dense); `ObsLocalizations::computeLocalizationSparse` chains an obs space's
  localizations; `LocalEnsembleSolver::localObservations` (sparse or dense per obs space,
  restricted to the assimilated observations) and `gatherLocal` (y - H(x) and the R-localized
  inverse variances from omb_ and the assimilated mask serialized once per update);
  `LocalDiagonalR` gives the ETKF linear algebra the local R directly.
* Deterministic LETKF and GETKF (plain and hybrid) use it in the common loop
  (`sparseLocalUpdate`); the scale bands and the separate static localization always build
  their local observations this way (dense form unless `sparse localization`). Not with Nerger
  regulation or LETKF cross validation (dense loop), not for the stochastic solvers.
* `check sparse localization: true` also runs the dense form at every grid point and stops if
  the local observations, innovations or inverse variances differ (for testing; slow).

## Local observation selection (2026-12-15)

Optional (default: all local observations, as before); needs `sparse localization: true`:

```yaml
local ensemble DA:
  sparse localization: true
  local observation selection:
    criterion: localization      # or spread
    max nobs: 1500               # per grid point, 0: no total limit
    max nobs per obs space:      # optional, by obs space name
      RadarReflectivity: 600
```

* `localization`: the observations with the largest localization weight rho (horizontal and
  vertical; ECMWF, Hamrud et al. 2015). With several localizations (scale bands, separate
  static localization) rho_max.
* `spread`: the largest sum_j Yb_j^2 rho / sigma_o^2, the ensemble variance of H(x) over the
  localized obs error variance; for a given number of observations and a diagonal R this
  minimizes tr(P_a) in ensemble space (Navarro, Buehner and Bedard, ECCC). It favours
  observations where the spread is large, which can cluster correlated observations (dense
  radar), so per obs space limits are advisable.
* The per obs space limits are applied first, then the total. Selection makes the local
  observation set change abruptly between neighbouring grid points; `localization` is the
  smoothest.
* Applied in the plain and hybrid local updates of the deterministic LETKF/GETKF, the scale
  bands and the separate static localization (also to the ensemble-only member update there).
  The log reports the mean number of local observations before and after the selection.

## Quantile-conserving ensemble filter, QCEFF (2026-12-16)

`solver: QCEFF` is a sequential two-step filter built on `SequentialEnsembleSolver`
(Anderson and Collins 2007), like `solver: EAKF`. Only the first step changes: the prior
ensemble of each observation is updated by a quantile-conserving filter (Anderson 2022,
Part I; Part III for a point mass at a bound). The increments are then regressed linearly
onto the remaining observation priors and the state, as in the EAKF (the probit-space
regression of Part II is not implemented).

```yaml
local ensemble DA:
  solver: QCEFF
  qceff:
    default: {prior: normal}          # optional
    obs spaces:                       # by obs space name
    - name: Radar reflectivity
      prior: gamma                    # normal | gamma | lognormal
      lower bound: -10.0              # default 0
      point mass at bound: true       # default false
      bound tolerance: 1.0e-6         # default 1e-6
    quadrature points: 2000           # default 2000
```

- Prior members are the full values mean H(x) + perturbation, mean H(x) = yo - omb (updated
  as the observations are assimilated). The likelihood is normal, N(yo, sigma_o^2).
- `normal`: the EAKF, with the same arithmetic as `EAKFSolver` (the L95 test
  `test_l95_qceff_normal` uses the sequential EnKF reference).
- `gamma` (method of moments) and `lognormal` are fitted to y - bound. The prior and posterior
  CDFs are integrated in u = ln(y - bound) on nodes uniform in u, plus nodes uniform in y
  within 8 sigma_o of the observation; each member keeps its prior quantile. Checked against
  an independent scipy reference (adaptive quadrature and root finding): differences below
  3e-4 of the prior spread.
- `point mass at bound`: p0 = fraction of members at the bound (<= bound + tolerance). The
  posterior point mass is p0 L(bound) against (1 - p0) times the continuous evidence. Members at
  the bound take quantiles p0 (r + 0.5)/n0 in member order; members whose quantile is below
  the posterior point mass end at the bound. Continuous members all equal (or a single one)
  beside the point mass: exponential prior with their mean.
- Not updated: no prior spread; all members at the bound (an ensemble cannot create the
  quantity). Normal fallback: a member below the bound without `point mass at bound` (the linear
  regression of earlier observations can push members of later ones below the bound), or a
  degenerate fit. The counts per obs space and case are printed after the update.
- The obs space and variable index of each observation are now passed to
  `obsEnsembleUpdate`, together with yo.

Changes to `SequentialEnsembleSolver` for all sequential solvers:
- the observation mask is walked per (location, variable), as the serialized ObsVector is
  ordered; it was walked per location, wrong for obs spaces with more than one variable;
- grid points and their locations are computed once, not for every observation;
- one broadcast per observation (perturbations, increments and location) instead of three.

Remaining limitations: the observation order depends on the number of tasks (TODO in the
code); hybrid, scale-dependent localization, the control member update path and sparse
localization are not available with the sequential solvers; the state update needs every
member's H(x), so the reflectivity H should be the nonlinear one.

### Rank histogram prior, the default (2026-12-16)

The prior shape is now taken from the ensemble itself by default: `prior: rank histogram`
(Anderson 2010). Only a physical lower bound may be given:

```yaml
local ensemble DA:
  solver: QCEFF
  qceff:                          # optional: without it every obs space uses the rank histogram
    obs spaces:
    - name: Radar reflectivity
      lower bound: -10.0          # members at the bound form a point mass
```

- The nc sorted continuous members give nc + 1 intervals of equal prior mass (1 - p0)/(nc + 1).
  Interior intervals have uniform density; the lower tail is uniform down to the bound if one
  is given, otherwise normal; the upper tail is normal. Normal tails have the standard
  deviation of the continuous members and are placed to hold their share.
- Members at the bound (<= bound + tolerance) form a point mass p0 = n0/n, as for the
  parametric priors. A single continuous member, or identical ones, beside the bound: tail
  standard deviation = distance to the bound.
- Posterior masses and the inverse posterior CDF are analytic (normal likelihood times uniform
  or normal pieces), computed on the side of the normal CDF that keeps relative accuracy; a
  member of prior rank k goes to the posterior quantile p0 + (1 - p0) k/(nc + 1).
- Checked against an independent scipy reference (adaptive quadrature of the piecewise
  posterior and root finding) for normal, skewed, bimodal, bounded with a point mass and an
  observation 30 sigma away: differences below 5e-11 of the prior spread. Near-normal ensembles
  give a mean and variance close to the EAKF.
- Parametric priors stay available (`normal`, `gamma`, `lognormal`); `normal` is the EAKF.

### Probit-space regression (QCEFF Part II) and observation order (2026-12-16)

```yaml
local ensemble DA:
  solver: QCEFF                  # or EAKF
  sequential:
    observation order: location  # "as read" (default) | "location"
    probit regression: true      # default false
    state bounds:                # only with probit regression
    - variables: [qrain, qsnow, qgraupel]
      lower bound: 0.0
```

- Probit regression (Anderson 2023): before the loop, every observation prior ensemble and every
  state value (grid point, level, variable, time) is mapped to z = Phi^-1(F(x)), F the
  rank-histogram CDF of its own prior ensemble (`RankHistogramTransform`, the same pieces as
  the rank histogram prior), with a point mass at the lower bound when one is given (obs: the
  QCEFF obs space bound; state: `state bounds`). Prior members get the probit of their rank, so
  ties and members at the bound get distinct values. The state's full values are the
  ensemble mean (or control, `xbmean`) plus the perturbations.
- For each observation the physical prior is recovered from its probit values, the
  increments are computed in physical space (any `obsEnsembleUpdate`), and mapped to probit
  space with the prior transform of that observation (members at the bound before and after:
  no increment). The regression onto the other observations and the state is linear in probit
  space; at the end the state is mapped back and the mean subtracted.
- Values with no prior spread (e.g. qrain = 0 in all members) are not transformed; their
  regression is linear and they cannot change (no covariance). Bounded variables stay at or
  above their bound. When the state is the observed quantity itself, the regression recovers
  the QCEFF posterior of the observation exactly (checked: 4e-15).
- Probit values are limited to |z| <= 37 (normal tail probabilities underflow beyond).
- Memory: one transform per state value (its sorted members), about one more copy of the
  ensemble.
- `observation order: location` sorts the observations by obs space, variable, location and
  value on every task, so the result no longer depends on the number of tasks.

### Rank histogram aligned with DART (2026-12-16)

The rank histogram prior and the probit transform now follow DART
(`bnrh_distribution_mod.f90`, `obs_increment_bounded_norm_rhf`, `probit_transform_mod.f90`,
DART f27b792, Nov 2026): bounded normal rank histogram (BNRH).

- n + 1 regions of probability 1/(n + 1) over all members (members at the bound included);
  tail standard deviation of all members; members equal to each other share one quantile
  (middle of their regions), members at the bound share n0/(2(n + 1)), so they always move
  together (before: distinct quantiles by member order, which made the result depend on
  the member order).
- Bounded lower tail: the normal truncated at the bound with an amplitude, uniform when the
  bound is within 1% of a region's probability from the smallest member (before: uniform).
- `likelihood: ensemble` (default) is DART's update: likelihood at the members only,
  truncated normal for a bounded quantity, regions weighted by the mean likelihood at their
  members, tails by the likelihood at the outermost member. `likelihood: exact` keeps the
  analytic product with the normal likelihood (better for an observation far outside the
  ensemble: DART's tails keep their prior shape, so the members barely move).
- `bound tolerance` defaults to 0 (DART: exact equality; 1e-6 would have put mixing ratios
  below 1e-6 kg/kg at the bound).
- Checked against DART's Fortran (compiled with a stub `utilities_mod`) on 10 cases (normal,
  skewed, bimodal, bounded, bounded close to a member, point mass with rain and with a zero
  observation, a -10 dBZ floor, ties, an observation 30 sd away): posterior members, member
  quantiles and the inverse CDF agree to 1e-14 of the prior spread, the CDF at 430 values per
  case to 1e-16. `likelihood: exact` agrees with a quadrature of the BNRH density times the
  normal likelihood to 3e-6 of the spread.
- Gamma and lognormal priors are not DART's (DART's gamma filter uses a gamma likelihood).

### Sequential solvers: localization of the observation's own obs space (2026-12-16)

The sequential solvers (EAKF, QCEFF) localized each observation with
`ObsLocalizations::computeLocalization(Point3, Point3)`, the product of the localizations of
all obs spaces: with n obs spaces of the same Gaspari-Cohn localization the weight was rho^n
(rho^4 in the MPAS-JEDI lgetkf observations), a much shorter effective lengthscale. Now the
localization of the obs space of the observation being assimilated is used (new overload with
the obs space index, which is broadcast with the observation). Single obs space (L95): no change.

### Sequential solvers: vertical localization, e.g. radiances per channel (2026-12-16)

`ObsVertLocalization` now works with the sequential solvers (EAKF, QCEFF):
- UFO: `ObsLocalizationBase::verticalCoordinate(element, v)` gives the vertical coordinate of
  an ObsVector element (location * nvars + variable); `ObsVertLocalization` returns its raw
  coordinate, per channel with `channel dependent vertical coordinate: true` (e.g.
  DerivedMetaData/heightAtPeakOfWeightingFunction from ObsFunction/HeightFromPressure), and
  implements `computeLocalization(Point3, Point3)` from the third coordinates (log
  transformation applied there; NaN = no vertical coordinate -> 1; missing -> 0).
- oops: `ObsLocalization::verticalCoordinate` (SFINAE: models without it have none),
  `ObsLocalizations::verticalCoordinate(obs space, element, v)`. The sequential solver puts each
  observation's vertical coordinate in the third coordinate of its location (NaN if its obs space
  has no vertical localization), so the observation-to-observation and observation-to-grid
  localizations include it; the grid point's third coordinate is the model's (MPAS 3D iterator:
  height). Needs a 3D geometry iterator (MPAS `iterator dimension: 3`); the log says how many
  observations have a vertical coordinate.
- Observation-to-observation: the localization of the observation being assimilated; with an
  observation of an obs space without vertical localization, only the horizontal part applies.

Speed-up (2026-12-16): with a 3D iterator the grid points are grouped in columns (same
horizontal location); for each observation the horizontal localization of a column is computed
once (third coordinate NaN: no vertical part) and its points are visited only if it is > 0
(exact: the localization is the product of the horizontal and vertical parts). Columns of one
point (2D iterators, L95, QG) are unchanged.

Speed-up 2 (2026-12-16):
- The local state ensemble of every grid point is packed once before the loop and kept in
  memory (one more copy of the ensemble), updated there and written back at the end, instead of
  a pack and a set (Fortran getLocal/setLocal per member) per grid point and observation. The
  probit transforms work on the same copy.
- `sequential: horizontal cutoff: <m>` (optional; geometries with (lon, lat) in degrees):
  columns and local observations are sorted by latitude; for an observation only those in the
  latitude band of the cutoff and within it by the haversine distance (1% margin) are passed to
  the localization. Exact if the cutoff is >= the largest distance with a nonzero localization
  (e.g. the GC99 lengthscale): checked on 200000 random points and 300 queries incl. near a pole
  (none missed). The MPAS-JEDI sequential ctests use it (5e6 m).

### Sequential solvers: each observation once, by its owner (2026-12-16)

With an overlapping distribution (Halo, as in the MPAS-JEDI enkf tests and cycling;
InefficientDistribution) an observation is on every task whose halo contains it, and the
sequential solvers assimilated it once per task holding it (ioda's ObsVector serialization has
no notion of patch). Now the observations outside the task's patch
(`distribution()->patchObs`, detected by SFINAE on OBS::ObsSpace; models without it are
unchanged) are masked out before packing, so each observation is assimilated once; the log
gives the number of halo copies skipped. Results of the sequential solvers with Halo
distributions change (MPAS-JEDI eakf/qceff references must be regenerated); single task and
RoundRobin are unchanged.

### KDE prior and probit transform (2026-12-16)

`prior: kde` (QCEFF) and `sequential: state transform: kde` port DART's
`kde_distribution_mod.f90` (Grooms and Riedel 2024): Epanechnikov kernels with adaptive
bandwidths (pilot density from the distance to the floor(sqrt(n))-th nearest neighbour,
h0 = 2 sd n^(-1/5)), boundary correction near a lower bound (the bound is dropped when it is out
of reach of the kernels), the posterior as the KDE times the likelihood (truncated normal when
bounded) integrated by 5-point Gauss-Legendre quadrature between kernel edges, members at the
bound as a point mass. Observations with `prior: kde` also use the KDE probit transform.

- Differences from DART: the quantiles of the members at the bound are offset by 0.5/n
  (DART: a random offset in [0, 1/n)); the inverse CDF is solved to machine precision (DART:
  1e-8); a zero nearest-neighbour distance in the bandwidths is replaced by 1e-3 of the largest
  distance (DART divides by zero).
- Checked against DART's Fortran (with the offset fixed at 0.5/n) on 10 cases (normal, skewed,
  bimodal, bounded far and near, point mass with rain and zero observations, a -10 dBZ floor,
  5 members, an observation 8 sd away): posterior members to 5e-12 of the spread, the transform's
  CDF at 200 values to 4e-16, its inverse at 200 quantiles to 2e-10.
- In a toy sequential two-step filter (200 points, 400 observations) with 5 members the KDE
  keeps more spread than the rank histogram (0.095 against 0.076; EAKF 0.123) and has a smaller
  error (0.152 against 0.193; EAKF 0.157); with 30 members the three are alike.

### Sequential solvers: inflation was ignored (2026-12-16)

The sequential solvers (EAKF, QCEFF; also upstream) did not apply `local ensemble DA.inflation`:
the LETKF/GETKF apply it inside their local update, which the sequential measurementUpdate
replaces. Now:
- `mult`: prior multiplicative inflation as the LETKF's prior covariance factor, i.e. the state
  and observation prior perturbations are scaled by sqrt(mult) before the loop;
- `rtpp`, `rtps`: posterior inflation (ETKF_posteriorInflation, as the LETKF) of the analysis
  perturbations about the analysis mean, against the uninflated background perturbations, at
  every grid point after the loop (after the inverse probit transform).
Tests whose yaml has inflation change: L95 sequential_enkf (rtps 0.5, rtpp 0.5, mult 1.1) and
the qceff tests built from it, QG sequential_enkf (rtpp 0.5, mult 1.1): references must be
regenerated. The MPAS-JEDI sequential ctests have no inflation (unchanged).

### Sequential solvers: sampling error correction (2026-12-24)

Anderson (2012), as DART `assim_tools_mod` (`sampling_error_correction = .true.`):
```yaml
local ensemble DA:
  sequential:
    sampling error correction:
      table file: Data/sampling_error_correction_table.nc
```
Every regression coefficient b (observation onto the state, and onto the observations not yet
assimilated) becomes b (E[rho | r] / r) alpha, with r the sample correlation of the two prior
ensembles and (E[rho | r], alpha) interpolated in DART's table for the ensemble size (0 for
|r| <= 0.001); with probit regression r is that of the probit values. The table is DART's
`assimilation_code/programs/gen_sampling_err_table/work/sampling_error_correction_table.nc`
(sizes 3-200; DART's `gen_sampling_err_table` adds others): `qceff::SamplingErrorCorrection`.
oops keeps a subset (sizes 3-10, 20) for its tests in `src/test/testinput`. Checked against
DART's own get_correction_from_table (compiled from DART v11.27.1, same table) to 1e-14 in
`oops_generic_sampling_error_correction`; L95 test `sequential_enkf_sec`.

### QCEFF: beta and uniform distributions, bounded on both sides (2026-12-24)

For fractions and concentrations (cloud fraction, sea-ice concentration, soil moisture):
```yaml
local ensemble DA:
  solver: QCEFF
  qceff:
    obs spaces:
    - name: Cloud fraction
      prior: beta            # or uniform; on [lower bound, upper bound], default [0, 1]
  sequential:
    probit regression: true
    state bounds:
    - variables: [cloud_area_fraction_in_atmosphere_layer]
      transform: beta        # or uniform (also: rank histogram, kde with a lower bound)
      lower bound: 0.0
      upper bound: 1.0
```
- Probit transforms (`qceff::BoundedTransform`): DART `probit_transform_mod` to_probit_beta /
  to_probit_uniform; beta parameters by moments (DART beta_alpha_beta). DART supports the
  standard beta on [0, 1] only; here any [lower, upper]. If the moments admit no beta (variance
  >= mean (1 - mean)) the uniform transform is used, counted in the log. Members outside the
  bounds are taken at the bounds; quantiles are kept within [1e-16, 1 - 1e-16], so members at
  a bound have finite probits; values always map back into the bounds.
- Observation prior `beta` / `uniform` (`qceff::betaUpdate`): not in DART, which has the beta
  as a transform only (no beta increment filter). Quantile-conserving update of the fitted beta
  times the normal likelihood, integrated in the logit of t = (y - lower) / (upper - lower)
  (smooth at both bounds), as the gamma prior; members stay within the bounds.
- Beta CDF: DART's continued fraction (incomplete_beta). Inverse: bracketed bisection and
  Newton (always in [0, 1], to about machine precision), not DART's rootfinding_mod inv_cdf.
- Checked against DART v11.27.1 compiled here (`oops_generic_qceff_beta`): moments fit, CDF and
  probits equal to ~1e-15. DART's inverse beta CDF fails for alpha < 1 in the lower tail: it
  returns values below 0 (e.g. beta(0.3, 7) at q = 0.001: -0.042; a member 0.002 of a fitted
  beta(0.43, 6.9) maps back to -0.0068), and loses accuracy in the far tails (beta(0.5, 0.5) at
  q = 1e-10: 1.2e-11 instead of 2.5e-20), from an absolute tolerance eps^0.75 on the quantile.
  The test checks the oops inverse by its residual there, and against DART where DART is right.
- Uniform prior update against the exact truncated-normal posterior, beta prior update against
  an independent fine quadrature (1e-4). L95 test `qceff_beta` (beta priors and state
  transforms on [-20, 30]: with bounds this wide the beta is nearly normal, and the analysis is
  close to the EAKF's).

Memory (2026-12-16): a probit transform keeps only the transform in use (rank histogram or KDE),
nothing for values without prior spread, and the rank histogram frees its member-order
quantiles after the prior probits (it keeps the sorted members and their quantiles: 2n doubles
per transformed value).

## Spatially varying adaptive inflation, all solvers (2026-12-24)

DART's spatially varying adaptive prior inflation (adaptive_inflate_mod, filter inf_flavor 2:
Anderson 2009, Tellus 61A; inf_flavor 5: El Gharamti 2018, MWR 146, inverse-gamma prior), for
the LETKF, GETKF, EAKF and QCEFF alike:
```yaml
local ensemble DA:
  adaptive inflation:
    method: enhanced          # enhanced (El Gharamti 2018, default) or anderson 2009
    initial mean: 1.0         # without input files (DART inf_initial; default 1)
    initial sd: 0.6           # (inf_sd_initial; default 0.6)
    damping: 0.9              # lambda -> 1 + damping (lambda - 1) before use (inf_damping)
    lower bound: 1.0          # inf_lower_bound (default 1)
    upper bound: 100.0        # inf_upper_bound (default 1e6)
    sd lower bound: 0.6       # inf_sd_lower_bound (default 0: the sd can shrink)
    sd max change: 1.05       # inf_sd_max_change (enhanced; default 1.05)
    input mean: {...}         # the previous cycle's output (Increment read configuration)
    input sd: {...}
    output mean: {...}        # Increment write configuration
    output sd: {...}
```
- Fields: lambda and its sd are increments on the analysis variables (one value per state
  value, as DART's inflation copies). Cycling: write them (`output mean`/`output sd`), read
  them next cycle (`input mean`/`input sd`).
- Use (prior inflation, `AdaptiveInflation::inflate`): before the H(x) of the members, each
  member is inflated about the mean by sqrt(lambda) after the damping; the H(x) perturbations
  are then those of the inflated ensemble, as in DART. Any `inflation.mult` of the solver
  comes on top (normally leave it at 1). RTPS/RTPP after the update are unchanged and can be
  combined (DART: adaptive prior with RTPS posterior, the recommended set-up).
- Update (`LocalEnsembleSolver::updateAdaptiveInflation`, the same for all solvers): at every
  grid point each local observation updates each state value's lambda in turn with DART's
  update_varying_state_space_inflation: gamma = rho |corr(x, y)| (rho: the localization factor
  of the solver's obs localization; corr: the prior ensemble correlation), the obs prior
  variance deflated by (1 + gamma (sqrt(lambda_applied) - 1))^2, the innovation y - mean H(x),
  and the obs error variance (assimilated observations only). Difference from DART: DART's observations see the obs priors updated by the
  earlier observations; here all use the background H(x), as the LETKF does. The results
  therefore depend on the solver only through the localization, not through the update itself.
- The Bayesian step is DART's code line by line (bayes_cov_inflate, linear_bayes,
  enh_linear_bayes, change_GA_IG, the densities, solve_quadratic and the bounds); checked
  against DART v11.27.1 compiled here on 80 cases (both methods, the bounds and the sd lower
  bound hit) to 1e-12 (`oops_generic_adaptive_inflation`).
- One change from DART: the root of the linearized mode equation. DART takes the root closer
  to the prior lambda; for a large innovation that root can lie where the linearized
  likelihood is negative, and lambda then drops, to the lower bound, instead of rising.
  Example: El Gharamti, lambda 1.25, sd 0.5, innovation 10, prior variance 1, obs error
  variance 0.5, gamma 1. DART gives 0.84, which is then held at the lower bound of 1; the
  valid root is 2.25. Here only roots with a positive linearized likelihood (and lambda > 0) are
  taken, which agrees with DART wherever DART's root is valid (all 80 cases). Far larger
  innovations make the likelihood underflow, and lambda is then left unchanged, as in DART.
- 3D only (one time slot). L95 tests: `oops_l95_letkf_adaptive_inflation` (enhanced, from
  1.0/0.6, writes the fields) and `test_l95_sequential_enkf_adaptive_inflation` (EAKF, Anderson
  2009, reads them: the damped prior 1 + 0.9 (1.6123 - 1) = 1.5511 is checked in the log).

### Stand-alone ensemble inflation: "Adaptive field" (2026-12-24)

The lambda field of the adaptive inflation, applied by the stand-alone inflation application
(`EnsembleInflation`: qg_ensemble_inflation.x, mpasjedi_rtpp.x) as a fourth method after
Multiplicative, RTPP and RTPS, for EDA (members not updated by LocalEnsembleDA):
```yaml
inflation:
- method: Adaptive field
  input mean:                # lambda, as written by "adaptive inflation.output mean"
    filename: ...
    date: ...
  variables: [x]             # the variables of the lambda field (default: the analysis
                             # variables); others are not inflated
  damping: 0.9               # lambda -> 1 + damping (lambda - 1) (default 1)
- method: RTPS               # may follow
  factor: 0.5
```
- States: x_i <- mean + sqrt(lambda) (x_i - mean). Increments: as Multiplicative with a field
  factor f = sqrt(lambda): dxa_i <- f dxa_i + (f - 1) (xb'_i - mean(dxa)), so the analysis
  perturbations are multiplied by f and the analysis mean is unchanged. Missing lambda: 1.
- lambda is a prior inflation. For the consistent use, inflate the EDA background members (pass
  them as the "analysis" ensemble, analysis type state) before the members' minimizations.
  Applying it to the analysis perturbations is a posterior inflation and an approximation that
  inflates somewhat more.
- Checked from the output files: the perturbations equal sqrt(lambda) times the input ones to
  2e-14 (increments) and 7e-13 (states, damped), and the mean is unchanged. QG tests:
  `oops_qg_letkf_adaptive_inflation` (a 3D LETKF writes lambda) and then
  `oops_qg_ens_inflation_adaptive_states` (EDA 4D-Var analyses, damped, followed by RTPS) and
  `oops_qg_ens_inflation_adaptive_inc` (3D-Var EDA increments).

## Local particle filter in the LETKF framework (2026-12-16)

`solver: LPF` (`LPFSolver.h`, weights in `LPFWeights.h`) derives from the deterministic LETKF
and replaces only the local weights; local observations (dense or sparse localization,
selection), applyWeights and posterior inflation are the LETKF's.

```yaml
local ensemble DA:
  solver: LPF
  lpf:
    hybrid alpha: 0.5             # wa = a wa_PF + (1-a) wa_LETKF, Wa likewise; 1: pure PF
    target effective size: 0.5    # Neff/N of each tempering step
    max tempering steps: 5
    random seed: 20261216         # rotations between tempering steps
```

- Weights: w_i ~ exp(-beta S_i), S_i = 1/2 sum_j (rho_j/sigma_j^2)(dy_j - Yb_ij)^2 (R-localized).
- LNETF transform (Toedter and Ahrens 2015): mean weights w, perturbation transform
  T = sqrt((N-1)/(1 - sum w^2)) (diag(w) - w w^T)^(1/2): the weighted mean and the unbiased
  weighted covariance; equal weights leave the ensemble unchanged.
- Adaptive tempering: each step takes the largest beta (of what is left) with Neff/N >= target
  (bisection), updates the observation-space ensemble and composes the transforms; the last
  allowed step takes the rest. Between steps a mean-preserving random rotation (Haar on the
  complement of the ones vector, the same at every grid point and task) follows the transform:
  without it the deterministic square root keeps the members' identities and biases the next
  step (two half steps gave 0.49 instead of 0.68, the Kalman mean, in a Gaussian test; 0.71
  with the rotations).
- Prior inflation `mult` applies to the LETKF part only; hybrid covariance, scale-dependent
  localization and cross validation are not supported (error).

Checks (standalone, Eigen): flat likelihood -> identity (1e-15); one step reproduces the
weighted mean and unbiased weighted covariance (3e-15); tempering keeps Neff/N >= target until
the last allowed step; Gaussian, N = 400: mean 0.70/-0.30/0.19 against Kalman 0.67/-0.34/0.21.
Toy local analyses (120 points, obs every 2, GC 6 points, N = 30, 40 trials), analysis RMSE:
linear obs: LETKF 0.455, LPF 0.474, hybrid 0.5 0.459; rain-like max(x, 0): LETKF 0.685,
LPF 0.661, hybrid 0.664 (prior 1.31). Cost of the weights per grid point (N = 30): 2.5-6 times
the LETKF's (2-5 tempering steps, each an N x N eigendecomposition and products).
