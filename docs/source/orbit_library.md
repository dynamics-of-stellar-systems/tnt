# Orbit library

An orbit sampler generates the grid of phase-space initial conditions that
get integrated and weighted against kinematic data as part of
[model search](model_search.md). `orbit_library_settings.orbit_sampler.type`
names one of three registered samplers (`tnt.orbit_library`).

TNT generates initial conditions, integrates individual orbits and evaluates
optional energy diagnostics. Library assembly, trajectory persistence,
observational projection and model-search wiring remain open. See
[What's implemented today](#whats-implemented-today).

## Single-orbit integration

`integrate_orbit(potential, position, velocity, reference_period, settings)`
integrates an already-built Galax potential with Diffrax `Dopri8` and returns
a separate `OrbitTrajectory`. `OrbitIntegrationSettings` defaults to 200
reference periods, 50,000 samples, normalized tolerance `1e-9`, and a maximum
of one million adaptive steps. The packaged configuration uses the same
`orbit_library_settings.tolerance` default. Explicit user values remain valid
overrides. Automatic configuration-to-integration wiring is still unfinished;
direct Python calls use `OrbitIntegrationSettings`. These
defaults are working development settings, not a certified energy-error target.

Changing the resolved tolerance requires a separate model set.

The solve covers `orbital_periods * reference_period`. All three grid samplers
derive from `EnergyShellOrbitSampler`. For each logarithmically spaced shell
radius `r`, they use the energy `Phi(r, 0, 0)` and the circular reference
period `2 pi sqrt(r / |a_x(r, 0, 0)|)`. This period sets a common timescale
for every launch on the shell. A triaxial orbit need not recur after one
reference period.

Call `starts = sampler.generate_initial_conditions(potential)` to obtain unitful
positions, velocities, reference periods and bundle IDs. The sampler computes
its own periods, so callers should remove the former `reference_periods`
argument. If you have a TNT `Potential`, first convert it with
`potential.to_galax(unit_system)`. For unwrapped coordinates of the single
member in each bundle, use `starts.positions.ustrip("kpc")[:, 0]` and
`starts.velocities.ustrip("kpc/Myr")[:, 0]` on the returned object.

TNT deliberately uses the same shell clock for all three samplers. This
lets stationary and origin grids set their durations independently of a
tube search. DYNAMITE uses the circular period at the inner tube boundary
for both tube and stationary starts. TNT uses that refined clock only
inside the boundary search. For equal period counts and identical sampling schedules,
the ratio of TNT to DYNAMITE durations and sample spacings is
`P(r_x) / P(r_boundary)`. Compare physical durations and sample spacings
when interpreting the earlier matched-clock benchmarks.

For duration `D`, the `N = n_stored_timesteps` samples include both endpoints,
with spacing `D/(N-1)`. At least two samples are required. The first state
is the launch and the last is the endpoint. Sampling is deterministic and
requires no random key. The solver still chooses its adaptive steps independently.
For time averages, `trajectory.time_weights` provides normalized trapezoidal
weights. Each endpoint has half the weight of an interior sample.

`Dopri8` is an 8/7 method, not DYNAMITE's DOP853; convergence rather than
identical adaptive steps is the comparison target.

The solve normalizes positions and velocities using a launch length scale
and its reference-period velocity scale. Tolerances therefore do not depend
on whether equivalent coordinates are expressed in pc/yr or kpc/Myr.
Integration diagnostics report success and attempted, accepted and rejected
step counts. To check a successful trajectory in its original potential, use

```python
from tnt.orbit_library import evaluate_energy, evaluate_energy_drift

energy = evaluate_energy(potential, trajectory)
drift = evaluate_energy_drift(potential, trajectory)
maximum, final = drift.max(), drift[-1]
```

Each call evaluates the physical potential at the stored positions in blocks
of up to 128 samples. The first returns specific energies with units. The
second returns absolute changes from the initial energy divided by the squared
characteristic speed, which remains usable for a zero-energy launch. Request
only the quantity you need to avoid evaluating the potential twice.

An unsuccessful trajectory must not be reduced or saved as a valid orbit.
No automatic retry or substitute orbit is used.

Only TNT's curated static Galax potentials (including the Gaussian components
used by TNT MGEs) and native `CompositePotential` compositions are supported.
Nonconstant parameter
objects, rotating Monari bars, arbitrary custom and transformed potentials
raise explicitly. The numerical kernel supports JIT and differentiation
through initial conditions; sampling preparation remains eager, and hard
histogram bins do not gain useful coordinate derivatives merely by using JAX.

Establish float64 precision before importing Galax, normally by importing TNT
first. Galax can create constant arrays during import; enabling JAX float64
later does not promote existing float32 constants. The scientific tests set
the precision before importing Galax, as in the existing sampler test suite.

The default `tolerance=1e-9` is intended for float64 calculations.
[Diffrax's solver guidance](https://docs.kidger.site/diffrax/usage/how-to-choose-a-solver/#stiff-problems)
recommends 64-bit precision for tolerances around `1e-8` or tighter; using
float32 can cause excessive solver steps and non-finite gradients. This
guidance supports the precision requirement, not a specific `1e-9` tolerance.
TNT's choice of `1e-9` comes from the benchmark below. Selecting float32 does
not automatically relax the tolerance, and no precision/tolerance compatibility
guard is implemented. Float32 users must explicitly choose and validate a
looser integration tolerance; the full sampling/integration workflow has not
been validated in that mode. Initial-condition searches also have independent,
fixed tolerances, so changing orbit accuracy alone is insufficient to establish
float32 support. See [JAX numerical precision](configuration.md#jax-numerical-precision).

Numerical regression tests cover 200-period harmonic motion, an eccentric
Kepler ellipse over 20 periods, gradients through initial conditions and a
potential parameter, equivalent units, zero-energy launches, and explicit
solver failures. An integration test also reduces a nested triaxial Gaussian
plus central-mass potential into normalized radial fractions. These checks do
not calibrate the default production accuracy or replace a comparison of
long-time orbit statistics against DYNAMITE's compiled integrator.

A separate controlled integration benchmark now covers 70 paired runs over
twelve shared launches and 120 force probes, including tolerance sweeps,
200/400-period runs, matched native parameters, and Gaussian quadrature
controls. The benchmark originally recommended explicit
`OrbitIntegrationSettings(tolerance=1e-8)` while the code default was `1e-5`.
The working default was subsequently changed to `1e-9`: the largest normalized
energy drift across the twelve 200-period launches decreases from `2.04e-2`
at `1e-5`, to `1.52e-5` at `1e-8`, to `6.76e-7` at `1e-9`. Moving from
`1e-8` to `1e-9` uses about 27% more adaptive steps in total and about 15%
more total measured warm wall time; the timing observations are not a repeated
performance study. This is not a universal accuracy guarantee or evidence
that every spatial/velocity difference from DYNAMITE decreases. The archived
benchmark report and presentation retain their original recommendation.

The benchmark identifies separate force-quadrature and finite-time statistical
issues, particularly at large radius-to-Gaussian-width ratios and on sensitive
outer box orbits. Its raw diagnostic spatial histograms precede production
symmetry operations. A subsequent independent Gaussian force audit establishes
a configurable working quadrature order of 800 for TNT MGE components; see
[Gaussian force quadrature](potential.md#gaussian-force-quadrature). This
does not retroactively change the historical benchmark or certify arbitrary
potentials. Appropriate convergence diagnostics remain necessary before
treating observational contributions as validated. Production projections,
counter-rotating populations, and model
wiring remain separate follow-ups. The earlier start-space comparison below
validates sampling and should not be confused with this integration benchmark.

The measured results are available in the owner-private
[integration comparison presentation](https://tnt-orbit-integration-validation.funbass128.chatgpt.site),
with downloadable scientific figures, a numerical summary, and reproduction
details. Sign in with the owning account to view it. The comparison source
lives in the separate `tnt-dynamite-comparison` repository's
`orbit-integration/` directory, on `codex/orbit-integration-comparison`.

## Uniform mass scaling

For a static potential with every mass multiplied by the same positive
factor `s`, `trajectory.rescaled(s)` preserves positions, multiplies velocities
by `sqrt(s)`, and divides times and the reference period by `sqrt(s)`.
The returned diagnostics describe the original solve. For energy or any
other potential-dependent quantity, supply the matching scaled potential.
Scaling a trajectory alone does not change the potential passed to
`evaluate_energy` or `evaluate_energy_drift`.

## Orbit samplers

The three energy-shell samplers share `rmin`/`rmax` (an explicit length
`Quantity` pair bounding a logarithmic grid of `nE` energy shells, each
shell's energy read off the potential along the `+x` axis), and `nI2`/`nI3`,
two further grid dimensions whose meaning depends on the sampler (below).
`n_bundles()` is `nE * nI2 * nI3` for all three. Field names and roles
match DYNAMITE's own (`orbitstart_f.f90`'s `nEner`/`nI2`/`nI3`) exactly:
`nI2` is always the (first) angular grid count, `nI3` always the second
non-energy dimension -- a second angle for `StationaryGrid`, a radial
count for the two `(x, z)`-plane samplers.

Energy-shell samplers require `0 < rmin < rmax` and positive grid counts.
`XZGridFromBoundary` additionally requires `nI2 >= 4`; the simpler
samplers support a single angular row.

### `StationaryGrid` -- box orbits

Box orbits only, launched from rest exactly on the equipotential surface
(Schwarzschild 1979). `nI2`/`nI3` are an open, bin-centred grid of
`theta, phi in (0, pi/2)` -- never exactly `0` or `pi/2`, which would
respectively collapse every `phi` to one duplicate point on the `z`-axis, or
launch an orbit exactly in the equatorial plane (able to pass through the
centre of a cuspy potential).

### `XZGridFromOrigin` -- tube orbits, uniform grid

Orbits confined to the `(x, z)` plane, launched with velocity purely along
`y` from energy conservation (van den Bosch et al. 2008, MNRAS 385, 647,
sec. 4.3). `nI2` is an open, bin-centred grid of `theta in (0, pi/2)`; at
each `theta`, `nI3` orbits span `[r_floor, r_outer(theta)]` -- `r_floor` a
fixed near-origin floor (a cuspy or BH-dominated potential has
`v_y -> infinity` as `r -> 0`), `r_outer` the equipotential radius in that
direction -- via the "nearly closed" fractional spacing `(k - 0.9) /
(nI3 - 0.8)`, since landing exactly on the equipotential is itself
degenerate (`v_y = 0` there). No search for where tube-orbit support
actually begins or ends: every shell samples the same fixed range, faster
than `XZGridFromBoundary`, whose boundary search adapts the radial grid
to the located orbit-family transitions.

### `XZGridFromBoundary` -- tube orbits, DYNAMITE-matching boundary search

The same `(x, z)`-plane population as `XZGridFromOrigin`, but for a
*regular* energy shell, `nI3`'s radii are bracketed between two located
edges (`boundin`, `boundmid` -- the box/short-axis-tube and
short-axis-tube/long-axis-tube boundaries) rather than spanning the full
range -- van den Bosch et al. (2008) sec. 4.3's scheme, ported directly
from DYNAMITE's own Fortran reference (`orbitstart_f.f90`), matching its
early-stopping search and per-step bracket formulas. Not every shell has a
clean four-region structure: a shell comes back *irregular* when the
`boundin` search hits its own bracket edge, or a long-axis tube is never
found along the sweep. Irregularity isn't purely local to one shell either
-- walking outermost-to-innermost, from the first locally irregular shell
on, every shell inward of it delegates directly to `XZGridFromOrigin`'s own
uniform-grid procedure, without running its own boundary search at all.

### Numerical checks and comparison with DYNAMITE

Every sampler validates the equipotential bracket, root-solver result, and
residual. The residual tolerance is `1e-7` relative to the potential change
across the bracket, so a zero-energy shell remains valid. An unsupported
bracket or failed root search raises `EquipotentialSearchError`.

The boundary sampler also rejects unusable tube-width searches. Numerical
integration failure or exhaustion of the step-attempt budget before either
the crossing target or time ceiling is reached makes a trial unusable. If
the minimization finds no usable candidate, the public sampler raises
`EquipotentialSearchError`. Physical irregularity retains the documented
origin-grid delegation above; a numerical failure is reported explicitly.

A comparison against DYNAMITE's compiled `orbitstart` binary covers four
NGC6278-based viewing geometries (oblate, mild/strong triaxial, near-prolate)
and six energy shells each, from `0.01` to `100 kpc`. Box-orbit median
relative errors are approximately `2.9e-7` to `4.0e-7`, with maximum errors
of `4.2e-6` to `4.6e-6`. Boundary-sampled tube-orbit median relative errors
are approximately `1.1e-5` to `7.8e-5`; the maximum is approximately
`3.1%` in each geometry, at an innermost-shell near-origin point. The median
agreement therefore does not describe every sampled point.

The [public comparison](https://github.com/dynamics-of-stellar-systems/tnt-dynamite-comparison/tree/0df175616073749a5b1453acb326733a62d4dbbb/orbit-start-spaces)
preserves resolved inputs, raw DYNAMITE output, saved arrays, a reproduction
script, and a notebook. It pins TNT
`c1b63564866f41855b01a0fb56701792e7215cbb` and DYNAMITE
`0bd10a9586936bf6b9bcfdcd3679477d812a01d0`.

## Counter-rotating orbits

Every `AbstractOrbitSampler` declares `_add_reverse_copies`: `True` for
`XZGridFromOrigin`/`XZGridFromBoundary` (their orbits have a definite sense
of circulation, and allowing net rotation in the fit needs the opposite
sense too), `False` for `StationaryGrid` (a box orbit has no such sense to
mirror). This isn't a configuration option -- which orbit family a sampler
produces isn't a free modeling choice independent of picking the sampler
type.

For a time-independent potential, a tube orbit's counter-rotating partner
is free to construct once integrated: negating every stored velocity
component at a fixed recorded position gives another exact solution of the
same equations of motion, with no re-integration needed. This is *not*
generally true for a time-dependent potential (e.g. a rotating bar/pattern
speed, not yet supported here). Construction of the reverse
population remains unimplemented.

## What's implemented today

The retained `OrbitLibrary` contract now contains named per-bundle
contribution arrays, stable zero-based bundle IDs, unitful reference periods,
and integration diagnostics. Raw trajectories are separate `OrbitTrajectory`
objects, with explicit times, positions, velocities, and units. Initial
conditions use `OrbitInitialConditions` and retain a size-one member axis;
only one orbit per bundle is supported in this first integration milestone.

Future library assembly should compute each bundle's contributions while
its samples are available, then release them.
An aperture histogram must retain its fraction of the total sampled time,
including time outside the aperture, rather than being normalized to one.
Concrete projection formulas remain owned by the kinematics classes.

Already-binned velocity contributions cannot be generically mass-rescaled.
`OrbitLibrary.rescaled` explicitly raises: contributions at different mass
scales must be calculated while the temporary trajectories remain available.
Any future histogram rebinning approximation needs its own explicit contract.

- **`StationaryGrid`, `XZGridFromOrigin`, `XZGridFromBoundary`**:
  `generate_initial_conditions` and `n_bundles` both work, producing bundle-centre initial conditions from
  an already-built `galax` potential. Configuration validation
  (`_validate_orbit_sampler`) checks this same schema.
- **Builders**: `build_orbit_sampler` consumes the same validated configuration
  schema. `build_orbit_dithering` constructs `CubicOrbitDithering` only for
  `n_dither=1`; larger values raise `NotImplementedError` at construction.
- **Not implemented**: per-bundle dithering beyond one; the
  counter-rotating mirror's actual construction; automatic observational
  projection, model-search integration, and
  `Potential.generate_orbit_library`.
