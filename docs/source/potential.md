# Potential

TNT potentials are assembled from one or more named components (e.g. a
stellar mass distribution, a dark-matter halo, a central black hole, ...).
A component is specified by its `type` and, optionally, a
`parameterization` -- both discussed below.

This part of TNT is under active development. Some of what's described below
is signature-only scaffolding rather than a working implementation -- see
[What's implemented today](#whats-implemented-today) and `tnt.potential`'s
own module docstring for exactly what raises `NotImplementedError`.

## Component types

TNT potential components are backed by [`galax`](https://github.com/GalacticDynamics/galax), a JAX library for galactic dynamics. `potential.<name>.type` names one of a
curated set of 25 `galax.potential` classes (e.g. `"NFWPotential"`);
see `tnt.potential._SUPPORTED_GALAX_TYPES` for the exact list.

Some `galax.potential` classes are not supported: abstract/base classes;
pre-packaged multi-component bundles with no free parameters of their own,
like `MilkyWayPotential` (its `disk`/`bulge`/`halo`/`nucleus` fields are
themselves sub-potentials, not `Quantity` parameters); wrapper/transform
decorators needing a required nested potential object; and classes needing
a required non-`Quantity` hyperparameter (e.g. `MultipolePotential`'s
`l_max: int`) -- none representable by a component's scalar
`parameters.<name>.value` schema. Each curated class also carries a
mass-rescale exponent per native parameter (see [What's implemented
today](#whats-implemented-today)).

In addition to `galax` potential components, TNT provides MGE-based
component types -- triaxial (`"TriaxialLightMGEPotential"`/
`"TriaxialMassMGEPotential"`) and oblate axisymmetric
(`"OblateLightMGEPotential"`/`"OblateMassMGEPotential"`) (see
[MGE composite types](#mge-composite-types)).

## Gaussian force quadrature

The four TNT MGE component types evaluate Gaussian potentials directly through
Galax. Their fixed Gauss-Legendre quadrature order is configured separately
from orbit integration:

```yaml
numerics_settings:
  jax_enable_x64: true
  gaussian_potential_quad_order: 800

orbit_library_settings:
  accuracy: 1.0e-9
```

`gaussian_potential_quad_order` is a positive integer. It controls every
Gaussian in each TNT MGE potential, including potential-derived forces, and
is retained through mass rescaling. It is a static numerical setting, not a
fitted physical parameter. Non-MGE components do not use it. The two
`mge_settings` mass-bin quadratures are separate calculations and retain
their existing settings.

The working default **800** comes from an independent force audit over
11 shapes, axis ratios down to `0.01`, and sampled radii from `1e-4` to
`1e4` Gaussian widths. It gave a largest sampled vector-relative force error
of `1.86e-9` (`8.95e-12` for `q>=0.03`). Order 200 reached approximately
11% error at 10,000 widths, while thin central configurations needed higher
order too. Order 800 cost about three times as much as order 200 in repeated
Linux CPU force-only measurements. These are sampled results, not a guarantee
over all shapes/radii, and do not predict full orbit/library runtime or GPU
performance. The reproducible audit, raw results, and limitations are in
`benchmarks/README.md` and `benchmarks/results/gaussian_forces.json` at
commit `5106659` on the benchmark branch.

Users overriding the order should compare forces and retained orbit
contributions against a higher order over their actual spatial domain.
Radii here are relative to **each Gaussian's width**, including narrow
components, rather than a single galaxy scale. More extreme shapes/radii,
parameter derivatives, and float32 require additional validation. There is
no automatic order adaptation, per-force error estimate, interpolation grid,
or asymptotic regime switch in this implementation.

`ModelIterator.from_configuration` passes the resolved order into
`Potential.resolve`. Programmatic callers can specify it explicitly:

```python
resolved = Potential.resolve(
    potential_settings, mges, gaussian_potential_quad_order=800
)
```

The same keyword is supported by `AbstractPotentialComponent.resolve`.
Direct MGE component construction has an `integration_order` keyword with
the same default. Constructing Galax Gaussian objects directly bypasses
TNT's configuration; supply Galax's `integration_order` explicitly in that
case. TNT does not change Galax's own constructor defaults.

The resolved order is preserved under `numerics_settings` and is
resume-critical. Changing it requires a separate model set. Historical
configurations without this field are not automatically assigned an inferred
Galax order by the resume-compatibility checker.

## Parameterizations (optional)

By default, TNT assumes a component's own native `galax` parameterization --
however other parameterizations may be preferred. NFW is the
motivating example: `galax.potential.NFWPotential`'s native parameters are
a characteristic mass `m` and scale radius `r_s`, but it may be more
appropriate to search over (concentration, $M_{200c}$). The optional `parameterization`
field can be used to specify alternatives:

- **Omitted**: `parameters` must match the native `galax` names exactly.
- **Given**: names a registered conversion from some other parameter
  convention into the native `galax` fields. Today, NFW registers
  `concentration_m200`, converting a concentration `c` and $M_{200c}$ (mass
  enclosed within the radius where the mean density is 200 times the
  critical density) into native `(m, r_s)`. Some parameterizations need more
  than a component's own `parameters` to convert -- `concentration_m200`
  also needs `H` from the resolved configuration's
  `cosmological_parameters` section (the Hubble parameter at the halo's own
  epoch, not necessarily today's H0) to compute the critical density.

  A parameterization converts only within one component's own raw
  parameters; it can't depend on another component's resolved state (e.g. a
  mass ratio to another component's total mass) -- components are resolved
  independently of each other. That kind of cross-component relationship
  belongs to the parameter generator/search space rather than to potential
  construction; parameterization remains component-local.

Every registered parameterization also converts back: `AllModels`' table
always reports a component's parameters the way its configuration actually
specified it (`dh.c`/`dh.M_200` under `concentration_m200`, not `dh.m`/
`dh.r_s`), even after `parameter_space_settings.potential_rescalings`
rescales the underlying `galax` potential -- rescaling only knows how to
scale native parameters (see [What's implemented today](#whats-implemented-today)),
so the raw parameterization's values are recomputed from the rescaled
native ones, not carried through unchanged.

## Configuration reference

```yaml
potential:
  bh:
    type: "PlummerPotential"      # a galax.potential class name
    parameters:
      m_tot:                      # galax's own native kwarg name
        value: 5.0
        unit: "Msun"
        fixed: true
      r_s:
        value: 1.0e-3
        unit: "kpc"
        fixed: true

  dh:
    type: "NFWPotential"
    parameterization: "concentration_m200"   # non-native
    parameters:
      c: {value: 8.0, fixed: true}
      M_200: {value: 1.0e12, unit: "Msun", fixed: true}
```

- `type` (required): a `galax.potential` class name, or one of the four MGE
  composite type names.
- `parameterization` (optional): a named conversion registered for `type`.
  Omit it to use `type`'s native parameters directly. Registered:
  `concentration_m200` for `NFWPotential` (`(c, M_200)` -> `(m, r_s)`),
  `pqu` and `T_maj_min` for `TriaxialLightMGEPotential` /
  `TriaxialMassMGEPotential` (intrinsic shape coordinates -> viewing angles),
  and `q_min` for `OblateLightMGEPotential` / `OblateMassMGEPotential`
  (the anchor Gaussian's intrinsic axial ratio -> `inclination`).
- `parameters` (required): one entry per parameter the resolved
  `type`/`parameterization` pair expects -- every native field, including
  ones with a `galax` constructor default (e.g. `TriaxialHernquistPotential`'s
  `q1`/`q2`) -- each with a `value` and, if it carries physical units, a
  `unit`.

Every declared component is part of the assembled potential -- to leave one
out, remove or comment out its entry.

Configuration preparation checks parameter names and declared physical
dimensions. When a proposed parameter set is turned into a runtime potential,
TNT additionally requires every value to be a scalar, finite `Quantity` and
applies the physical-domain rules owned by that component type. Raw
parameterization values are checked before conversion; the resulting native
parameters are checked again afterward. This catches invalid inputs such as
non-positive masses or scale lengths, non-positive NFW `c`/`M_200`, profile
slopes outside their analytic domains, invalid axis ordering, and invalid MGE
normalizations before a `galax` potential or orbit library is constructed.
Masses, MGE normalizations, and every scale length are strictly positive;
zero is not a disabled-component convention or an accepted limiting case.
`MonariEtAl2016BarPotential.alpha` and its pattern speed `Omega` remain signed
parameters, so either rotation direction is representable.
Comparisons convert compatible units locally but do not normalize or replace a
parameter's declared unit. MGE deprojection continues to own the more complex
viewing-geometry checks that depend on the MGE data itself.
For `StoneOstriker15Potential`, the halo radius must also be separated from
the core radius by more than `eps**(1/5)` of the larger radius, where
`eps` is the active floating-point precision's machine epsilon. Near-equal
radii are rejected because the potential calculation loses gradient accuracy.

`Potential.build_with_validity` is the single construction interface. It returns
the potential and a JAX boolean indicating
whether its proposed numerical parameters are valid. One complete proposal
must contain exactly the resolved component names. Names, real scalar types,
array shapes, and unit dimensions remain setup errors. A caller must use the boolean to condition
any derived calculation: a potential returned with a false flag is not a
valid physical model. Native parameters and traceable registered conversions
are supported, including NFW's `concentration_m200`. Conversions check both
raw and converted parameter validity before allowing differentiation;
invalid converted components contain zero placeholders in the converter's
output units. This also rejects proposals whose positive raw values overflow
or otherwise produce invalid native parameters. All four MGE component types
support native viewing angles and normalization inside one JAX trace.
MGE `q_min`, `pqu`, and `T_maj_min` conversions are also traceable, with the
same anchor selection, endpoint margins and round-trip accuracy checks as the
standalone scientific conversions. `ModelIterator` calls this interface once
per proposal and checks the flag before orbit integration. Invalid proposals
are recorded with their raw parameters and a generic numerical-validation
warning; static setup errors propagate. Batched construction via `jax.vmap`
is tested, but iterator batching and prior integration remain future work.

The standalone shape methods also have traced `with_validity` counterparts:
`inclination_from_q_min_with_validity`, `triaxial_viewing_angles_with_validity`,
and `viewing_angles_from_T_Tmaj_Tmin_with_validity`. They share their numerical
predicates with the diagnostic methods and return zero angle placeholders for
invalid conversions. Callers must condition subsequent use on the flag.
Shape bounds compare unit-free ratios: `0.6` and `60 percent` have the same
domain, while gradients and reported raw parameters preserve the declared
coordinate scale and units.

The inverse methods `q_min_from_inclination_with_validity`,
`triaxial_intrinsic_shape_with_validity`, and
`T_Tmaj_Tmin_from_viewing_angles_with_validity` return unit-free JAX scalars
(a tuple for triaxial shape) and a scalar validity flag. They share numerical
predicates with the ordinary inverse methods, independently of template
normalization. Invalid results are zero placeholders with zero derivatives,
including in mixed batches; static unit, type, and shape errors still raise.
The ordinary inverse methods return Python floats and raise
`MGEDeprojectionError` for invalid numerical geometry.

Triaxial inverse validity checks only the flattest Gaussian's geometry and
covariance-inversion accuracy, with its own `PA_twist` included. Other
Gaussians can still fail deprojection at those global angles: a true inverse
flag does not replace full-MGE construction validation. `T_maj_min` recovery
also rejects its coordinate singularities (`q=1`, `p=1`, or `p=q` at the
working precision). No angle folding or endpoint correction is applied by
the inverse; it reports the shape actually represented by the supplied angles.

Registered MGE `invert` converters and `raw_potential_parameters` also support
JAX tracing, including after potential mass rescaling. Recovered values retain
the units declared in configuration. These reporting interfaces return
dictionaries without validity flags: invalid ordinary MGE reporting raises,
while invalid traced shape coordinates are nonfinite. Use reporting only on a
successfully constructed potential. For conversion of arbitrary proposed angles,
use the standalone inverse `with_validity` methods and check their flag.

For example, one complete triaxial-angle proposal can be recovered in a
compiled function without converting traced values to Python scalars:

```python
recover = jax.jit(lambda angles: mge.triaxial_intrinsic_shape_with_validity(*angles))
(p, q, u), valid = recover((theta, phi, psi))  # scalar angle Quantities
```

Inside another compiled calculation, use JAX control flow to condition use of
the recovered shape on `valid`. Angle inputs must be real scalar Quantities;
boolean and complex-valued angles are static setup errors. Away from the
forward conversion's precision margins, converting shape coordinates to angles
and back has identity derivatives within numerical tolerance. That identity
does not apply to clamped compression endpoints or the singular edge-on
inclination derivative.

Migration: replace `build_potential(...)` or `Potential.build(...)` with
`potential, valid = Potential.build_with_validity(...)` and check `valid`
before using the result. `Potential.from_settings(...)` is removed; call
`Potential.resolve(settings, mges)` once, then reuse its result with the builder.
Standalone calls can use `if bool(valid)`; compiled calls need JAX control flow.

Native MGE construction validates the complete set of Gaussians: intrinsic
`0 < q <= p <= 1`, positive finite density, width and mass in declared units
and local `Msun`/`kpc` units.
Validity does not certify
construction derivatives: forward/reverse derivative agreement is tested in
focused regression cases, not recomputed for every proposal.
Accepted shape endpoints retain their value-validity policy: edge-on `q_min`
has a finite inclination but an unbounded conversion derivative, and a `pqu`
compression endpoint uses the precision margin described below, with a clipped
compression derivative. A true flag therefore does not promise usable
derivatives at these endpoints. Interior derivatives and endpoint limitations
are covered by regression tests.
Gaussian masses are calculated locally in `Msun` and
`kpc`; width factors are multiplied with density rather than first cubing a
width in its declared unit. The conversion boundary is preserved during
compilation. Gaussian widths are also converted to `kpc` before Galax forms
their powers. These local calculations preserve stored MGE columns and
proposal units, including integer-valued input columns; Gaussian-width arithmetic
uses floating-point arrays. Equivalent
physical widths in `pc`, `kpc`, and `km` give the same construction and numerical
results within rounding error.
Oblate deprojection rejects cancellation in `q_obs**2 - cos(i)**2` when its
roundoff estimate exceeds `50 * sqrt(eps)` relative error. Triaxial deprojection
checks the conditioning of the map from intrinsic diagonal covariance to sky
covariance and verifies the recovered sky covariance. The relative roundoff
estimate for the smallest intrinsic variance and the residual relative to the
smallest observed variance must each stay within `50 * sqrt(eps)`. Here `eps`
is machine epsilon at the active precision. These are conservative accuracy
guards, not clipping or normalization of physical parameters. Exactly circular
projected rows use their analytic spherical solution to avoid roundoff beyond
`q=1` or `u=1`.

Standalone MGE deprojection methods retain diagnostics from shared predicates.
Invalid traced MGEs contain zero intrinsic placeholders; callers must condition
all use, including `to_galax`, on the combined flag. Physical surface intensity
is preserved; deprojection conserves `2*pi*I*sigma_observed**2*q_observed` per
Gaussian. Validity covers construction, rather than every possible subsequent
calculation at arbitrary coordinates or in arbitrary units. In particular,
the flag does not certify Galax's fixed-order Gaussian potential quadrature.
Very thin Gaussians can have inaccurate potential values and gradients even
when native deprojection and construction are reliable; quadrature accuracy
is a separate numerical concern.

The controlled orbit-integration benchmark also finds that large
radius-to-Gaussian-width ratios can under-resolve the fixed order-50
quadrature. With DYNAMITE's constants and resolved component parameters
matched, increasing the order to 200/400 reduces the largest relative
acceleration discrepancy over 120 probes from about `3.65e-3` to `5.84e-8`.
These higher-order variants are comparison controls; TNT has not yet adopted
a production quadrature policy. A tighter orbit-solver tolerance alone cannot
remove a force-evaluation discrepancy.

### MGE composite types

All four build a potential from a named Multi-Gaussian Expansion (MGE) --
TNT provides these directly, since `galax.potential` has no "sum of
Gaussians" potential of its own to name for the MGE-specific
deprojection/composition wiring. All require an `mge` field naming a
registered MGE (see [Configuration preparation](configuration.md)), and
split along two independent axes:

- **Mass parameterization**: light types (`ml`, a mass-to-light ratio) vs.
  mass types (`mge_mass_scale`, a pure multiplicative scale factor on an
  already mass-calibrated MGE) -- TNT's own parameter names, not `galax`'s.
- **Deprojection convention**: triaxial types (`theta`/`phi`/`psi`, the
  global viewing angles the MGE is deprojected under -- see
  `AbstractMGE.deproject_triaxial`) vs. oblate axisymmetric types (a single
  `inclination`, in `(0, 90]` degrees -- see `AbstractMGE.deproject_oblate`,
  which also requires the named MGE's `PA_twist` to be zero for every
  component, an axisymmetric system having no isophote twist). The
  axisymmetric deprojection is the oblate convention only (`p = B/A = 1`,
  `q = C/A <= 1`); a prolate spheroid needs a different relation and would
  get its own `Prolate...` types. The triaxial types also accept
  `parameterization: "pqu"`, taking the intrinsic axis ratios `(p, q, u)` in
  place of `(theta, phi, psi)`, or `parameterization: "T_maj_min"`, a
  reparameterization of that same `(p, q, u)`. The oblate types accept
  `parameterization: "q_min"`, taking the flattest observed (anchor)
  component's intrinsic axial ratio in place of `inclination` -- see "What's
  implemented today" below.

```yaml
potential:
  stars:
    type: "TriaxialLightMGEPotential"
    mge: "mge_lum"
    parameters:
      ml: {value: 5.0, unit: "Msun / Lsun", fixed: true}   # a mass type uses mge_mass_scale instead
      theta: {value: 1.0, unit: "rad", fixed: true}
      phi: {value: 0.5, unit: "rad", fixed: true}
      psi: {value: 0.0, unit: "rad", fixed: true}

  # or, with the intrinsic-shape parameterization:
  stars_pqu:
    type: "TriaxialLightMGEPotential"
    parameterization: "pqu"
    mge: "mge_lum"
    parameters:
      ml: {value: 5.0, unit: "Msun / Lsun", fixed: true}
      p: {value: 0.85}   # B/A,   0 < q < p <= 1
      q: {value: 0.60}   # C/A
      u: {value: 0.93}   # compression, max(q/q', p) < u <= min(p/q', 1)

  # or, reparameterized for more uniform sampling:
  stars_T_maj_min:
    type: "TriaxialLightMGEPotential"
    parameterization: "T_maj_min"
    mge: "mge_lum"
    parameters:
      ml: {value: 5.0, unit: "Msun / Lsun", fixed: true}
      T: {value: 0.43, fixed: true}       # in [0, 1]
      T_maj: {value: 0.49, fixed: true}   # in [0, 1]
      T_min: {value: 0.39, fixed: true}   # in [0, 1]

  bulge:
    type: "OblateLightMGEPotential"
    mge: "mge_bulge"
    parameters:
      ml: {value: 3.0, unit: "Msun / Lsun", fixed: true}
      inclination: {value: 90.0, unit: "deg", fixed: true}   # edge-on; must be in (0, 90] deg

  # or, with the intrinsic-shape parameterization:
  bulge_q_min:
    type: "OblateLightMGEPotential"
    parameterization: "q_min"
    mge: "mge_bulge"
    parameters:
      ml: {value: 3.0, unit: "Msun / Lsun", fixed: true}
      q_min: {value: 0.6}   # anchor component's C/A, 0 < q_min <= q'
```

A non-fixed parameter must either declare its own `prior` or be one a
registered *default prior* always samples instead (see
[Priors](priors.md)); this page isn't about search behavior, so every
`ml`/`mge_mass_scale`/`theta`/`phi`/`psi`/`T`/`T_maj`/`T_min`/`inclination`
above declares `fixed: true` explicitly. `p`/`q`/`u` and `q_min` are the
exception: left without `fixed` (the packaged default, `fixed: false`) and
with no `prior`, because `pqu` and `q_min` both have a registered default
prior that always samples them regardless -- `ml`/`mge_mass_scale` has no
such exemption, which is why it still needs `fixed: true` even in those two
examples.

## What's implemented today

- **Every curated type** (`parameterization` omitted): the component
  resolves and `to_galax()` (building the actual `galax` potential object)
  works for every class in `tnt.potential._SUPPORTED_GALAX_TYPES` -- 25
  classes, from ordinary single-component potentials (`PlummerPotential`,
  `NFWPotential`, `HernquistPotential`, ...) to triaxial and bar potentials.
  `rescale()` works for every native parameter of every curated class,
  each with an individually confirmed mass-rescale exponent -- curated
  rather than derived from dimension, since dimension alone doesn't
  determine a parameter's role: `MonariEtAl2016BarPotential`'s `Omega`
  (bar pattern speed, stays fixed) and `v0`
  (sets the potential's amplitude, scales) share the same time-power but
  play opposite roles. Adding a new class to the curated set requires the
  same kind of direct verification against `galax`'s own potential formula
  for every one of its parameters.
  Runtime construction also validates the scalar/finite contract and each
  curated parameter's physical domain before constructing the component.
- **NFW's `concentration_m200` parameterization**: implemented and verified
  against `galax`'s own enclosed-mass function. Converts a concentration `c`
  and $M_{200c}$ into native `(m, r_s)` via the critical-density definition
  of $M_{200c}$, using the configured Hubble parameter $H$ (the value at the
  halo's epoch, not necessarily the present-day $H_0$):
  $\rho_\mathrm{crit} = 3 H^2 / (8\pi G)$,
  $r_{200} = (3 M_{200} / (4\pi \cdot 200 \rho_\mathrm{crit}))^{1/3}$,
  $r_s = r_{200} / c$, $m = M_{200} / (\ln(1+c) - c/(1+c))$. The
  mass-shape calculation uses a Taylor series through $c^{10}$ for
  $c < 0.01$ to avoid cancellation, with a custom derivative for the mass
  quotient that avoids squaring the small denominator. Conversions with
  unrepresentable native values or mass/concentration derivative coefficients
  are rejected. Critical-density and radius calculations use local `Msun`,
  `kpc`, and `Myr` units, including when $H$ is declared in inverse seconds,
  to keep differentiation reliable in either precision. The native mass
  retains its declared mass unit; the scale radius is in `kpc`. The reverse
  conversion, native `(m, r_s)` back to `(c, M_200)`, is implemented too --
  used to build `AllModels`' table columns -- but has no closed form:
  `rescale()` scales `m` while holding `r_s` fixed, which is *not* the same
  as holding `c` fixed and scaling `M_200`, so recovering `c` after a
  rescale means solving a transcendental equation. Solved numerically via
  bisection, verified by confirming the round trip is self-consistent
  (converting the recovered `(c, M_200)` forward again reproduces the same
  rescaled `(m, r_s)`), since there's no independent closed-form answer to
  check against. JAX gradients through the inverse use the derivative of
  the solved equation; differentiating bisection decisions directly would
  give incorrect zero gradients.
- **All four MGE composite types**: implemented. The named MGE is
  deprojected -- triaxial types under `theta`/`phi`/`psi`
  (`AbstractMGE.deproject_triaxial_with_validity`), oblate axisymmetric types under a
  single `inclination` (`AbstractMGE.deproject_oblate_with_validity`) -- when the
  component itself is built from a proposed point in parameter space, not
  lazily inside `to_galax()`, so an invalid viewing geometry
  (a deprojection with no real solution or intrinsic axial ratios outside
  TNT's `0 < q <= p <= 1` convention) returns `valid=False` before
  anything downstream is attempted. Standalone diagnostic deprojection
  methods still raise `tnt.mge.MGEDeprojectionError`. `to_galax()` then
  sums one `galax.potential.TriaxialGaussianPotential` /
  `AxisymmetricGaussianPotential` per Gaussian component. TNT uses these
  native `galax` Gaussian potentials and `CompositePotential` directly rather
  than defining a custom `galax.potential.AbstractPotential` subclass; each
  density matches its
  `Deprojected3DMGE` counterpart term for term (`r_s <-> sigma`,
  `q1 <-> p`, `q2 <-> q`; an oblate axisymmetric deprojection's `p` is always 1),
  giving a direct, verified `m_tot = I * p * q * (2*pi)**1.5 * sigma**3`
  conversion per component. `(theta, phi, psi)` / `inclination` are native.
- **The triaxial MGE types' `pqu` parameterization**: implemented. Replaces
  `(theta, phi, psi)` with the intrinsic axis ratios `p = B/A`, `q = C/A` and
  the scale-length compression `u` of the triaxial-Schwarzschild /
  DYNAMITE-successor literature (van den Bosch et al. 2008, MNRAS 385, 647;
  the same equations DYNAMITE's `triax_pqu2tpp` uses). The conversion is
  anchored at `q' = min(component q)`; if that Gaussian has a non-zero
  `PA_twist` it is folded into `psi` so `(p, q, u)` keep their stated meaning
  whatever the MGE's twist profile. Each `(p, q, u)` corresponds to exactly
  one `(theta, phi, psi)`, which then deprojects every Gaussian as usual.
  `(p, q, u)` must satisfy `0 < q <= p <= 1` and `p < u <= 1` as
  data-independent parameter constraints; a genuine triaxial deprojection
  additionally needs `q < p` (`q == p` is the prolate limit) and, against the
  MGE, `max(q/q', p) < u <= min(p/q', 1)` (lower endpoints excluded, upper
  endpoints `u = 1` and `u = p/q'` are valid limiting geometries). Anything
  outside that -- or a domain so narrow no interior geometry is representable
  at the active JAX precision -- makes the build return `valid=False`,
  which the iterator records as an invalid model. Near the upper endpoints
  `u` is evaluated a small margin inside the
  domain (`~1.4e-3` at float32, negligible at float64), so a declared `u = 1`
  is honoured to that margin and `AllModels` reports the recovered value.
  Both directions are `AbstractMGE` methods (`triaxial_viewing_angles` and its
  inverse `triaxial_intrinsic_shape`, which checks the anchor's geometry
  independently of full-MGE construction), so a `(p, q, u)` config and its equivalent
  `(theta, phi, psi)` config build an identical potential and `AllModels`
  reports either faithfully. `pqu` is registered only for
  `TriaxialLightMGEPotential` and `TriaxialMassMGEPotential`.
- **The triaxial MGE types' `T_maj_min` parameterization**: implemented. A
  second, bijective reparameterization of `pqu`'s own `(p, q, u)` as
  `(T, T_maj, T_min) = ((1-p^2)/(1-q^2),\ (1-u^2)/(1-p^2),\ ((uq')^2-q^2)/(p^2-q^2))`
  (Quenneville, Liepold & Ma 2022, ApJ 926:30, sec. 3) -- each in `[0, 1]`,
  chosen so uniform sampling doesn't concentrate on the pathologically flat
  models `(p,q,u)`/`(theta,phi,psi)` sampling can produce. Not a new
  deprojection: converts to `(p, q, u)` at the same `q' = min(component q)`
  anchor `pqu` uses, then defers to it for everything else -- domain,
  precision-margin, and singularity handling included. A requested
  `(T, T_maj, T_min)` is additionally accepted only if it round-trips
  through that conversion and back within a combined absolute+relative
  tolerance (tight at float64, looser at float32) -- `pqu`'s own
  precision-margin clamp on `u` is negligible in `(p, q, u)` space, but the
  `T_maj_min` reparameterization's own divisions can amplify that same
  clamp into a materially different requested shape; a point that
  fails this check returns `valid=False`, just like an
  out-of-domain proposal, rather than silently building a different point.
  `T_maj_min` is registered only for `TriaxialLightMGEPotential` and
  `TriaxialMassMGEPotential`, same as `pqu`.
- **The oblate MGE types' `q_min` parameterization**: implemented, the
  oblate counterpart of `pqu`. Replaces the single `inclination` with the
  intrinsic axial ratio `q_min` of the flattest observed (anchor) Gaussian
  component, `q_obs' = min(component q)`, via
  `q_obs'^2 = q_min^2 sin(i)^2 + cos(i)^2`. `q_min` must satisfy
  `0 < q_min <= 1` as a data-independent parameter constraint; against the
  MGE it additionally needs `q_min <= q_obs'` (`q_min == q_obs'` is the
  valid, inclusive edge-on limit `i = 90 deg`) and a non-circular anchor
  (`q_obs' < 1`). Anything outside that -- or a `q_min` too close to 1
  (spherical) to invert reliably at the active JAX precision -- makes the
  build return `valid=False`, which the iterator records as an invalid
  model. Both directions are `AbstractMGE` methods
  (`inclination_from_q_min` and its inverse `q_min_from_inclination`, which
  reads the anchor's intrinsic `q` using the shared oblate geometry checks), so a
  `q_min` config and its equivalent `inclination` config build an identical
  potential and `AllModels` reports either faithfully. `q_min` is registered
  only for `OblateLightMGEPotential` and `OblateMassMGEPotential`.
  Shape conversion and inverse reporting check geometry independently of the
  unscaled MGE template's integrated luminosity or mass; construction checks
  density and mass after applying the proposal's normalization.
  Before accepting the converted inclination, TNT checks that the recovered
  intrinsic ratio differs from the requested `q_min` by no more than
  `50 * sqrt(eps)` **relative error**, using the active JAX precision.
  This permits approximately `0.000075%` at float64 and **1.73% at float32**;
  it is an acceptance ceiling, not the typical error. Thin or nearly circular
  configurations outside this accuracy limit are rejected as invalid models.
  `AllModels` reports the recovered ratio rather than the exact requested
  value. Use the default float64 setting when percent-level shape error is
  unacceptable.
- **`Potential.generate_orbit_library`**: not implemented. Orbit *sampling*
  is implemented (see [Orbit library](orbit_library.md)); orbit
  *integration* and weighting, which this method would orchestrate, are
  not.
