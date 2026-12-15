# PR #96 (provisional): orbit dithering audit

Date: 2026-12-15. Reviewed by Claude for Prash.

No PR exists yet for this branch (`codex/orbit-dithering`, head
`049f6fd34c5233e5bb7ec815855d2eac7580c997`, base `main` at
`7b9f42aa03e79b0dec0b3a86c0e49548bd8b3e70` — this branch is current with
`main`, no rebase needed). The filename uses the next sequential PR number
as a placeholder; rename it once the PR is opened.

**Update 2026-12-15 (re-review): see the "Re-review: follow-up commit
10f3699" section below. All findings from the original review are now
resolved or explicitly accepted; the branch is ready for a PR.**

Scope, per the review request: sampler-independent orbit dithering only.
Orbit integration, observable accumulation and weight solving are out of
scope and untouched.

## Recommendation

No blocking issues. The implementation is mathematically and physically
correct everywhere checked, matches its own documentation exactly (including
the stated `epsilon^2 = ||Δx||^2/r_c^2 + ||Δv||^2/v_c^2` identity, verified
analytically and numerically), and `sp.ccp` (`tnt/support_points.py`) is
untouched. Findings below are minor: one test-coverage gap worth closing,
and two observations worth a one-line docstring/comment rather than a code
change. No production code was changed by this review. No GitHub review,
comment, commit, push, or merge was performed.

## Findings

### 1. [Minor, test coverage] `_validate_dithering`'s rejection paths are untested

Location: `tnt/configuration/validation.py:754-764`.

`_validate_orbit_sampler` has dedicated rejection tests in
`tests/unit_tests/test_configuration.py` for each of its invalid-field cases
(`rmin`, `nI2`, `nI3` — e.g. `test_read_rejects_non_positive_orbit_sampler_rmin`,
`test_read_rejects_boundary_orbit_sampler_with_too_few_theta_rows`).
`_validate_dithering`, added alongside it, has no equivalent: nothing in
`test_configuration.py` exercises a non-boolean `enabled`, a non-positive
`epsilon`, a missing key, or an unknown key through the config-reading path.
The only coverage of this function is indirect, through
`OrbitDithering.__check_init__` in `tests/unit_tests/test_dithering.py`'s
`test_invalid_k`, which exercises the `K` branch only (object construction,
not config reading) and never touches `enabled`/`epsilon`.

The happy path is exercised (both `tests/integration_tests/configuration.yaml`
and `tnt/defaults/default_config.yaml` carry valid `dithering` blocks that
every config-reading test implicitly validates), so this is a coverage gap,
not a correctness bug — but it's the same category of gap the project
already fixed for the sibling `orbit_sampler` validator in this same
function.

Suggested fix: add `test_read_rejects_*` cases for `dithering.enabled`,
`dithering.epsilon`, a missing key, and an unknown key, mirroring the
existing `orbit_sampler` tests.

### 2. [Observation] "double precision even for float32 launches" doesn't survive into `generate_bundles`'s output

Location: `tnt/orbit_library/dithering.py:29-44` (docstring at line 31) and
`:130`.

`support_points`'s docstring promises double precision "even for float32
launches," and that's true of the geometry search itself: `jax.enable_x64()`
scopes the BFGS optimisation to float64 regardless of the process-wide
setting (confirmed: the returned array is `float64` even when
`numerics_settings.jax_enable_x64: false` is configured). But
`generate_bundles` (line 130) then multiplies this float64 array against
`scales`/`centres`, which are float32 under that same configuration. Reproduced
directly: with `jax_enable_x64` set to `false` via `tnt.numerics.configure_jax_precision`,
calling `OrbitDithering(True, 12, 0.02).generate_bundles(...)` returns
float32 `bundles` and fires
`UserWarning: Explicitly requested dtype float64 ... will be truncated to
dtype float32` on every call (the multiplication isn't cached the way
`support_points` is).

This is consistent with how the rest of the codebase already behaves under
`jax_enable_x64: false` — `tests/unit_tests/test_potential.py`'s `[False]`
parametrisations hit the identical warning already, and the project's
default (`DEFAULT_JAX_ENABLE_X64 = True` in `tnt/numerics.py`) makes the
`false` path a deliberately-supported but non-default configuration. Not a
regression and not worth a code change. Worth a one-line docstring note at
line 31, since "even for float32 launches" reads as a promise about the
dithered bundle's own precision, when it actually only covers the internal
optimisation.

### 3. [Observation] The maximise-sum-of-distances objective is not equally isotropic at every `K`

Location: `tnt/orbit_library/dithering.py:37-39`.

Checked the covariance residual `max|XᵀX/K - I/6|` and the minimum pairwise
angle for `K ∈ {12, 24, 36, 72}`:

| K | min pairwise angle | isotropy residual |
|---|---|---|
| 12 | 90.000° | 7×10⁻⁹ |
| 24 | 70.529° | 5×10⁻⁹ |
| 36 | 61.566° | 2.9×10⁻³ |
| 72 | 60.000° | 1.2×10⁻⁹ |

`K=36`'s configuration is the genuine global optimum of the stated
objective — reproduced across 20 random BFGS initialisations, all converging
to the identical objective value (≈ -888.19252854) — not a local-minimum
artefact of the fixed seed. It simply isn't as isotropic in the
second-moment sense as the other three `K` values checked. 2.9×10⁻³ against
a scale of 1/6 ≈ 0.167 is small (≈2% relative), so the docs' "approximately
uniform coverage" claim still holds, but it's worth knowing this varies by
`K` rather than being uniformly tiny, in case a future `K` lands on a worse
optimum of the same objective.

Not a defect; no suggested fix beyond awareness.

## Verification performed

Mathematical and physical checks, run directly against the module (not
just via the existing tests):

- **Antipodal symmetry, unit norm, zero centroid**: confirmed to the
  `atol=1e-14`/`1e-9` level the existing `test_geometry` already checks, for
  `K ∈ {12, 24, 36, 72}` (added 36, 72 beyond the test's own `{12, 24}`).
- **Angular quadrature** (`_angular_rule`, line 47-54): confirmed
  `sum(weights) == 1`, `⟨1⟩=1`, `⟨x²⟩=1/3`, `⟨z⁴⟩=1/5` to machine precision.
  Confirmed the 24-point equal-spacing in `phi` exactly aliases an `m=24`
  azimuthal Fourier mode to a nonzero mean (`⟨cos(24φ)⟩ = 1`, as expected for
  any equal-spaced rule) — a real but practically irrelevant limitation,
  since the galaxy potentials TNT targets have no `m=24` component.
- **`ε² = ‖Δx‖²/r_c² + ‖Δv‖²/v_c²`**: derived from the code algebraically
  (offsets are `ε·(r_c,r_c,r_c,v_c,v_c,v_c)·support_points(K)`, and
  `support_points` has unit 6-norm by construction) and confirmed it matches
  the identity stated in `docs/source/orbit_library.md` exactly, not just
  approximately.
- **`_circular_scales`'s energy-matching bisection** (lines 60-94): confirmed
  geometric-mean bisection is appropriate for the `[r·10⁻⁶, r·10⁶]` bracket;
  confirmed the `valid` flag correctly catches an out-of-bracket energy
  (exercised by the existing `test_kepler_scaling`'s final assertion) and a
  non-finite/non-positive `speed2`. Confirmed `jax.enable_x64()` genuinely
  scopes float64 (verified independently that a `with jax.enable_x64():`
  block's output keeps `float64` after the block exits, and that this
  matches the stated purpose of forcing accurate optimisation regardless of
  process-wide precision).
- **Reuse**: `_circular_scales`'s angular-mean circular velocity is a
  deliberately different quantity from `tnt/orbit_library/common.py`'s
  `_v_circ`/`_circular_period` (x-axis-only, used by the box/tube samplers
  for their own direction-specific launch conditions) — not something that
  could reuse the existing helper without changing its meaning.
- **`sp.ccp`**: `git diff main...049f6fd -- tnt/support_points.py` is empty;
  confirmed untouched.
- **Shapes and contract**: confirmed `(n_bundles, K+1, 6)` when enabled and
  `(n_bundles, 1, 6)` when disabled algebraically from the `generate_bundles`
  concatenation, and that `bundles[:, 0]` is always exactly the original
  centre (no tests needed beyond the existing `test_disabled`/
  `test_kepler_scaling`, which already assert this).
- **Documentation and figure**: `docs/source/orbit_library.md`'s new section
  and `docs/plot_dithering.py` both describe/plot exactly the implemented
  scheme (antipodal pairs, per-bundle scaling by `(r_c, v_c)`, pattern reused
  across bundles); the figure script imports `support_points` directly
  rather than recomputing geometry, so it can't drift from the implementation.
- **Optimistix convergence**: confirmed `optx.minimise`'s default
  `throw=True` means a non-converged BFGS run raises rather than silently
  returning a bad `solution.value`; confirmed (for `K` up to 200) that it
  does converge within `max_steps=2000` in practice.

| Check | Result |
| --- | --- |
| `pytest -q tests/unit_tests/test_dithering.py` | 9 passed |
| `pytest -q tests/unit_tests/test_configuration.py tests/unit_tests/test_default_config.py tests/unit_tests/test_model_iterator.py tests/integration_tests/test_configuration_session.py tests/unit_tests/test_dithering.py` | 146 passed |
| `pytest -q tests/integration_tests/ tests/unit_tests/test_potential.py tests/unit_tests/test_all_models.py tests/unit_tests/test_model_search_state.py` | 215 passed |
| `pytest -q tests/` (full suite) | 967 passed, 549.5s |
| `ruff check tnt/orbit_library/ tests/unit_tests/test_dithering.py docs/plot_dithering.py` | Passed |
| `git diff main...049f6fd -- tnt/support_points.py` | Empty (untouched) |
| `grep -rn AbstractOrbitDithering` (removed abstract class) | No remaining references |

No performance benchmarking was run, per the review request.

## Coverage and scope notes

- `mypy` is not installed in this environment (`uv run mypy` fails to spawn),
  so no static type check beyond `ruff` was possible.
- I did not independently re-derive the specific numerical value of
  `Φ(r·direction)`'s gradient away from the autodiff path already used by
  the code (`jax.value_and_grad` in `_circular_scales`); I trust JAX's
  autodiff here rather than finite-differencing it, consistent with how the
  rest of the orbit-library numerics already rely on it.
- JAX compatibility, memory use and avoidable computational cost: nothing
  flagged. `support_points` is cached per `K` (confirmed by `test_geometry`'s
  own cache-identity/cache-clear round trip); `_circular_scales` is
  `eqx.filter_jit`'d and batches the per-centre bisection via
  `jax.lax.map(..., batch_size=min(16, len(centres)))`, a reasonable default
  that avoids both a fully unbatched loop and an unbounded `vmap` over an
  arbitrarily large `centres`.
- Configuration validation and defaults: `enabled: false` by default in both
  `tnt/defaults/default_config.yaml` and
  `tests/integration_tests/configuration.yaml`, consistent with dithering
  being opt-in; `K: 12` and `epsilon: 0.01` are reasonable defaults given the
  `K >= 12` floor the code enforces everywhere (`_check_k`,
  `_validate_dithering`, and the `test_invalid_k` test).
- Unnecessary abstraction: none found. `OrbitDithering` replaces the removed
  `AbstractOrbitDithering`/`Cubic` scheme (confirmed no remaining references
  anywhere in `tnt/`) with a single concrete class matching the PR's single
  implemented scheme — appropriately sized for what exists today.

## Re-review: follow-up commit 10f3699

Date: 2026-12-15. Reviewed by Claude for Prash.

Commit `10f3699f5b263dba9eab670b592e3e07de4a46ab` ("Avoid float32 dithering
warnings and test configuration validation"), on top of `049f6fd`. Two
files, 42 lines: `tests/unit_tests/test_configuration.py` (+38, new tests)
and `tnt/orbit_library/dithering.py` (+5/-1, an explicit precision cast).
No production code outside `dithering.py` changed. No tests, docs or
production code were modified by this re-review; no commit, push or PR
was made.

### 1. Configuration validation — Finding 1 resolved

`test_read_rejects_invalid_dithering` (parametrized over a non-boolean
`enabled`, odd/too-small `K`, non-positive and infinite `epsilon`, and an
unknown field) closes the gap directly: it exercises `_validate_dithering`
through `Configuration().read()`, matching the sibling `orbit_sampler`
tests' style and coverage. `test_dithering_requires_epsilon_after_defaults_are_applied`
additionally confirms the missing-required-key path.

Independently confirmed the two other parts of this review item, beyond
what the new tests check directly:

- **Omitted settings inherit packaged defaults**: wrote a minimal user
  config with no `orbit_library_settings.dithering` key at all (not even
  an empty mapping) and read it through `Configuration().read()`. The
  resolved `orbit_library_settings.dithering` came back as exactly
  `{"enabled": False, "K": 12, "epsilon": 0.01}` — the full packaged
  default from `tnt/defaults/default_config.yaml`, with no missing-key
  error. The existing `test_dithering_requires_epsilon_after_defaults_are_applied`
  covers the partial-override case (`{K: 24}` → `{enabled: False, K: 24,
  epsilon: 0.01}`); this confirms the fully-omitted case too.
- **Disabling requires no additional settings**: a direct consequence of
  the above — since the packaged default is `enabled: false`, a user config
  that mentions `orbit_library_settings.orbit_sampler` but says nothing
  at all about `dithering` reads successfully with dithering disabled.
  No partial override (e.g. `dithering: {enabled: false}`) is needed.

All 8 new parametrized cases pass, plus the defaults test:
`pytest -q tests/unit_tests/test_configuration.py -k dithering` → 8 passed.

### 2. Numerical precision — Finding 2 resolved

The fix (`dithering.py:128-132`) is a minimal, targeted change:

```python
directions = support_points(self.K)
if not jax.config.x64_enabled:
    directions = directions.astype(scales.dtype)
offsets = self.epsilon * scales[:, None, :] * directions
```

Verified in two separate Python processes (one with
`configure_jax_precision(False)`, one with `configure_jax_precision(True)`,
consistent with the fact that `jax_enable_x64` can only be set once per
process — the same constraint `tnt/numerics.py` enforces and the existing
`test_read_applies_jax_precision_policy_in_isolated_process` already tests
around):

- **x64 disabled**: the old expression (`epsilon * scales * support_points(K)`,
  computed without the explicit cast) still fires the `UserWarning`
  (reproduced it standalone, outside the fixed code, for comparison); the
  new expression fires zero warnings. The two expressions' results are
  **bit-identical** (`jnp.all(old == new)` is `True`, max abs diff `0.0`) —
  the explicit cast happens at exactly the point where the implicit
  promotion was already truncating, so this is a warning fix, not a
  numerics change. `generate_bundles` end-to-end also produces zero
  warnings and float32 output, as expected.
- **x64 enabled**: `jax.config.x64_enabled` is `True`, so the `if not
  ...` guard skips the cast entirely — `directions` stays float64,
  multiplied against float64 `scales`, with zero warnings either way (old
  or new expression). Confirms the fix is inert in the default
  configuration, matching "without changing numerical results" even in
  the mode most TNT runs will actually use.
- **Cached `support_points` and BFGS stay float64 regardless of config**:
  checked `support_points(12).dtype` in both subprocesses — `float64` in
  both. The `with jax.enable_x64():` scoping inside `support_points`
  (`dithering.py:33`) is unaffected by this commit, as expected since it
  wasn't touched.
- **Float32 inputs under x64-enabled TNT**: constructed `centres` as an
  explicitly float32 array while `jax.config.x64_enabled` was `True` (the
  case the review asked to check — a caller handing in lower-precision
  data under TNT's higher-precision default). `jax.config.x64_enabled` is
  `True` here, so the cast is skipped; JAX's own float32/float64 type
  promotion (not this commit's code) upcasts the mixed multiply to
  float64 with zero warnings, and `bundles[:, 0]` still equals the
  original IC exactly (after upcasting). This path was already correct
  before `10f3699` and remains so — the new guard doesn't interact with it.

### 3. Regression and readiness

- **Unintended behavioural changes**: none found. The only semantic
  change is the elimination of the warning in the non-default
  `jax_enable_x64: false` configuration; confirmed bit-identical output
  otherwise (above).
- **Unnecessary complexity**: none. One `if`, reading a value
  (`jax.config.x64_enabled`) the rest of the codebase accesses via the
  equivalent `jax.config.jax_enable_x64` spelling elsewhere (e.g.
  `tnt/numerics.py`, `tnt/parameter_generator/prior_cache.py`) — confirmed
  both spellings read the identical underlying flag. Purely cosmetic;
  not worth changing.
- **Tests run**: `tests/unit_tests/test_dithering.py`,
  `tests/unit_tests/test_configuration.py`,
  `tests/unit_tests/test_default_config.py`,
  `tests/unit_tests/test_model_iterator.py`, and
  `tests/integration_tests/test_configuration_session.py` — 154 passed (up
  from 146 before this commit, the +8 being the new dithering validation
  cases). `ruff check tnt/orbit_library/dithering.py
  tests/unit_tests/test_configuration.py` passed. The full suite was run
  once already for `049f6fd` (967 passed) and was not rerun for this
  two-file follow-up, per instruction.
- **Readiness**: ready for a PR against `main`. Both findings from the
  original audit are resolved by code/tests rather than deferred; the
  K-dependent isotropy variation (original finding 3) is unchanged, as
  intended, and remains a documented, accepted non-issue.

Assisted by Claude.
