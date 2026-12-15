"""Tests for `tnt.orbit_library`."""

import jax

jax.config.update("jax_enable_x64", True)

import galax.potential as gp
import jax.numpy as jnp
import pytest
from unxt import Quantity, unitsystem

import tnt.orbit_library.xz_grid_from_boundary as xz_grid_from_boundary_module
from tnt.orbit_library import (
    StationaryGridOrbitSampler,
    XZGridFromBoundaryOrbitSampler,
    XZGridFromOriginOrbitSampler,
)
from tnt.orbit_library.common import (
    EquipotentialSearchError,
    _circular_period,
    _equipotential_radius,
    _potential_at,
    _v_circ,
    _xz_direction,
    _xz_orbit_ic,
)
from tnt.orbit_library.xz_grid_from_boundary import (
    _R_FLOOR_FACTOR,
    _inner_tube_boundary,
    _minimize_tube_width,
    _orbit_width_over_crossings,
    _outer_tube_boundary,
    _shell_integration_budgets,
)

UNITS = unitsystem("kpc", "Myr", "Msun", "rad")


def _nfw_potential() -> gp.AbstractPotential:
    return gp.NFWPotential(
        m=Quantity(1e11, "Msun"), r_s=Quantity(10.0, "kpc"), units=UNITS
    )


def _flattened_potential() -> gp.AbstractPotential:
    return gp.LMJ09LogarithmicPotential(
        v_c=Quantity(200.0, "km/s"),
        r_s=Quantity(5.0, "kpc"),
        q1=1.0,
        q2=0.8,
        q3=0.9,
        phi=Quantity(0.0, "rad"),
        units=UNITS,
    )


def _extremely_flattened_potential() -> gp.AbstractPotential:
    """`q3=1e-5`: along the z-axis, the true equipotential root collapses
    far below even `_equipotential_radius`'s now-per-shell bracket.
    """
    return gp.LMJ09LogarithmicPotential(
        v_c=Quantity(200.0, "km/s"),
        r_s=Quantity(1.0, "kpc"),
        q1=1.0,
        q2=1.0,
        q3=1e-5,
        phi=Quantity(0.0, "rad"),
        units=UNITS,
    )


def test_equipotential_radius_flags_a_direction_outside_its_bracket():
    potential = _extremely_flattened_potential()
    t0 = Quantity(0.0, "Myr")
    r_ref = jnp.asarray(1.0)
    energy = potential.potential(
        Quantity(jnp.array([1.0, 0.0, 0.0]), "kpc"), t0
    ).ustrip("kpc2/Myr2")

    _, valid_z = jax.jit(
        lambda: _equipotential_radius(
            potential, jnp.array([0.0, 0.0, 1.0]), energy, r_ref, t0
        )
    )()
    assert not bool(valid_z)

    _, valid_x = jax.jit(
        lambda: _equipotential_radius(
            potential, jnp.array([1.0, 0.0, 0.0]), energy, r_ref, t0
        )
    )()
    assert bool(valid_x)


def test_equipotential_radius_accepts_a_zero_energy_shell():
    """PR 80 follow-up audit finding 10: a shell whose reference energy is
    exactly zero is just an additive zero-point choice in the potential --
    it must not make a correctly bracketed, converged root look like a
    search failure merely because the old residual check divided by the
    (here zero) energy itself.

    Reproduces the audit's own setup exactly: a spherical
    `LMJ09LogarithmicPotential` (`q1=q2=q3=1`, `r_s=.6 kpc`,
    `v_c=200 km/s`) at `r=.8 kpc`, whose shell energy comes out to exactly
    `0.0 kpc2/Myr2`.
    """
    potential = gp.LMJ09LogarithmicPotential(
        v_c=Quantity(200.0, "km/s"),
        r_s=Quantity(0.6, "kpc"),
        q1=1.0,
        q2=1.0,
        q3=1.0,
        phi=Quantity(0.0, "rad"),
        units=UNITS,
    )
    t0 = Quantity(0.0, "Myr")
    r_ref = jnp.asarray(0.8)
    energy = potential.potential(
        Quantity(jnp.array([0.8, 0.0, 0.0]), "kpc"), t0
    ).ustrip("kpc2/Myr2")
    assert energy == 0.0

    r0, valid = _equipotential_radius(
        potential, jnp.array([1.0, 0.0, 0.0]), energy, r_ref, t0
    )
    assert bool(valid)
    assert jnp.isclose(r0, 0.8)


def test_generate_initial_conditions_raises_when_the_equipotential_search_fails():
    potential = _extremely_flattened_potential()
    sampler = StationaryGridOrbitSampler(
        rmin=Quantity(0.5, "kpc"), rmax=Quantity(2.0, "kpc"), nE=2, nI2=4, nI3=4
    )
    with pytest.raises(EquipotentialSearchError):
        sampler.generate_initial_conditions(potential)


def _sampler(nE: int = 3, nI2: int = 4, nI3: int = 4) -> StationaryGridOrbitSampler:
    return StationaryGridOrbitSampler(
        rmin=Quantity(0.5, "kpc"),
        rmax=Quantity(30.0, "kpc"),
        nE=nE,
        nI2=nI2,
        nI3=nI3,
    )


@pytest.mark.parametrize(
    "sampler_type", [StationaryGridOrbitSampler, XZGridFromOriginOrbitSampler]
)
@pytest.mark.parametrize("bad_rmin", [0.0, -1.0])
def test_sampler_construction_rejects_non_positive_rmin(sampler_type, bad_rmin: float):
    with pytest.raises(ValueError, match="rmin"):
        sampler_type(
            rmin=Quantity(bad_rmin, "kpc"),
            rmax=Quantity(30.0, "kpc"),
            nE=3,
            nI2=4,
            nI3=4,
        )


@pytest.mark.parametrize("bad_rmin", [0.0, -1.0])
def test_boundary_sampler_construction_rejects_non_positive_rmin(bad_rmin: float):
    with pytest.raises(ValueError, match="rmin"):
        XZGridFromBoundaryOrbitSampler(
            rmin=Quantity(bad_rmin, "kpc"),
            rmax=Quantity(30.0, "kpc"),
            nE=3,
            nI2=4,
            nI3=4,
        )


@pytest.mark.parametrize("nI2", [1, 2, 3])
def test_boundary_sampler_construction_rejects_too_few_theta_rows(nI2: int):
    with pytest.raises(ValueError, match="nI2"):
        XZGridFromBoundaryOrbitSampler(
            rmin=Quantity(0.5, "kpc"),
            rmax=Quantity(30.0, "kpc"),
            nE=3,
            nI2=nI2,
            nI3=4,
        )


def test_boundary_sampler_construction_accepts_the_minimum_theta_row_count():
    sampler = XZGridFromBoundaryOrbitSampler(
        rmin=Quantity(0.5, "kpc"),
        rmax=Quantity(30.0, "kpc"),
        nE=3,
        nI2=4,
        nI3=4,
    )
    assert sampler.nI2 == 4


@pytest.mark.parametrize(
    "sampler_type", [StationaryGridOrbitSampler, XZGridFromOriginOrbitSampler]
)
def test_other_samplers_are_not_subject_to_the_boundary_samplers_minimum_theta_rows(
    sampler_type,
):
    sampler = sampler_type(
        rmin=Quantity(0.5, "kpc"), rmax=Quantity(30.0, "kpc"), nE=3, nI2=1, nI3=4
    )
    assert sampler.nI2 == 1


def test_sampler_construction_rejects_rmin_at_or_above_rmax():
    with pytest.raises(ValueError, match="rmin"):
        StationaryGridOrbitSampler(
            rmin=Quantity(30.0, "kpc"),
            rmax=Quantity(30.0, "kpc"),
            nE=3,
            nI2=4,
            nI3=4,
        )


def test_sampler_construction_rejects_mismatched_unit_rmin_above_rmax():
    """An equivalent-unit rmin/rmax pair must compare correctly, not just by
    their raw declared numbers.
    """
    with pytest.raises(ValueError, match="rmin"):
        StationaryGridOrbitSampler(
            rmin=Quantity(30_001.0, "pc"),
            rmax=Quantity(30.0, "kpc"),
            nE=3,
            nI2=4,
            nI3=4,
        )


def test_n_bundles_is_the_full_energy_angle_grid():
    sampler = _sampler(nE=4, nI2=3, nI3=5)
    assert sampler.n_bundles() == 4 * 3 * 5


def test_box_orbits_start_from_rest():
    sampler = _sampler()
    ics = sampler.generate_initial_conditions(_nfw_potential())
    assert ics.positions.shape == ics.velocities.shape == (sampler.n_bundles(), 1, 3)
    assert bool(jnp.all(ics.velocities.ustrip("kpc/Myr")[:, 0] == 0.0))


def test_box_orbits_land_on_the_equipotential_sphere():
    """For a spherical potential, every bundle in a shell lands at the same radius."""
    sampler = _sampler(nE=4, nI2=3, nI3=3)
    ics = sampler.generate_initial_conditions(_nfw_potential())
    r = jnp.linalg.norm(ics.positions.ustrip("kpc")[:, 0], axis=-1)
    shells = r.reshape(sampler.nE, sampler.nI2 * sampler.nI3)
    for shell in shells:
        assert float(jnp.max(shell) - jnp.min(shell)) < 1e-8


def test_box_orbits_land_on_the_equipotential_surface_when_flattened():
    """For a flattened potential, the radius varies with direction, but every
    bundle in a shell sits on the same potential value.
    """
    sampler = _sampler(nE=3, nI2=4, nI3=4)
    potential = _flattened_potential()
    ics = sampler.generate_initial_conditions(potential)
    position = ics.positions.ustrip("kpc")[:, 0]
    r = jnp.linalg.norm(position, axis=-1)
    r_shells = r.reshape(sampler.nE, sampler.nI2 * sampler.nI3)
    for shell in r_shells:
        assert float(jnp.max(shell) - jnp.min(shell)) > 1e-3

    t0 = Quantity(0.0, "Myr")
    value = potential.potential(Quantity(position, "kpc"), t0).ustrip("kpc2/Myr2")
    phi_shells = value.reshape(sampler.nE, sampler.nI2 * sampler.nI3)
    for shell in phi_shells:
        assert float(jnp.max(shell) - jnp.min(shell)) < 1e-9


def test_angular_grid_is_open_and_bin_centred():
    """theta/phi never land exactly on 0 or pi/2 -- both degenerate."""
    sampler = _sampler(nE=1, nI2=4, nI3=4)
    ics = sampler.generate_initial_conditions(_nfw_potential())
    position = ics.positions.ustrip("kpc")[:, 0]
    r = jnp.linalg.norm(position, axis=-1)
    theta = jnp.arccos(position[:, 2] / r)
    phi = jnp.arctan2(position[:, 1], position[:, 0])
    half_pi = jnp.pi / 2
    assert bool(jnp.all((theta > 0) & (theta < half_pi)))
    assert bool(jnp.all((phi > 0) & (phi < half_pi)))


def test_rmin_rmax_bound_the_energy_grid_radii():
    sampler = _sampler(nE=5, nI2=2, nI3=2)
    ics = sampler.generate_initial_conditions(_nfw_potential())
    r = jnp.linalg.norm(ics.positions.ustrip("kpc")[:, 0], axis=-1)
    assert float(r.min()) == pytest.approx(0.5, rel=1e-6)
    assert float(r.max()) == pytest.approx(30.0, rel=1e-6)


def _xz_sampler(
    nE: int = 3, nI2: int = 4, nI3: int = 5
) -> XZGridFromOriginOrbitSampler:
    return XZGridFromOriginOrbitSampler(
        rmin=Quantity(0.5, "kpc"),
        rmax=Quantity(30.0, "kpc"),
        nE=nE,
        nI2=nI2,
        nI3=nI3,
    )


def test_xz_n_bundles_is_the_full_energy_angle_radius_grid():
    sampler = _xz_sampler(nE=4, nI2=3, nI3=5)
    assert sampler.n_bundles() == 4 * 3 * 5


def test_xz_orbits_are_confined_to_the_xz_plane_with_only_positive_vy():
    sampler = _xz_sampler()
    ics = sampler.generate_initial_conditions(_flattened_potential())
    assert ics.positions.shape == ics.velocities.shape == (sampler.n_bundles(), 1, 3)
    position = ics.positions.ustrip("kpc")[:, 0]
    velocity = ics.velocities.ustrip("kpc/Myr")[:, 0]
    assert bool(jnp.all(position[:, 1] == 0.0))
    assert bool(jnp.all(velocity[:, 0] == 0.0))
    assert bool(jnp.all(velocity[:, 2] == 0.0))
    assert bool(jnp.all(velocity[:, 1] >= 0.0))


def test_xz_orbits_conserve_energy_per_shell():
    sampler = _xz_sampler(nE=3, nI2=4, nI3=5)
    potential = _flattened_potential()
    ics = sampler.generate_initial_conditions(potential)
    position = ics.positions.ustrip("kpc")[:, 0]
    velocity = ics.velocities.ustrip("kpc/Myr")[:, 0]
    t0 = Quantity(0.0, "Myr")
    value = potential.potential(Quantity(position, "kpc"), t0).ustrip("kpc2/Myr2")
    total_energy = value + 0.5 * velocity[:, 1] ** 2
    shells = total_energy.reshape(sampler.nE, sampler.nI2 * sampler.nI3)
    for shell in shells:
        assert float(jnp.max(shell) - jnp.min(shell)) < 1e-9


def test_xz_radii_are_strictly_increasing_and_never_reach_the_equipotential():
    sampler = _xz_sampler(nE=2, nI2=2, nI3=6)
    potential = _flattened_potential()
    ics = sampler.generate_initial_conditions(potential)
    r = jnp.linalg.norm(ics.positions.ustrip("kpc")[:, 0], axis=-1)
    v_y = ics.velocities.ustrip("kpc/Myr")[:, 0, 1]
    r_grid = r.reshape(sampler.nE, sampler.nI2, sampler.nI3)
    for e_i in range(sampler.nE):
        for th_i in range(sampler.nI2):
            radii = r_grid[e_i, th_i]
            assert bool(jnp.all(jnp.diff(radii) > 0))
            assert float(radii[0]) > 0.0
    # v_y = 0 exactly at the equipotential -- the radial grid should never
    # land there (the "nearly closed" fractional spacing's whole point).
    assert bool(jnp.all(v_y > 0.0))


def test_xz_theta_grid_is_open_and_bin_centred():
    sampler = _xz_sampler(nE=1, nI2=5, nI3=1)
    ics = sampler.generate_initial_conditions(_flattened_potential())
    position = ics.positions.ustrip("kpc")[:, 0]
    theta = jnp.arctan2(position[:, 0], position[:, 2])
    half_pi = jnp.pi / 2
    assert bool(jnp.all((theta > 0) & (theta < half_pi)))


def _triaxial_hernquist(q1: float = 0.8, q2: float = 0.6) -> gp.AbstractPotential:
    """A genuinely triaxial test potential, away from axisymmetric degeneracy."""
    return gp.TriaxialHernquistPotential(
        m_tot=Quantity(1e11, "Msun"),
        r_s=Quantity(2.0, "kpc"),
        q1=q1,
        q2=q2,
        units="galactic",
    )


def _boundary_sampler(
    nE: int = 2, nI2: int = 4, nI3: int = 3
) -> XZGridFromBoundaryOrbitSampler:
    return XZGridFromBoundaryOrbitSampler(
        rmin=Quantity(0.1, "kpc"),
        rmax=Quantity(10.0, "kpc"),
        nE=nE,
        nI2=nI2,
        nI3=nI3,
    )


def test_xz_boundary_n_bundles_is_the_full_energy_angle_radius_grid():
    sampler = _boundary_sampler(nE=2, nI2=4, nI3=5)
    assert sampler.n_bundles() == 2 * 4 * 5


def test_xz_boundary_orbits_are_confined_to_the_xz_plane_with_only_positive_vy():
    sampler = _boundary_sampler()
    ics = sampler.generate_initial_conditions(_triaxial_hernquist())
    assert ics.positions.shape == ics.velocities.shape == (sampler.n_bundles(), 1, 3)
    position = ics.positions.ustrip("kpc")[:, 0]
    velocity = ics.velocities.ustrip("kpc/Myr")[:, 0]
    assert bool(jnp.all(position[:, 1] == 0.0))
    assert bool(jnp.all(velocity[:, 0] == 0.0))
    assert bool(jnp.all(velocity[:, 2] == 0.0))
    assert bool(jnp.all(velocity[:, 1] >= 0.0))


def test_xz_boundary_orbits_conserve_energy_per_shell():
    sampler = _boundary_sampler()
    potential = _triaxial_hernquist()
    ics = sampler.generate_initial_conditions(potential)
    position = ics.positions.ustrip("kpc")[:, 0]
    velocity = ics.velocities.ustrip("kpc/Myr")[:, 0]
    t0 = Quantity(0.0, "Myr")
    value = potential.potential(Quantity(position, "kpc"), t0).ustrip("kpc2/Myr2")
    total_energy = value + 0.5 * velocity[:, 1] ** 2
    shells = total_energy.reshape(sampler.nE, sampler.nI2 * sampler.nI3)
    for shell in shells:
        assert float(jnp.max(shell) - jnp.min(shell)) < 1e-6


def test_xz_boundary_delegates_to_xz_grid_from_origin_once_a_shell_is_irregular():
    # A strongly triaxial, near-prolate potential is where DYNAMITE's own
    # clean four-region picture tends to break down -- a real shell here is
    # expected to come back irregular, exercising the delegation path.
    potential = _triaxial_hernquist(q1=0.65, q2=0.60)
    sampler = _boundary_sampler(nE=3, nI2=4, nI3=3)
    origin_sampler = XZGridFromOriginOrbitSampler(
        rmin=sampler.rmin,
        rmax=sampler.rmax,
        nE=sampler.nE,
        nI2=sampler.nI2,
        nI3=sampler.nI3,
    )
    ics = sampler.generate_initial_conditions(potential)
    origin_ics = origin_sampler.generate_initial_conditions(potential)

    n_per_shell = sampler.nI2 * sampler.nI3
    matches_origin = []
    for i in range(sampler.nE):
        shell = slice(i * n_per_shell, (i + 1) * n_per_shell)
        matches_origin.append(
            bool(
                jnp.allclose(
                    ics.positions.ustrip("kpc")[shell],
                    origin_ics.positions.ustrip("kpc")[shell],
                )
            )
            and bool(
                jnp.allclose(
                    ics.velocities.ustrip("kpc/Myr")[shell],
                    origin_ics.velocities.ustrip("kpc/Myr")[shell],
                )
            )
        )
    # At least one shell delegates; once one does, every shell inward of it
    # (lower index -- shells are stored innermost-first) delegates too.
    assert any(matches_origin)
    last_delegated = len(matches_origin) - 1 - matches_origin[::-1].index(True)
    assert all(matches_origin[: last_delegated + 1])
    assert not any(matches_origin[last_delegated + 1 :])


def _regular_shell_boundary(
    nE: int = 3, nI2: int = 4, nI3: int = 4, shell_idx: int = 1
):
    """Run `_inner_tube_boundary`/`_outer_tube_boundary` directly, for a
    shell confirmed regular (neither delegates), on the module's own
    standard `(q1=0.8, q2=0.6)` triaxial fixture -- independent of the
    already-covered irregular/delegation path above.

    Defaults to the middle shell of a 3-shell grid, not the outermost: the
    outermost shell's own theta scan (`_outer_tube_boundary`'s own search
    for where long-axis tubes first appear) finds no onset at all for this
    fixture, so its own `boundmid` trivially equals the equipotential
    everywhere -- a real DYNAMITE result (see PR 80 follow-up audit finding
    9's own commit), just not one that exercises an actual interior search.
    The middle shell does find an onset and so is the one used to check
    that an actual search produces a genuine interior transition.
    """
    potential = _triaxial_hernquist()
    t0 = Quantity(0.0, "Myr")
    rmin_val, rmax_val = 0.5, 30.0
    r_floor = rmin_val * _R_FLOOR_FACTOR
    r_grid = 10.0 ** jnp.linspace(jnp.log10(rmin_val), jnp.log10(rmax_val), nE)
    r_x_axis = r_grid[shell_idx]
    energy = potential.potential(
        Quantity(jnp.array([r_x_axis, 0.0, 0.0]), "kpc"), t0
    ).ustrip("kpc2/Myr2")
    theta_grid = (jnp.arange(nI2) + 0.5) * (jnp.pi / 2) / nI2

    r_outer_grid, valid_outer = jax.vmap(
        lambda th: _equipotential_radius(
            potential, _xz_direction(th), energy, r_x_axis, t0
        )
    )(theta_grid)
    assert bool(jnp.all(valid_outer))

    rough_r = 0.5 * r_x_axis
    inner_t_ceiling, inner_classify_time = _shell_integration_budgets(
        potential, rough_r, t0
    )
    boundin_grid, irregular_inner, inner_search_valid = _inner_tube_boundary(
        potential,
        energy,
        theta_grid,
        r_floor,
        r_outer_grid,
        inner_t_ceiling,
        inner_classify_time,
        t0,
    )
    assert not bool(irregular_inner)
    assert bool(inner_search_valid)

    refined_r = boundin_grid[-1]
    outer_t_ceiling, outer_classify_time = _shell_integration_budgets(
        potential, refined_r, t0
    )
    boundmid_grid, notubes, outer_search_valid = _outer_tube_boundary(
        potential,
        energy,
        theta_grid,
        boundin_grid,
        r_outer_grid,
        r_floor,
        outer_t_ceiling,
        outer_classify_time,
        nI3,
        t0,
    )
    assert not bool(notubes)
    assert bool(outer_search_valid)

    return (
        potential,
        t0,
        energy,
        theta_grid,
        r_outer_grid,
        boundin_grid,
        boundmid_grid,
        inner_t_ceiling,
    )


def test_boundary_search_boundin_is_a_local_width_minimum_in_a_regular_shell():
    """Independent of DYNAMITE: `boundin` must itself locally minimize its
    own thin-orbit width objective, not merely be *some* value the search
    produced without crashing. Exercises a *regular* shell's real search
    directly (`_inner_tube_boundary`) -- the irregular/delegation path
    above doesn't run this code at all.
    """
    potential, t0, energy, theta_grid, _, boundin_grid, _, t_ceiling = (
        _regular_shell_boundary()
    )
    for theta, r0 in zip(theta_grid, boundin_grid, strict=True):
        ic0 = _xz_orbit_ic(potential, energy, theta, r0, t0)
        width0 = float(_orbit_width_over_crossings(potential, ic0, "y", t_ceiling, t0))
        for frac in (0.95, 0.97, 1.03, 1.05):
            ic = _xz_orbit_ic(potential, energy, theta, r0 * frac, t0)
            width = float(
                _orbit_width_over_crossings(potential, ic, "y", t_ceiling, t0)
            )
            assert width0 < width


def test_orbit_width_over_crossings_flags_step_attempt_exhaustion_as_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR 80 follow-up audit finding 7: exhausting the step-attempt budget
    without ever reaching the crossing target or the time ceiling must be
    reported as a failure (`inf`), not a finite width built from whatever
    partial crossings happened before the budget ran out.

    Reproduces the audit's own setup directly: a circular orbit at 1 kpc in
    an NFW potential (`m=1e11 Msun`, `r_s=10 kpc`), attempt budget reduced
    to 50 (the production budget, 200_000, is high enough that a converging
    search reaches its target or ceiling long before exhausting it -- this
    is a controlled reproduction of the failure path, not a claim that
    ordinary fixtures exhaust the real budget).
    """
    monkeypatch.setattr(
        xz_grid_from_boundary_module, "_TUBE_SEARCH_MAX_STEP_ATTEMPTS", 50
    )
    potential = _nfw_potential()
    t0 = Quantity(0.0, "Myr")
    r = jnp.asarray(1.0)
    theta = jnp.asarray(jnp.pi / 2)  # _xz_direction(pi/2) == x-axis
    v_circ = _v_circ(potential, r, t0)
    energy = (
        _potential_at(potential, r * jnp.array([1.0, 0.0, 0.0]), t0) + 0.5 * v_circ**2
    )
    ic = _xz_orbit_ic(potential, energy, theta, r, t0)
    t_ceiling = 1000.0 * _circular_period(potential, r, t0)

    width = _orbit_width_over_crossings(potential, ic, "y", t_ceiling, t0)

    assert bool(jnp.isinf(width))


def test_minimize_tube_width_flags_an_all_infinite_objective_as_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR 80 follow-up audit finding 8: when every trial the golden-section
    search actually keeps comes back `inf` (`_orbit_width_over_crossings`
    found no usable width anywhere in the bracket), the search result must
    not be reported as a located boundary radius.

    Reproduces the audit's own setup: replace the width objective with a
    constant `inf` and run the minimizer over an arbitrary bracket -- before
    the fix this silently returned a finite radius (the bracket's own
    golden-section bookkeeping, clipped into range) with no way for a
    caller to tell it apart from a real result.
    """
    monkeypatch.setattr(
        xz_grid_from_boundary_module,
        "_orbit_width_over_crossings",
        lambda *args, **kwargs: jnp.inf,
    )
    potential = _nfw_potential()
    t0 = Quantity(0.0, "Myr")
    energy = jnp.asarray(-1.0)
    theta = jnp.asarray(jnp.pi / 4)

    best, valid = _minimize_tube_width(
        potential,
        energy,
        theta,
        "x",
        jnp.asarray(0.2),
        jnp.asarray(0.8),
        jnp.asarray(100.0),
        t0,
    )

    assert jnp.isfinite(best)
    assert not bool(valid)


def test_boundary_search_boundmid_is_strictly_bracketed_in_a_regular_shell():
    """`boundmid` is the short-/long-axis-tube transition radius, not a
    smooth objective's minimum -- perturbing it isn't a reliable accuracy
    check (real orbit-family transitions are noisy close up). What must
    hold regardless: every row sits strictly outside `boundin` and no
    further out than the equipotential, and the search found a genuine
    interior transition for at least one row rather than trivially
    reporting the equipotential everywhere.
    """
    _, _, _, _, r_outer_grid, boundin_grid, boundmid_grid, _ = _regular_shell_boundary()
    assert bool(jnp.all(boundin_grid < boundmid_grid))
    assert bool(jnp.all(boundmid_grid <= r_outer_grid))
    assert bool(jnp.any(boundmid_grid < r_outer_grid))


def test_boundary_search_boundmid_is_the_equipotential_when_no_onset_is_found():
    """PR 80 follow-up audit finding 9: when `_outer_tube_boundary`'s own
    theta scan never finds a long-axis-tube onset, DYNAMITE searches
    nothing at all (`orbitstart_f.f90:462`'s `i > 1` guard fails for the
    translated seed), so every row's `boundmid` must trivially equal its
    own equipotential -- not the pre-fix port's fallback of treating the
    top row as the seed and searching the whole remaining grid regardless.

    The module's own standard triaxial fixture's outermost shell exercises
    exactly this case (confirmed directly: its theta scan finds no x-tube
    at any row), making it a real regression case rather than a contrived
    one.
    """
    _, _, _, _, r_outer_grid, boundin_grid, boundmid_grid, _ = _regular_shell_boundary(
        nE=3, shell_idx=2
    )
    assert bool(jnp.all(boundin_grid < boundmid_grid))
    assert bool(jnp.all(boundmid_grid == r_outer_grid))
