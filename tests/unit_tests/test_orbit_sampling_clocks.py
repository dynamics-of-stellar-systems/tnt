"""Reference clocks are shared metadata, not individual launch-radius periods."""

import jax

jax.config.update("jax_enable_x64", True)

import galax.potential as gp
import jax.numpy as jnp
import numpy as np
import pytest
from unxt import Quantity

from tnt.orbit_library import (
    AbstractOrbitSampler,
    CubicOrbitDithering,
    EnergyShellOrbitSampler,
    StationaryGridOrbitSampler,
    XZGridFromBoundaryOrbitSampler,
    XZGridFromOriginOrbitSampler,
    build_orbit_dithering,
    build_orbit_sampler,
)


def test_non_grid_sampler_needs_no_shell_configuration():
    class SingleLaunch(AbstractOrbitSampler):
        def n_bundles(self):
            return 1

    assert SingleLaunch().n_bundles() == 1


@pytest.mark.parametrize("dimension", ["nE", "nI2", "nI3"])
def test_shell_dimensions_must_be_positive(dimension):
    shape = {"nE": 2, "nI2": 3, "nI3": 4}
    shape[dimension] = 0
    with pytest.raises(ValueError, match=dimension):
        StationaryGridOrbitSampler(
            rmin=Quantity(1.0, "kpc"), rmax=Quantity(5.0, "kpc"), **shape
        )


@pytest.mark.parametrize(
    "kind", [StationaryGridOrbitSampler, XZGridFromOriginOrbitSampler]
)
def test_shell_periods_are_independent_of_launch_radius(kind):
    sampler = kind(
        rmin=Quantity(1000.0, "pc"), rmax=Quantity(4.0, "kpc"), nE=3, nI2=2, nI3=3
    )
    potential = gp.KeplerPotential(m_tot=Quantity(1e10, "Msun"), units="galactic")
    starts = sampler.generate_initial_conditions(potential)
    # Kepler periods scale as r**1.5 on shells of radius 1, 2 and 4 kpc.
    gm = (potential.constants["G"] * Quantity(1e10, "Msun")).ustrip("kpc3/Myr2")
    expected = 2 * np.pi * np.sqrt(np.array([1.0, 2.0, 4.0]) ** 3 / gm)
    np.testing.assert_allclose(
        starts.reference_periods.ustrip("Myr")[:, 0], np.repeat(expected, 6), rtol=1e-10
    )
    np.testing.assert_array_equal(starts.bundle_ids, np.arange(18))
    assert starts.positions.shape == (18, 1, 3)
    if kind is StationaryGridOrbitSampler:
        assert bool(jnp.all(starts.velocities.ustrip("km/s") == 0))


def test_all_samplers_share_the_x_axis_period_in_a_triaxial_potential():
    potential = gp.TriaxialHernquistPotential(
        m_tot=Quantity(1e11, "Msun"),
        r_s=Quantity(2.0, "kpc"),
        q1=0.8,
        q2=0.6,
        units="galactic",
    )
    radii = np.geomspace(np.sqrt(15), 30.0, 3)
    t0 = Quantity(0.0, "Myr")
    periods, energies = [], []
    for radius in radii:
        point = Quantity(jnp.array([radius, 0.0, 0.0]), "kpc")
        acceleration = potential.acceleration(point, t0).ustrip("kpc/Myr2")[0]
        periods.append(2 * np.pi * np.sqrt(radius / abs(float(acceleration))))
        energies.append(potential.potential(point, t0).ustrip("kpc2/Myr2"))
    for kind in (
        StationaryGridOrbitSampler,
        XZGridFromOriginOrbitSampler,
        XZGridFromBoundaryOrbitSampler,
    ):
        sampler = kind(
            rmin=Quantity(radii[0], "kpc"),
            rmax=Quantity(30.0, "kpc"),
            nE=3,
            nI2=4,
            nI3=3,
        )
        assert isinstance(sampler, EnergyShellOrbitSampler)
        starts = sampler.generate_initial_conditions(potential)
        per_shell = sampler.nI2 * sampler.nI3
        np.testing.assert_allclose(
            starts.reference_periods.ustrip("Myr")[:, 0],
            np.repeat(periods, per_shell),
            rtol=1e-9,
        )
        phi = potential.potential(starts.positions[:, 0], t0).ustrip("kpc2/Myr2")
        velocity = starts.velocities.ustrip("kpc/Myr")[:, 0]
        launch_energy = phi + 0.5 * jnp.sum(velocity**2, axis=-1)
        np.testing.assert_allclose(
            launch_energy,
            np.repeat(energies, per_shell),
            rtol=1e-9,
            err_msg=kind.__name__,
        )


def test_sampler_builders_consume_the_existing_configuration_schema():
    settings = {
        "orbit_sampler": {
            "type": "StationaryGrid",
            "nE": 2,
            "nI2": 2,
            "nI3": 3,
            "rmin": {"value": 1.0, "unit": "kpc"},
            "rmax": {"value": 5.0, "unit": "kpc"},
        },
        "dithering": {"type": "Cubic", "n_dither": 1},
    }
    assert build_orbit_sampler(settings).n_bundles() == 12
    assert build_orbit_dithering(settings).n_orbits_per_bundle() == 1
    settings["dithering"]["n_dither"] = 2
    with pytest.raises(NotImplementedError, match="n_dither=1"):
        build_orbit_dithering(settings)
    with pytest.raises(ValueError, match="positive"):
        CubicOrbitDithering(n_dither=0)
    with pytest.raises(TypeError, match="integer"):
        CubicOrbitDithering(n_dither=True)
