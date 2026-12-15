"""Exercise the real nested Gaussian-plus-central-mass force path."""

import jax

jax.config.update("jax_enable_x64", True)

import galax.potential as gp
import jax.numpy as jnp
import numpy as np
from unxt import Quantity

from tnt.orbit_library import (
    OrbitIntegrationSettings,
    evaluate_energy_drift,
    integrate_orbit,
)


def test_nested_mge_like_potential_integrates_into_normalized_radial_fractions():
    gaussians = gp.CompositePotential(
        {
            "0": gp.TriaxialGaussianPotential(
                m_tot=Quantity(1e10, "Msun"),
                r_s=Quantity(1.0, "kpc"),
                q1=0.8,
                q2=0.6,
                units="galactic",
            ),
            "1": gp.TriaxialGaussianPotential(
                m_tot=Quantity(2e10, "Msun"),
                r_s=Quantity(3.0, "kpc"),
                q1=0.9,
                q2=0.7,
                units="galactic",
            ),
        },
        units="galactic",
    )
    potential = gp.CompositePotential(
        {
            "stars": gaussians,
            "central_mass": gp.PlummerPotential(
                m_tot=Quantity(1e7, "Msun"), r_s=Quantity(0.01, "kpc"), units="galactic"
            ),
        },
        units="galactic",
    )
    trajectory = integrate_orbit(
        potential,
        Quantity([1.0, 0.2, 0.1], "kpc"),
        Quantity([0.0, 0.1, 0.0], "kpc/Myr"),
        Quantity(10.0, "Myr"),
        OrbitIntegrationSettings(
            orbital_periods=1, n_stored_timesteps=128, tolerance=1e-9
        ),
    )
    assert bool(trajectory.diagnostics.successful)
    assert float(evaluate_energy_drift(potential, trajectory).max()) < 1e-6
    radii = jnp.linalg.norm(trajectory.positions.ustrip("kpc"), axis=-1)
    fractions, _ = jnp.histogram(
        radii, jnp.array([0.0, 0.5, 1.0, 2.0, jnp.inf]), weights=trajectory.time_weights
    )
    np.testing.assert_allclose(fractions.sum(), 1.0)
