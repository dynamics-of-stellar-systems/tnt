"""Geometry and physical units of sampler-independent orbit bundles."""

from unittest.mock import Mock

import galax.potential as gp
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from unxt import Quantity, unitsystem

from tnt.orbit_library import OrbitDithering, build_orbit_dithering, generate_ics
from tnt.orbit_library.dithering import support_points

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("k", [12, 24])
def test_geometry(k):
    points = support_points(k)
    assert support_points(k) is points
    x = np.asarray(points)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1)
    np.testing.assert_array_equal(x[: k // 2], -x[k // 2 :])
    np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(x.T @ x / k, np.eye(6) / 6, atol=1e-5)
    assert np.max(x @ x.T - np.eye(k)) < np.cos(np.deg2rad(70))
    support_points.cache_clear()
    np.testing.assert_allclose(support_points(k), x, atol=1e-12)


@pytest.mark.parametrize("k", [10, 13, True, 12.0])
def test_invalid_k(k):
    with pytest.raises((TypeError, ValueError), match="dithering.K"):
        OrbitDithering(True, k, 0.01)


def test_kepler_scaling():
    units = unitsystem("kpc", "Myr", "Msun", "rad")
    field = gp.KeplerPotential(m_tot=Quantity(1e11, "Msun"), units=units)
    gm = field.constants["G"].ustrip("kpc3 / (Msun Myr2)") * 1e11
    # Stationary apocentre at 2a and circular launch at a.
    centres = jnp.array([[2.0, 0, 0, 0, 0, 0], [0, 4.0, 0, np.sqrt(gm / 4), 0, 0]])
    sampler, potential = Mock(), Mock()
    sampler.generate_ics.return_value = centres
    potential.to_galax.return_value = field
    scheme = build_orbit_dithering(
        {"dithering": {"enabled": True, "K": 12, "epsilon": 0.02}}
    )
    bundles = generate_ics(potential, units, sampler, dithering=scheme)
    assert bundles.shape == (2, 13, 6)
    np.testing.assert_array_equal(bundles[:, 0], centres)
    for i, a in enumerate([1.0, 4.0]):
        scale = np.array([a] * 3 + [np.sqrt(gm / a)] * 3)
        np.testing.assert_allclose(
            (bundles[i, 1:] - centres[i]) / (0.02 * scale),
            support_points(12),
            atol=1e-10,
        )
    with pytest.raises(ValueError, match="circular orbit"):
        scheme.generate_bundles(field, centres.at[0, 3].set(10.0))


def test_disabled():
    centres = jnp.arange(12.0).reshape(2, 6)
    sampler = Mock()
    sampler.generate_ics.return_value = centres
    scheme = OrbitDithering(False, 12, 0.01)
    assert scheme.n_orbits_per_bundle() == 1
    for bundles in (
        generate_ics(Mock(), None, sampler, dithering=scheme),
        generate_ics(Mock(), None, sampler),
        scheme.generate_bundles(None, centres),
    ):
        assert bundles.shape == (2, 1, 6)
        np.testing.assert_array_equal(bundles[:, 0], centres)


def test_flattened_field_uses_angular_mean():
    q = 0.8
    field = gp.LMJ09LogarithmicPotential(
        v_c=Quantity(1.0, "kpc/Myr"),
        r_s=Quantity(1.0, "kpc"),
        q1=1.0,
        q2=1.0,
        q3=q,
        phi=Quantity(0.0, "rad"),
        units=unitsystem("kpc", "Myr", "Msun", "rad"),
    )
    # Independent 1D angular integral at r=2 in an axisymmetric field.
    mu, weights = np.polynomial.legendre.leggauss(64)
    r2 = 4 * (1 + mu**2 * (q**-2 - 1))
    vc2 = weights @ (r2 / (1 + r2)) / 2
    energy = weights @ np.log1p(r2) / 4 + vc2 / 2
    z = q * np.sqrt(np.expm1(2 * energy))
    centres = jnp.array([[0.0, 0.0, z, 0.0, 0.0, 0.0]])
    bundles = OrbitDithering(True, 12, 0.01).generate_bundles(field, centres)
    scales = np.array([2.0] * 3 + [np.sqrt(vc2)] * 3)
    np.testing.assert_allclose(
        (bundles[0, 1:] - centres[0]) / (0.01 * scales), support_points(12), atol=1e-8
    )
