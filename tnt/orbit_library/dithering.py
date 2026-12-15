"""Sampler-independent perturbations in intrinsic phase space."""

from collections.abc import Mapping
from functools import cache
from typing import Any

import equinox as eqx
import galax.potential as gp
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from unxt import Quantity

from tnt.orbit_library.common import _potential_at
from tnt.validation import _integer


def _check_k(K: int) -> None:
    if _integer(K, "dithering.K") < 12 or K % 2:
        raise ValueError("dithering.K must be an even integer >= 12.")


def _antipodes(raw: jax.Array) -> jax.Array:
    half = raw / jnp.linalg.norm(raw, axis=1, keepdims=True)
    return jnp.concatenate((half, -half))


@cache
def support_points(K: int) -> jax.Array:
    """Optimise once per K, in double precision even for float32 launches."""
    _check_k(K)
    with jax.enable_x64():
        initial = jnp.asarray(np.random.default_rng(42).normal(size=(K // 2, 6)))
        i, j = np.triu_indices(K, k=1)

        def objective(raw, args):
            points = _antipodes(raw)
            return -jnp.linalg.norm(points[i] - points[j], axis=1).sum()

        solution = optx.minimise(
            objective, optx.BFGS(rtol=1e-10, atol=1e-10), initial, max_steps=2000
        )
        return _antipodes(solution.value)


def _angular_rule():
    """Product quadrature for the solid-angle mean, integrating in cos(theta)."""
    z, weights = np.polynomial.legendre.leggauss(12)
    phi = np.arange(24) * (2 * np.pi / 24)
    z, phi = np.meshgrid(z, phi)
    rho = np.sqrt(1 - z**2)
    directions = np.stack((rho * np.cos(phi), rho * np.sin(phi), z), axis=-1)
    return directions.reshape(-1, 3), np.tile(weights, 24) / 48


_DIRECTIONS, _WEIGHTS = _angular_rule()


@eqx.filter_jit
def _circular_scales(potential: gp.AbstractPotential, centres: jax.Array):
    """Match true launch energy to circular energy in the angular mean field."""
    t0 = Quantity(0.0, potential.units["time"])

    def phi(position):
        return _potential_at(potential, position, t0)

    def spherical(radius):
        return jnp.dot(jax.vmap(phi)(radius * _DIRECTIONS), _WEIGHTS)

    def circular(radius):
        value, slope = jax.value_and_grad(spherical)(radius)
        speed2 = radius * slope
        return value + 0.5 * speed2, speed2

    def solve(ic):
        energy = phi(ic[:3]) + 0.5 * jnp.dot(ic[3:], ic[3:])
        radius = jnp.linalg.norm(ic[:3])
        radius = jnp.where(radius > 0, radius, 1.0)
        lower, upper = radius * 1e-6, radius * 1e6
        valid = (circular(lower)[0] <= energy) & (energy <= circular(upper)[0])

        def bisect(_, bounds):
            lo, hi = bounds
            mid = jnp.sqrt(lo * hi)
            below = circular(mid)[0] < energy
            return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

        lower, upper = jax.lax.fori_loop(0, 48, bisect, (lower, upper))
        r = (lower + upper) / 2
        _, speed2 = circular(r)
        return r, jnp.sqrt(speed2), valid & jnp.isfinite(speed2) & (speed2 > 0)

    return jax.lax.map(solve, centres, batch_size=min(16, len(centres)))


class OrbitDithering(eqx.Module):
    """Antipodal offsets scaled by the circular orbit at each centre's energy."""

    enabled: bool
    K: int
    epsilon: float

    def __check_init__(self):
        from tnt.configuration.validation import _validate_dithering

        _validate_dithering(
            {"enabled": self.enabled, "K": self.K, "epsilon": self.epsilon},
            "orbit_library_settings.dithering",
        )

    def n_orbits_per_bundle(self) -> int:
        return self.K + 1 if self.enabled else 1

    def generate_bundles(
        self, potential: gp.AbstractPotential, centres: jax.Array
    ) -> jax.Array:
        """Return (n, members, 6) in potential units, centre at member zero."""
        if centres.ndim != 2 or centres.shape[1] != 6 or not len(centres):
            raise ValueError("Expected centres with shape (n, 6).")
        originals = centres[:, None, :]
        if not self.enabled:
            return originals
        radii, speeds, valid = _circular_scales(potential, centres)
        if not bool(jnp.all(valid)):
            raise ValueError(
                "Could not bracket a physical circular orbit for every IC."
            )
        scales = jnp.repeat(jnp.stack((radii, speeds), axis=-1), 3, axis=-1)
        directions = support_points(self.K)
        if not jax.config.x64_enabled:
            directions = directions.astype(scales.dtype)
        offsets = self.epsilon * scales[:, None, :] * directions
        return jnp.concatenate((originals, originals + offsets), axis=1)


def build_orbit_dithering(orbit_library_settings: Mapping[str, Any]) -> OrbitDithering:
    """Resolve dithering independently of the sampler."""
    return OrbitDithering(**orbit_library_settings["dithering"])
