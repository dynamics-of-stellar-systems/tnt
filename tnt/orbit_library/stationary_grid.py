"""`StationaryGridOrbitSampler`: a pure stationary-start-space (box orbit) sampler.

Box orbits only, launched from rest exactly on the equipotential surface
(Schwarzschild 1979) -- no tube-orbit start space at all, unlike a combined
sampler that would also need a radial grid dimension in addition to its two
angles. `nE`/`nI2`/`nI3` match DYNAMITE's own field names and roles
(`orbitstart_f.f90`'s `nEner`/`nI2`/`nI3`) across all three samplers --
`nI2` always the (first, and here only) angular grid count, `nI3` always
the second non-energy dimension, `phi` here rather than a radial count.
"""

from __future__ import annotations

from typing import ClassVar

import galax.potential as gp
import jax
import jax.numpy as jnp
from unxt import Quantity

from tnt.orbit_library.base import EnergyShellOrbitSampler
from tnt.orbit_library.common import (
    EquipotentialSearchError,
    _box_orbit_ic,
)


class StationaryGridOrbitSampler(EnergyShellOrbitSampler):
    """A stationary start space only: `nE * nI2 * nI3` box orbits.

    `nE` energy shells between `rmin`/`rmax` (converted to the resolved
    potential's own length unit), each paired with an open, bin-centred
    `nI2 * nI3` grid of `theta, phi in (0, pi/2)` -- never exactly `0` or
    `pi/2`, which would respectively collapse every `phi` to one duplicate
    point on the z-axis, or launch a box orbit exactly in the equatorial
    plane (able to pass through the centre of a cuspy potential). Every
    orbit starts from rest exactly on the equipotential surface at its
    `(energy, theta, phi)`.
    """

    _type: ClassVar[str] = "StationaryGrid"
    # Box orbits have no definite sense of circulation to begin with --
    # nothing to mirror.
    _add_reverse_copies: ClassVar[bool] = False

    def _populate_shells(
        self,
        potential: gp.AbstractPotential,
        r_grid: jnp.ndarray,
        energies: jnp.ndarray,
        theta_grid: jnp.ndarray,
        t0: Quantity,
    ) -> jnp.ndarray:
        phi_grid = (jnp.arange(self.nI3) + 0.5) * (jnp.pi / 2) / self.nI3

        e_grid, theta_full, phi_full = (
            a.reshape(-1)
            for a in jnp.meshgrid(energies, theta_grid, phi_grid, indexing="ij")
        )
        r_ref_full = jnp.broadcast_to(
            r_grid[:, None, None], (self.nE, self.nI2, self.nI3)
        ).reshape(-1)
        ics, valid = jax.vmap(
            lambda e, r_ref, th, ph: _box_orbit_ic(potential, e, th, ph, r_ref, t0)
        )(e_grid, r_ref_full, theta_full, phi_full)
        if not bool(jnp.all(valid)):
            raise EquipotentialSearchError(
                "Could not locate the equipotential for every (energy, theta, "
                "phi) bundle -- see `_equipotential_radius` for what this "
                "requires."
            )
        return ics
