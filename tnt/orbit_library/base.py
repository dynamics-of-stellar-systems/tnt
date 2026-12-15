"""Shared orbit-sampler/dithering contracts and their builders.

Builders consume the validated configuration schema. Only one member per
bundle is supported; larger cubic dithering is explicitly rejected.
Concrete samplers live one per sibling module
(`tnt.orbit_library.stationary_grid`, `.xz_grid_from_origin`,
`.xz_grid_from_boundary`), the same split `tnt.potential` uses for its own
composite types.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import equinox as eqx
import galax.potential as gp
import jax
import jax.numpy as jnp
from unxt import Quantity

from tnt.orbit_library.common import _circular_period, _potential_at
from tnt.orbit_library.data import OrbitInitialConditions
from tnt.orbit_library.integration import require_static_potential
from tnt.units import reference_unit
from tnt.validation import _integer, _positive_integer


class AbstractOrbitSampler(eqx.Module):
    """How orbit bundles' initial conditions/orbit families are chosen.

    `_type` matches `orbit_library_settings.orbit_sampler.type`. Concrete
    subclasses hold their own resolved settings as fields (e.g.
    `StationaryGridOrbitSampler.nE`). `build_orbit_sampler` constructs a
    sampler from resolved configuration. Calls use stored fields rather than
    re-reading `orbit_library_settings`.

    `_add_reverse_copies` is fixed by which orbit family this sampler
    produces, not a free modeling choice -- `True` for a sampler whose
    orbits have a definite sense of circulation (an `(x, z)`-plane/tube
    population needs its counter-rotating partner to allow net rotation in
    the fit), `False` for one that doesn't (a box orbit has no such sense
    to begin with). Every concrete subclass must declare it explicitly,
    the same way `_type` has no default here.
    """

    _type: ClassVar[str]
    _add_reverse_copies: ClassVar[bool]

    def n_bundles(self) -> int:
        """Total number of orbit bundles this scheme produces."""
        raise NotImplementedError

    def generate_initial_conditions(
        self, potential: gp.AbstractPotential
    ) -> OrbitInitialConditions:
        """Return unitful launches and one reference period per orbit."""
        raise NotImplementedError


class EnergyShellOrbitSampler(AbstractOrbitSampler):
    """Populate logarithmic x-axis energy shells in shell-major order."""

    rmin: Quantity
    rmax: Quantity
    nE: int
    nI2: int
    nI3: int

    def __check_init__(self) -> None:
        length_unit = reference_unit("length")
        rmin = self.rmin.ustrip(length_unit)
        rmax = self.rmax.ustrip(length_unit)
        if not (0 < rmin < rmax):
            raise ValueError(
                f"rmin ({self.rmin}) must be positive and less than rmax ({self.rmax})."
            )
        for name in ("nE", "nI2", "nI3"):
            _positive_integer(getattr(self, name), name)

    def n_bundles(self) -> int:
        return self.nE * self.nI2 * self.nI3

    def _shell_radii(self, potential: gp.AbstractPotential) -> jnp.ndarray:
        unit = potential.units["length"]
        return 10.0 ** jnp.linspace(
            jnp.log10(self.rmin.ustrip(unit)),
            jnp.log10(self.rmax.ustrip(unit)),
            self.nE,
        )

    def _populate_shells(
        self,
        potential: gp.AbstractPotential,
        r_grid: jnp.ndarray,
        energies: jnp.ndarray,
        theta_grid: jnp.ndarray,
        t0: Quantity,
    ) -> jnp.ndarray:
        """Return nI2 × nI3 phase-space rows per shell in potential units."""
        raise NotImplementedError

    def _launches(
        self, potential: gp.AbstractPotential, radii: jnp.ndarray, t0: Quantity
    ) -> jnp.ndarray:
        points = jnp.stack(
            [radii, jnp.zeros_like(radii), jnp.zeros_like(radii)], axis=-1
        )
        energies = jax.vmap(lambda pos: _potential_at(potential, pos, t0))(points)
        theta = (jnp.arange(self.nI2) + 0.5) * (jnp.pi / 2) / self.nI2
        return self._populate_shells(potential, radii, energies, theta, t0)

    def generate_initial_conditions(
        self, potential: gp.AbstractPotential
    ) -> OrbitInitialConditions:
        """Use the circular period at each shell's x-axis radius for all its starts."""
        require_static_potential(potential)
        t0 = Quantity(0.0, potential.units["time"])
        radii = self._shell_radii(potential)
        periods = jax.vmap(lambda r: _circular_period(potential, r, t0))(radii)
        if not bool(jnp.all(jnp.isfinite(periods) & (periods > 0))):
            raise ValueError("Reference periods must be finite and positive.")
        ics = self._launches(potential, radii, t0)
        periods = jnp.repeat(periods, self.nI2 * self.nI3)[:, None]
        return OrbitInitialConditions(
            positions=Quantity(ics[:, None, :3], potential.units["length"]),
            velocities=Quantity(
                ics[:, None, 3:], potential.units["length"] / potential.units["time"]
            ),
            reference_periods=Quantity(periods, potential.units["time"]),
            bundle_ids=jnp.arange(self.n_bundles()),
        )


class AbstractOrbitDithering(eqx.Module):
    """How each orbit bundle's closely-spaced individual orbits are generated.

    `_type` matches `orbit_library_settings.dithering.type`. Concrete
    subclasses hold their own resolved settings as fields (e.g.
    `CubicOrbitDithering.n_dither`). The configuration builder currently
    permits exactly one member per bundle.
    """

    _type: ClassVar[str]

    def n_orbits_per_bundle(self) -> int:
        """Number of dithered orbits generated per bundle."""
        raise NotImplementedError


class CubicOrbitDithering(AbstractOrbitDithering):
    """One member per bundle; larger cubic dithering is deferred."""

    _type: ClassVar[str] = "Cubic"
    n_dither: int

    def __check_init__(self) -> None:
        if _integer(self.n_dither, "n_dither") < 1:
            raise ValueError("n_dither must be positive.")
        if self.n_dither != 1:
            raise NotImplementedError("Only n_dither=1 is implemented.")

    def n_orbits_per_bundle(self) -> int:
        return 1


def build_orbit_sampler(
    orbit_library_settings: Mapping[str, Any],
) -> AbstractOrbitSampler:
    """Build the `AbstractOrbitSampler` named by
    `orbit_library_settings.orbit_sampler`.
    """
    # Concrete modules import this base: resolve their constructors lazily.
    from tnt.configuration.validation import _validate_orbit_sampler
    from tnt.orbit_library.stationary_grid import StationaryGridOrbitSampler
    from tnt.orbit_library.xz_grid_from_boundary import XZGridFromBoundaryOrbitSampler
    from tnt.orbit_library.xz_grid_from_origin import XZGridFromOriginOrbitSampler
    from tnt.units import declared_quantity

    settings = orbit_library_settings["orbit_sampler"]
    _validate_orbit_sampler(settings, "orbit_library_settings.orbit_sampler")
    sampler_types = {
        cls._type: cls
        for cls in (
            StationaryGridOrbitSampler,
            XZGridFromOriginOrbitSampler,
            XZGridFromBoundaryOrbitSampler,
        )
    }
    return sampler_types[settings["type"]](
        rmin=declared_quantity(settings["rmin"], "length", "orbit_sampler.rmin"),
        rmax=declared_quantity(settings["rmax"], "length", "orbit_sampler.rmax"),
        nE=settings["nE"],
        nI2=settings["nI2"],
        nI3=settings["nI3"],
    )


def build_orbit_dithering(
    orbit_library_settings: Mapping[str, Any],
) -> AbstractOrbitDithering:
    """Build the `AbstractOrbitDithering` named by
    `orbit_library_settings.dithering`.
    """
    from tnt.configuration.validation import _validate_dithering

    settings = orbit_library_settings["dithering"]
    _validate_dithering(settings, "orbit_library_settings.dithering")
    return CubicOrbitDithering(n_dither=settings["n_dither"])
