"""Orbit libraries integrated in a `tnt.potential.Potential`.

Split across submodules by concern: `base` (the abstract
`AbstractOrbitSampler`/`AbstractOrbitDithering` contracts, the dithering
scheme(s), and the `build_orbit_sampler`/`build_orbit_dithering`
entry points), `data` (retained contributions and transient trajectories),
`integration` (single-orbit Dopri8 solves), `diagnostics` (optional energy checks),
`common` (equipotential
search and launch-point numerics shared across samplers), and one sibling
module per concrete `AbstractOrbitSampler` (`stationary_grid`,
`xz_grid_from_origin`, `xz_grid_from_boundary`).
"""

from __future__ import annotations

from tnt.orbit_library.base import (
    AbstractOrbitDithering,
    AbstractOrbitSampler,
    CubicOrbitDithering,
    EnergyShellOrbitSampler,
    build_orbit_dithering,
    build_orbit_sampler,
)
from tnt.orbit_library.data import (
    OrbitInitialConditions,
    OrbitIntegrationDiagnostics,
    OrbitLibrary,
    OrbitTrajectory,
)
from tnt.orbit_library.diagnostics import evaluate_energy, evaluate_energy_drift
from tnt.orbit_library.integration import (
    OrbitIntegrationSettings,
    integrate_orbit,
)
from tnt.orbit_library.stationary_grid import StationaryGridOrbitSampler
from tnt.orbit_library.xz_grid_from_boundary import XZGridFromBoundaryOrbitSampler
from tnt.orbit_library.xz_grid_from_origin import XZGridFromOriginOrbitSampler

__all__ = [
    "AbstractOrbitDithering",
    "AbstractOrbitSampler",
    "CubicOrbitDithering",
    "EnergyShellOrbitSampler",
    "OrbitInitialConditions",
    "OrbitIntegrationDiagnostics",
    "OrbitIntegrationSettings",
    "OrbitLibrary",
    "OrbitTrajectory",
    "StationaryGridOrbitSampler",
    "XZGridFromBoundaryOrbitSampler",
    "XZGridFromOriginOrbitSampler",
    "build_orbit_dithering",
    "build_orbit_sampler",
    "evaluate_energy",
    "evaluate_energy_drift",
    "integrate_orbit",
]
