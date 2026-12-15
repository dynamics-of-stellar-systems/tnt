"""Optional physical diagnostics for completed static-potential trajectories."""

import equinox as eqx
import galax.potential as gp
import jax
import jax.numpy as jnp
from unxt import Quantity

from tnt.orbit_library.data import OrbitTrajectory
from tnt.orbit_library.integration import require_static_potential


@eqx.filter_jit
def evaluate_energy(
    potential: gp.AbstractPotential, trajectory: OrbitTrajectory
) -> Quantity:
    """Specific energy at each stored time, in the potential's units."""
    require_static_potential(potential)
    length, time = potential.units["length"], potential.units["time"]
    unit = (length / time) ** 2

    def phi(position):
        return potential.potential(
            Quantity(position, length), Quantity(0.0, time)
        ).ustrip(unit)

    # Bound Gaussian quadrature intermediates even for long integrations.
    positions = trajectory.positions.ustrip(length)
    velocities = trajectory.velocities.ustrip(length / time)
    values = jax.lax.map(phi, positions, batch_size=128)
    return Quantity(values + 0.5 * jnp.sum(velocities**2, axis=-1), unit)


@eqx.filter_jit
def evaluate_energy_drift(
    potential: gp.AbstractPotential, trajectory: OrbitTrajectory
) -> jax.Array:
    """Absolute specific-energy change divided by the squared launch speed scale."""
    length, time = potential.units["length"], potential.units["time"]
    energy = evaluate_energy(potential, trajectory).ustrip((length / time) ** 2)
    period = trajectory.reference_period.ustrip(time)
    speed = jnp.maximum(
        2 * jnp.pi * jnp.linalg.norm(trajectory.positions[0].ustrip(length)) / period,
        jnp.linalg.norm(trajectory.velocities[0].ustrip(length / time)),
    )
    return jnp.abs(energy - energy[0]) / speed**2
