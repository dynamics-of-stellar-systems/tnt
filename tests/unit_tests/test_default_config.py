from importlib.resources import files

import yaml

from tnt.numerics import DEFAULT_JAX_ENABLE_X64
from tnt.orbit_library import OrbitIntegrationSettings


def test_default_config_is_packaged() -> None:
    default_config = files("tnt.defaults").joinpath("default_config.yaml")
    config_text = default_config.read_text(encoding="utf-8")

    assert default_config.is_file()
    assert "orbit_library_settings:" in config_text
    assert '  H: {value: 70.0, unit: "km / (s Mpc)"}' in config_text
    assert "units:" in config_text
    mge = yaml.safe_load(config_text)["mge_settings"]
    assert mge["intrinsic_mass_grid"] == {"n_r": 10, "n_theta": 6, "n_phi": 6}
    assert mge["intrinsic_mass_quad_order"] == 10
    assert mge["projected_mass_quad_order"] == 10
    assert "numerics_settings:" in config_text
    assert "  jax_enable_x64: true" in config_text
    assert (
        yaml.safe_load(config_text)["numerics_settings"]["jax_enable_x64"]
        is DEFAULT_JAX_ENABLE_X64
    )
    assert "  model_comparison_relative_tolerance: 1.0e-10" in config_text
    assert "    total_mass: 1.0e-8" in config_text
    assert "    intrinsic_mass: 1.0e-16" in config_text
    assert "dynamic_object_defaults:" in config_text
    assert "  parameter:\n    fixed: false" in config_text
    assert "MGEs: {}" in config_text
    assert "spatial_binnings: {}" in config_text
    assert "potential: {}" in config_text
    assert "kinematic_data: {}" in config_text
    assert "population_data: {}" in config_text
    assert "kinematics_type_defaults:" in config_text
    assert '        v: {value: 0.0, unit: "km / s"}' in config_text
    assert '        sigma: {value: 0.0, unit: "km / s"}' in config_text
    assert '      center: {value: 0.0, unit: "km / s"}' in config_text
    assert "      sigma_extent: 3.0" in config_text
    assert "      bin_width_sigma_fraction: 0.1" in config_text
    assert "      width_scale: 1.0" in config_text
    assert "      oversampling_factor: 1.0" in config_text
    assert '      systemic_velocity: "flux_weighted"' in config_text
    assert "      max_bin_width_sigma_ratio: 0.25" in config_text
    assert "      min_histogram_width_sigma_ratio: 5.0" in config_text
    assert "analysis_settings:" in config_text
    assert "      cold_min: 0.8" in config_text
    assert "      warm_min: 0.25" in config_text
    assert "      counter_rotating_warm_max: -0.25" in config_text
    assert "      counter_rotating_cold_max: -0.8" in config_text
    assert '    component_naming: "bulge_disk"' in config_text
    assert "    cache: true" in config_text
    assert "    write_component_weights: false" in config_text
    assert '    velocity_dispersion_method: "gaussian_fit"' in config_text
    orbit = yaml.safe_load(config_text)["orbit_library_settings"]
    assert orbit["tolerance"] == 1e-9
    defaults = OrbitIntegrationSettings()
    for key in ("orbital_periods", "n_stored_timesteps", "tolerance"):
        assert orbit[key] == getattr(defaults, key)
    assert "random_seed" not in orbit
    assert "    delta_chi2_threshold:" in config_text
    assert '      mode: "fraction_of_sqrt_2n_observations"' in config_text
    assert "    minimum_delta_chi2:" in config_text
    assert "      enabled: true" in config_text
    assert '      mode: "absolute"' in config_text
    assert "    target_model_count: 3" in config_text
    assert "    n_new_iter: 10" in config_text
    assert "  potential_rescalings:" in config_text
    assert "    enabled: false" in config_text
    assert "    range_count: 10" in config_text
    assert '    spacing: "logarithmic"' in config_text
    assert '  model_processing_order: "model_by_model"' in config_text
    assert "  reattempt_failures: false" in config_text
