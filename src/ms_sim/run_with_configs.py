import numpy as np
import scipy
import yaml
from pathlib import Path

from ms_sim.simulation import (
    simulate_multiple_paths_for_ms_system_with_same_birth_times,
    standard_attraction,
)

# Assumes that code is executed from the root with `uv run <code>`
CONFIG_DIR_PATH: Path = Path("./configs")


def get_sim_with_config_params_from(
    config_name_from_directory: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """
    Executes the simulation with the parameters loaded from the yaml file at ./configs/<config_name_from_directory>.
    The amoebas' initial positions are given by a normal distribution and the attraction is the gradient of the multivariate normal.
    """

    config_path = CONFIG_DIR_PATH / config_name_from_directory

    with open(config_path) as file:
        print("Running simulation with configuration:")
        print(file.read())

        file.seek(0)
        ms_sim_parameters = yaml.safe_load(file)

    seed = int(ms_sim_parameters["seed"])
    generator = np.random.default_rng(seed)

    n_paths = ms_sim_parameters["n_paths"]
    n_amoebas = int(ms_sim_parameters["n_amoebas"])
    dimension_space = int(ms_sim_parameters["dimension_space"])
    avg_amoeba_births_per_time_unit = float(
        ms_sim_parameters["avg_amoeba_births_per_time_unit"]
    )
    diffusion_amoeba = float(ms_sim_parameters["diffusion_amoeba"])
    diffusion_camp = float(ms_sim_parameters["diffusion_camp"])
    dt = float(ms_sim_parameters["dt"])
    final_time = float(ms_sim_parameters["final_time"])

    print("Setting standard gaussian as initial distribution for the amoebas")

    normal_distrib = scipy.stats.norm
    initial_pos_amoebas = normal_distrib.rvs(
        size=(n_amoebas, dimension_space, n_paths), random_state=generator
    )

    print("Setting (nabla multivariate_gaussian) as the attraction")
    attraction = standard_attraction

    time_steps, aiding_times, amoebas_positions, camp_positions_per_interval = (
        simulate_multiple_paths_for_ms_system_with_same_birth_times(
            attraction=attraction,
            avg_amoeba_births_per_time_unit=avg_amoeba_births_per_time_unit,
            initial_pos_amoebas=initial_pos_amoebas,
            diffusion_amoeba=diffusion_amoeba,
            diffusion_camp=diffusion_camp,
            dt=dt,
            final_time=final_time,
            rng=generator,
        )
    )

    return time_steps, aiding_times, amoebas_positions, camp_positions_per_interval
