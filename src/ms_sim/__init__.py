from ms_sim.simulation import *


def main() -> None:
    print("Hello from ms-sim!")


if __name__ == "__main__":
    # n_steps = int(input("Input n_steps: "))
    # dt = float(input("Input dt: "))
    # dim = int(input("Input dimension: "))
    # n_paths = int(input("Input n_paths: "))

    # positions = simulate_bm_paths(n_paths, n_steps, dt, dimension=dim, rng=generator)
    # print(positions)

    # arrivals = simulate_poisson_proc(100, 0.4, generator)
    # print(arrivals)

    # lambda_param = float(input("Input lambda_param: "))
    # final_time = float(input("Input final_time: "))
    # n_amoebas = int(input("Input n_amoebas: "))
    # b_times = simulate_birth_times(n_amoebas, final_time, lambda_param, generator)
    # print(b_times)

    with open("simulation-parameters.yaml") as file:
        ms_sim_parameters = yaml.load(file, Loader=yaml.SafeLoader)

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

    print(time_steps)
    print("################################")
    print(aiding_times)

    # print("################################")
    # print(amoebas_positions)

    # print("################################")
    # print(camp_positions_per_interval)
