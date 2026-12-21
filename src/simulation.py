from collections.abc import Callable

import numpy as np
import scipy
from numpy.typing import NDArray

import yaml

Vector = NDArray[np.float64]
VectorField = Callable[[Vector], Vector]


def simulate_bm_paths(
    n_paths,
    n_steps,
    dt,
    dimension=2,
    rng=None,
    initial_position=None,
):
    """Simulates n_paths of the Brownian Motion starting from initial_position
    into a single tensor (n_steps, dimension, n_paths) with a single random
    generator and the initial_position declared."""
    if rng is None:
        rng = np.random.default_rng()

    if initial_position is None:
        initial_position = np.zeros(dimension)

    initial_position = np.asarray(initial_position)
    initial_positions = np.tile(initial_position, n_paths).reshape(
        (1, dimension, n_paths)
    )

    normal_distrib = scipy.stats.norm
    normal_sampled_rvs = normal_distrib.rvs(
        loc=0, scale=np.sqrt(dt), size=(n_steps, dimension, n_paths), random_state=rng
    )

    all_increments = np.concatenate((initial_positions, normal_sampled_rvs), axis=0)

    # dB_{i+1} = dB_i + N(0, dt)
    particle_positions = np.cumsum(all_increments, axis=0)
    return particle_positions


def simulate_poisson_proc(final_time, avg_events_per_time_unit, rng=None):
    """
    This function samples the instants in which the Poisson process of parameter avg_events_per_time_unit (usually signed as lambda or mu) jumps between the time 0 and final_time.
    It follows the fixed time window algorithm (Corollary 6.1 from the Art Owen on Monte Carlo).

    Parameters
    ----------
    final_time : The final instant till which we want to simulate the Poisson process jumps (positive float)
    avg_events_per_time_unit : The parameter representing the avg amount of jumps happening for time-unit

    Returns
    -------
    A 1-D np.array [T_1, ..., T_n], where T_i is the i-th jump.
    """
    if rng is None:
        rng = np.random.default_rng()

    poisson_ditrib = scipy.stats.poisson
    n_of_arrivals = poisson_ditrib.rvs(
        mu=avg_events_per_time_unit * final_time, random_state=rng
    )

    uniform_distrib = scipy.stats.uniform

    arrivals = uniform_distrib.rvs(
        scale=final_time, size=n_of_arrivals, random_state=rng
    )
    arrivals.sort()

    return arrivals


def simulate_birth_times_for_1_amoeba(final_time, avg_births_per_time_unit, rng=None):
    """
    This function samples the time instants in which a single amoeba gives birth between the time 0 and final_time, if her average amount of births per unit time is avg_births_per_time_unit.
    Notice that, per definition, the returned np.array does not include the aiding times 0 and final_time.
    """
    return simulate_poisson_proc(final_time, avg_births_per_time_unit, rng)


def simulate_birth_times(
    n_amoebas, final_time, avg_amoeba_births_per_time_unit, rng=None
):
    """
    This function samples the time instants in which n_amoebas amoeba give birth between the time 0 and final_time, if the average amount of births per amoeba and per unit time is avg_amoeba_births_per_time_unit.
    Notice that, per definition, the returned np.array does not include the aiding times 0 and final_time.
    """
    return simulate_poisson_proc(
        final_time, n_amoebas * avg_amoeba_births_per_time_unit, rng
    )


def spawn_camp_molecule(
    amoebas_positions: np.ndarray,
    all_camp_but_one_positions: np.ndarray | None,
    rng=None,
) -> np.ndarray:
    """
    This function takes the amoebas' positions and the camp positions on a time instant, and spawns a camp on the position of a randomly chosen amoeba.
    Then returns the camp positions with the newly created camp appended at the end of the tensor.

    The time is assumed to be frozen and the amoebas positions are not modified.

    Parameters
    ----------
    amoebas_positions : NDArray with shape (n_amoebas, dimension_space, n_paths), representing the positions of amoebas at birth_time
    all_camp_but_one_positions : NDArray with shape (n_camp directly before birth_time, dimension_space, n_paths), representing the positions of camp already born before birth_time (n_camp is the amount of camp present at birth_time after spawning)

    Returns
    -------
    camp_positions, where
        camp_positions.shape = (n_camps, dimension_space, n_paths)

    """
    dim = amoebas_positions.shape[1]
    n_paths = amoebas_positions.shape[2]

    # Enforce conditions
    if all_camp_but_one_positions is not None:
        assert dim == all_camp_but_one_positions.shape[1]
        assert n_paths == all_camp_but_one_positions.shape[2]

    # Random generator
    if rng is None:
        rng = np.random.default_rng()

    # Calculate the birth position of the single new camp
    n_amoebas = amoebas_positions.shape[0]

    # We must choose a 'mother amoeba' FOR EACH PATH to ensure that the parent is really random

    discrete_uniform_distribution = scipy.stats.randint
    indices_mother_amoeba_for_each_path = discrete_uniform_distribution.rvs(
        low=0, high=n_amoebas, random_state=rng, size=n_paths
    )

    new_camp_position = np.empty((dim, n_paths))

    for path_index, index_mother_amoeba in enumerate(
        indices_mother_amoeba_for_each_path
    ):
        new_camp_position[:, path_index] = np.copy(
            amoebas_positions[index_mother_amoeba, :, path_index]
        )

    # Set the vector with the initial positions of all camp
    if all_camp_but_one_positions is not None:
        camp_positions = np.concatenate(
            (all_camp_but_one_positions, new_camp_position.reshape(1, dim, n_paths)),
            axis=0,
        )
    else:
        camp_positions = new_camp_position.reshape(1, dim, n_paths)

    return camp_positions


def simulate_multiple_paths_for_ms_system_with_same_birth_times(
    attraction: VectorField,
    avg_amoeba_births_per_time_unit: float,
    initial_pos_amoebas: np.ndarray,
    diffusion_amoeba: float,
    diffusion_camp: float,
    dt: float,
    final_time: float,
    rng=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """
    Samples n_paths (=initial_pos_amoebas.shape[3]) paths of the main model of the thesis, all with the same birth_times, and where the amoebas start in the initial position initial_pos_amoebas.

    Parameters
    ----------
    attraction: VectorField mapping R^d -> R^d.
    avg_amoeba_births_per_time_unit: float, represents the average time of births per amoeba in 1 time unit. It is signed as lambda in the master's thesis.
    initial_pos_amoebas: NDArray with shape (n_amoebas, dimension_space, n_paths), representing the positions of amoebas at initial_time. This value gives the information also of the number of paths that we want to calculate.
    diffusion_amoeba : The diffusion scalar constant of the amoebas, sigma_A, must be positive
    diffusion_camp : The diffusion scalar constant of the camp, sigma_C, must be positive
    dt: float, is the length of the time step (might be overridden if the distance between two aiding times is smaller, see the simulation with constant camp for details about it)
    final_time: float,
    rng=None,

    Returns
    -------
    A tuple with:
        time_steps : All the time instants for which we have an amoeba and camp position
        aiding_times : [0, T_1, ..., T_n, final_time] where T_i is the i-th birth time
        amoebas_positions : All the positions of amoebas for each time_step
        list[camp_position_per_interval] : A list of np.ndarray, where list[i] contains the positions for the camp molecules in the interval [A_i, A_{i+1}), where A_i is the i-th aiding time
    """
    assert (
        avg_amoeba_births_per_time_unit > 0
        and diffusion_amoeba > 0
        and diffusion_camp > 0
    )
    assert dt > 0 and final_time > 0
    assert len(initial_pos_amoebas.shape) == 3

    n_amoebas = initial_pos_amoebas.shape[0]

    # Random generator
    if rng is None:
        rng = np.random.default_rng()

    time_steps = None
    birth_times = simulate_birth_times(
        n_amoebas, final_time, avg_amoeba_births_per_time_unit, rng
    )
    aiding_times = np.hstack((np.array([0.0]), birth_times, np.array([final_time])))

    amoebas_positions_per_interval = []
    camp_positions_per_interval = []

    # We have here redundant information for the interval extrema, but we handle all of it after the for-cycle to have all the copying concentrated in one instant
    for idx_aid_time, aid_time in enumerate(aiding_times[:-1]):
        initial_time_chunk = aid_time
        final_time_chunk = aiding_times[idx_aid_time + 1]

        if len(amoebas_positions_per_interval) == 0:
            amoebas_initial_pos_chunk = initial_pos_amoebas
        else:
            amoebas_initial_pos_chunk = amoebas_positions_per_interval[-1][-1, :, :, :]

        if len(camp_positions_per_interval) == 0:
            camp_initial_pos_chunk = None
        elif camp_positions_per_interval[-1] is None:
            camp_initial_pos_chunk = spawn_camp_molecule(
                amoebas_initial_pos_chunk, None, rng
            )
        else:
            camp_prebirth_initial_pos_chunk = camp_positions_per_interval[-1][
                -1, :, :, :
            ]
            camp_initial_pos_chunk = spawn_camp_molecule(
                amoebas_initial_pos_chunk, camp_prebirth_initial_pos_chunk, rng
            )

        time_steps_chunk, amoebas_positions_chunk, camp_positions_chunk = (
            simulate_multiple_paths_for_ms_system_with_constant_camp(
                attraction=attraction,
                initial_pos_amoebas=amoebas_initial_pos_chunk,
                initial_pos_camp=camp_initial_pos_chunk,
                dt=dt,
                diffusion_amoeba=diffusion_amoeba,
                diffusion_camp=diffusion_camp,
                initial_time=initial_time_chunk,
                final_time=final_time_chunk,
                rng=rng,
            )
        )

        if time_steps is None:
            time_steps = time_steps_chunk
        else:
            time_steps = np.hstack((time_steps[:-1], time_steps_chunk))

        amoebas_positions_per_interval.append(amoebas_positions_chunk)
        # Append even the 'None' object, so that the index count of amoebas and camp agree
        camp_positions_per_interval.append(camp_positions_chunk)

    # We ensure that we do not take interval extrema twice on the paths of amoebas
    amoebas_positions = [
        amoebas_paths[:-1, :, :, :]
        for amoebas_paths in amoebas_positions_per_interval[:-1]
    ]
    amoebas_positions.append(amoebas_positions_per_interval[-1])
    amoebas_positions = np.concat(amoebas_positions)

    # We ensure that we do not take interval extrema twice, if not for the last interval
    camp_positions = (
        [None]
        + [camp_paths[:-1] for camp_paths in camp_positions_per_interval[1:-1]]
        + [camp_positions_per_interval[-1]]
    )

    return time_steps, aiding_times, amoebas_positions, camp_positions


def simulate_multiple_paths_for_ms_system_with_constant_camp(
    attraction: VectorField,
    initial_pos_amoebas: np.ndarray,
    initial_pos_camp: np.ndarray | None,
    diffusion_amoeba: float,
    diffusion_camp: float,
    dt: float,
    initial_time: float,
    final_time: float,
    rng=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Calculate
        1. the time_steps with dt in [initial_time,final_time] (if dt>(final_time-initial_time), the time steps are only initial_time and final_time).
        2. The positions of all the camp in the time steps (the number of camp molecules between initial_time and final_time is assumed to be CONSTANT).
        3. The positions of all the amoebas in the time steps
    All assuming that in the time interval considered the number of camp molecules is CONSTANT.

    Parameters
    ----------
    attraction : Vector field, mapping R^d -> R^d.
    initial_pos_amoebas : NDArray with shape (n_amoebas, dimension_space, n_paths), representing the positions of amoebas at initial_time
    initial_pos_camp : NDArray with shape (n_camp, dimension_space, n_paths), representing the positions of camp (COSTANT between initial_time and final_time), if tere are camp, otherwise None
    diffusion_amoeba : The diffusion scalar constant of the amoebas, sigma_A, must be positive
    diffusion_camp : The diffusion scalar constant of the camp, sigma_C, must be positive
    dt : positive float, it's the time step
    initial_time : The initial time of the simulation
    final_time : The final time till which we calculate the positions of the amoebas and of the camp
    rng : The random generator

    Returns
    -------
    A tuple with (time_steps, amoebas_positions, camp_positions), where
        time_steps is a 1d-array
        amoebas_positions.shape = (n_steps, n_amoebas, dimension_space, n_paths)
        camp_positions.shape = (n_steps, n_camps, dimension_space, n_paths)

    """
    assert len(initial_pos_amoebas.shape) == 3
    
    n_amoebas = initial_pos_amoebas.shape[0]
    dim = initial_pos_amoebas.shape[1]
    n_paths = initial_pos_amoebas.shape[2]

    if initial_pos_camp is not None:
        # Enforce conditions of compatibility between camp and amoebas
        assert dim == initial_pos_camp.shape[1]
        assert n_paths == initial_pos_camp.shape[2]
        # Enforce conditions on positive float diffusion
        assert diffusion_camp > 0

    # Enforce conditions on positive float scalar parameters
    assert diffusion_amoeba > 0
    assert dt > 0 and initial_time >= 0 and final_time > initial_time

    # Random generator
    if rng is None:
        rng = np.random.default_rng()

    # Set the time steps
    DeltaT = final_time - initial_time
    if dt > DeltaT:
        time_steps = np.array([initial_time, final_time])
        dt = DeltaT
    else:
        n_steps = int(np.ceil(DeltaT / dt))
        time_steps = np.linspace(start=initial_time, stop=final_time, num=n_steps)

    normal_distribution = scipy.stats.norm
    amoebas_diffusion_increments = diffusion_amoeba * normal_distribution.rvs(
        loc=0,
        scale=np.sqrt(dt),
        size=(len(time_steps) - 1, n_amoebas, dim, n_paths),
        random_state=rng,
    )

    if initial_pos_camp is not None:
        # Calculate the positions of all camp drifting of brownian motion
        n_camp = initial_pos_camp.shape[0]
        camp_diffusion_increments = diffusion_camp * normal_distribution.rvs(
            loc=0,
            scale=np.sqrt(dt),
            size=(len(time_steps) - 1, n_camp, dim, n_paths),
            random_state=rng,
        )
        camp_positions = np.cumsum(
            np.concatenate(
                (
                    initial_pos_camp.reshape(1, n_camp, dim, n_paths),
                    camp_diffusion_increments,
                ),
                axis=0,
            ),
            axis=0,
        )

        # We want to build the drift increments
        #
        #       1/n_amoebas \sum_{m=1}^{n_camp} attraction(amoeba^p_time - camp^m_time)
        #
        # The last index makes the calculation recursive, thus we calculate with a cycle on time and not with vectorization.
        # First we construct, for a fixed time, the attraction tensor
        #
        #       attraction(amoeba^p_time - camp^m_time)

        amoebas_positions = np.empty(
            shape=(len(time_steps), n_amoebas, dim, n_paths), dtype=float
        )

        amoebas_positions[0, :, :, :] = initial_pos_amoebas

        for time_index, _ in enumerate(time_steps[:-1]):
            # Eventually make this later time dependent, so that you do not make system calls to allocate memory
            attraction_tensor = np.empty(
                shape=(n_amoebas, dim, n_paths, n_camp), dtype=float
            )

            # Vectorize later by concatenation of copies of vectors and choosing the right indices (or maybe by reshaping)
            for amoeba_index in range(n_amoebas):
                for camp_index in range(n_camp):
                    attraction_tensor[amoeba_index, :, :, camp_index] = (
                        np.apply_along_axis(
                            func1d=attraction,
                            axis=1,
                            arr=amoebas_positions[time_index, amoeba_index, :, :]
                            - camp_positions[time_index, camp_index, :, :],
                        )
                    )

            amoebas_positions[time_index + 1, :, :, :] = (
                1
                / n_amoebas
                * np.sum(
                    a=attraction_tensor,
                    axis=-1,
                )
                # The amoebas' increments are shifted in time_index by 1
                + amoebas_diffusion_increments[time_index, :, :, :]
            )

        return time_steps, amoebas_positions, camp_positions

    if initial_pos_camp is None:
        amoebas_positions = np.cumsum(
            np.concatenate(
                (
                    initial_pos_amoebas.reshape(1, n_amoebas, dim, n_paths),
                    amoebas_diffusion_increments,
                ),
                axis=0,
            ),
            axis=0,
        )

        camp_position = None

        return time_steps, amoebas_positions, camp_position


def standard_attraction(x: Vector) -> Vector:
    normal_distrib_density = scipy.stats.multivariate_normal.pdf
    # potential := - normal_distrib_density < 0
    # attraction := - nabla potential = - nabla ( - normal_distrib_density ) = nabla normal_distrib_density = ...
    return -normal_distrib_density(x) * x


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
