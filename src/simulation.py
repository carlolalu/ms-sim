from collections.abc import Callable
import numpy as np
import scipy
from numpy.typing import NDArray
from pathlib import Path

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


def simulate_poisson_proc(final_time, lambda_param, rng=None):
    """Simulate a Poisson process of paramater lambda_param till the time final_time.
    Follow the fixed time window algorithm (Corollary 6.1 from the Art Owen on Monte Carlo)."""

    if rng is None:
        rng = np.random.default_rng()

    poisson_ditrib = scipy.stats.poisson
    n_of_arrivals = poisson_ditrib.rvs(mu=lambda_param * final_time, random_state=rng)

    uniform_distrib = scipy.stats.uniform

    arrivals = uniform_distrib.rvs(
        scale=final_time, size=n_of_arrivals, random_state=rng
    )
    arrivals.sort()

    return arrivals


def simulate_birth_times_for_1_amoeba(final_time, lambda_param, rng=None):
    return simulate_poisson_proc(final_time, lambda_param, rng)


def simulate_birth_times(n_amoebas, final_time, lambda_param, rng=None):
    return simulate_poisson_proc(final_time, n_amoebas * lambda_param, rng)


def spawn_camp_molecule(
    amoebas_positions: np.ndarray, all_camp_but_one_positions: np.ndarray, rng=None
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
    dim = amoebas_positions.shape[2]
    n_paths = amoebas_positions[3]

    # Enforce conditions
    assert dim == all_camp_but_one_positions.shape[2]
    assert n_paths == all_camp_but_one_positions.shape[3]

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
    camp_positions = np.concatenate(
        (all_camp_but_one_positions, new_camp_position), axis=0
    )

    return camp_positions


def simulate_multiple_paths_for_ms_system_with_same_birth_times(
    attraction: VectorField,
    initial_pos_amoebas: np.ndarray,
    diffusion_amoeba: float,
    diffusion_camp: float,
    dt: float,
    final_time: float,
    output_dir: Path,
    rng=None,
):
    """
    TODO: write clear documentation on the shape of the data you write in output directory

    proposal: the amoebas could have a single file with all their paths. The camp would either have a single file with all the paths, where EMPTY positions represent their absence (is this efficient for calculations and representations? Likely no) or many files where the dimension increases once in a while. In that case, if the time_steps are all the same file, one would not even need the birth_times as data (redundancy, deducible through the camp). Still, if one would like to represent only amoebas and birth times, it might be more efficient to have also the birth times written down rather than deduce that from the camp molecules data.

    Parameters
    ----------
    attraction : Vector field, mapping R^d -> R^d.
    initial_pos_amoebas : NDArray with shape (n_amoebas, dimension_space, n_paths), representing the positions of amoebas at time 0
    diffusion_amoeba : The diffusion scalar constant of the amoebas, sigma_A, must be positive
    diffusion_camp : The diffusion scalar constant of the camp, sigma_C, must be positive
    dt : positive float, it's the time step
    final_time : The final time till which we calculate the positions of the amoebas and of the camp
    output_dir : The directory where to write the data files of the simulation
    rng : The random generator
    """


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    assert dt > 0 and initial_time > 0 and final_time > initial_time

    # Random generator
    if rng is None:
        rng = np.random.default_rng()

    # Set the time steps
    DeltaT = final_time - initial_time
    if dt > DeltaT:
        time_steps = np.array([initial_time, final_time])
        dt = DeltaT
    else:
        n_steps = np.ceil(DeltaT / dt)
        time_steps = np.linspace(start=initial_time, stop=final_time, num=n_steps)

    amoebas_diffusion_increments = diffusion_amoeba * normal_distribution.rvs(
        loc=0,
        scale=np.sqrt(dt),
        size=(len(time_steps) - 1, n_amoebas, dim, n_paths),
        random_state=rng,
    )

    if initial_pos_camp is not None:
        # Calculate the positions of all camp drifting of brownian motion
        n_camp = initial_pos_camp.shape[0]
        normal_distribution = scipy.stats.norm
        camp_diffusion_increments = diffusion_camp * normal_distribution.rvs(
            loc=0,
            scale=np.sqrt(dt),
            size=(len(time_steps) - 1, n_camp, dim, n_paths),
            random_state=rng,
        )
        camp_positions = np.cumsum(
            # np.concatenate works even if initial_pos_camp.size has a field less than camp_diffusion_increments: broadcasting
            np.concatenate((initial_pos_camp, camp_diffusion_increments), axis=0)
        )

        # We want to build
        #
        #       1/n_amoebas \sum_{m=1}^{n_camp} attraction(amoeba^p_time - camp^m_time)
        #
        # The last index makes the calculation recursive, thus we calculate with a cycle on time.
        # First we construct, for a fixed time, the attraction tensor:
        #
        #       attraction(amoeba^p_time - camp^m_time)
        #
        # where the indices running are
        #
        #   i = 0: dim, hidden in the fact that attraction is a vector field
        #   p = 0:n_amoebas, each amoeba
        #   m = 0:n_camp, each camp
        #
        # Of course we have to include also the number of paths as a parameter

        amoebas_positions = np.empty(
            size=(len(time_steps), n_amoebas, dim, n_paths), dtype=float
        )

        amoebas_positions[0, :, :, :] = initial_pos_amoebas

        for time_index, _ in enumerate(time_steps[:-1]):
            # Eventually make this later time dependent, so that you do not make system calls to allocate memory
            attraction_tensor = np.empty(
                size=(n_amoebas, dim, n_paths, n_camp), dtype=float
            )

            # Vectorize later by concatenation of copies of vectors and choosing the right indices (or maybe by reshaping)
            for amoeba_index in range(n_amoebas):
                for camp_index in range(n_camp):
                    attraction_tensor[amoeba_index, :, :, camp_index] = (
                        np.apply_along_axis(
                            func1d=attraction,
                            axis=1,
                            # amoeba^p_time - camp^m_time
                            arr=amoebas_positions[time_index, amoeba_index, :, :]
                            - camp_positions[time_index, camp_index, :, :],
                        )
                    )

            amoebas_positions[time_index + 1, :, :, :] = (
                1
                / n_amoebas
                * np.sum(
                    a=attraction_tensor,
                    # Sum on the last axis, the one of the camp
                    axis=-1,
                )
                # The amoebas' increments are shifted in time_index by 1
                + amoebas_diffusion_increments[time_index, :, :, :]
            )

        return time_steps, amoebas_positions, camp_positions

    if initial_pos_camp is None:
        amoebas_positions = np.cumsum(
            # np.concatenate works even if initial_pos_camp.size has a field less than camp_diffusion_increments: broadcasting
            np.concatenate((initial_pos_amoebas, amoebas_diffusion_increments), axis=0)
        )

        camp_empty_position = np.empty((1), dtype=float)

        return time_steps, amoebas_positions, camp_empty_position


if __name__ == "__main__":
    seed = int(input("Input seed: "))
    generator = np.random.default_rng(seed)

    # n_steps = int(input("Input n_steps: "))
    # dt = float(input("Input dt: "))
    # dim = int(input("Input dimension: "))
    # n_paths = int(input("Input n_paths: "))

    # positions = simulate_bm_paths(n_paths, n_steps, dt, dimension=dim, rng=generator)

    # print(positions)

    # arrivals = simulate_poisson_proc(100, 0.4, generator)

    # print(arrivals)

    lambda_param = float(input("Input lambda_param: "))
    final_time = float(input("Input final_time: "))
    n_amoebas = int(input("Input n_amoebas: "))

    b_times = simulate_birth_times(n_amoebas, final_time, lambda_param, generator)

    print(b_times)
