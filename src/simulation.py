import numpy as np
import scipy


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

