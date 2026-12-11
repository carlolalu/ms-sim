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


if __name__ == "__main__":
    seed = int(input("Input seed: "))
    generator = np.random.default_rng(seed)

    n_steps = int(input("Input n_steps: "))
    dt = float(input("Input dt: "))
    dim = int(input("Input dimension: "))
    n_paths = int(input("Input n_paths: "))

    positions = simulate_bm_paths(n_paths, n_steps, dt, dimension=dim, rng=generator)

    print(positions)
