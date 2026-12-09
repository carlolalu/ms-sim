import numpy as np
import scipy


def simulate_bm_path(
    n_steps,
    dt,
    dimension=2,
    rng=None,
    initial_position=None,
):
    if rng is None:
        rng = np.random.default_rng(seed)

    if initial_position is None:
        initial_position = np.zeros(dimension)

    initial_position = np.asarray(initial_position)

    normal_distrib = scipy.stats.norm
    normal_sampled_rvs = normal_distrib.rvs(
        loc=0, scale=np.sqrt(dt), size=(n_steps, dimension), random_state=rng
    )

    all_increments = np.vstack((initial_position, normal_sampled_rvs))

    # dB_{i+1} = dB_i + N(0, dt)
    particle_positions = np.cumsum(all_increments, axis=0)
    return particle_positions


if __name__ == "__main__":
    seed = int(input("Input seed: "))
    generator = np.random.default_rng(seed)

    n_steps = int(input("Input n_steps: "))
    dt = float(input("Input dt: "))
    dim = int(input("Input dimension: "))

    positions = simulate_bm_path(n_steps, dt, dimension=dim, rng=generator)

    print(positions)
