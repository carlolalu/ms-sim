
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np


def animate_2d_amoebas_paths_with_btimes(time_steps: np.ndarray, btimes: np.ndarray, amoebas_positions: np.ndarray, n_paths: int):
    """
    Construct n_paths axes and animate on each of them the amoebas of such path. At each birth time the color of the amoebas changes.
    """

