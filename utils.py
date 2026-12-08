"""Small helper: save the current graph as a PNG instead of opening a window."""
import os
import matplotlib.pyplot as plt

from config import PLOTS_DIR


def save_plot(name):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = f"{PLOTS_DIR}/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved graph:", path)
