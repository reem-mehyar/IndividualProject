# Plots, comparing entropy, tendency, and polarization over 100 timesteps.

from pathlib import Path
import glob 
import matplotlib.pyplot as plt
from scipy.stats import t as student_t #used for calculating 95% conf intervals
import numpy as np

RESULTS = Path(("results/static"))
FIGURES = Path("results/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

def load(condition, key):
    files = sorted(glob.glob(str(RESULTS / f"{condition}_rep*.npz")))
    if not files:
        raise FileNotFoundError(f"files not found for {condition}")

    arrays = []
    for file in files: 
        with np.load(file) as data:
            arrays.append(data[key])

    return np.stack(arrays)

def band(values):           # Mean and 95% CI across replicates
    n = len(values)
    mean = values.mean(axis=0)

    if n < 2:
        raise ValueError("Need at least two replicates") 
    half = (student_t.ppf(0.975, n -1) * values.std(axis=0,ddof=1) / np.sqrt(n))
    
    return mean, half

def main():

    for key in ("entropy", "tendency", "polarization"):
        plt.figure(figsize=(9, 5))

        for condition in ("no_bot", "random", "preferential"):
            mean, half = band(load(condition, key))
            timesteps = np.arange(len(mean))

            plt.plot(timesteps, mean, label=condition)
            plt.fill_between(timesteps, mean - half, mean + half, alpha=0.2)
       
        plt.axvline(20, linestyle="--", color="grey", label="Burn-in")
        plt.xlabel("Timestep")
        plt.ylabel(key.capitalize())
        plt.title(f"{key.capitalize()} over time (mean ± 95% CI)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURES / f"{key}.png", dpi=200)
        plt.close()

if __name__ == "__main__":
    main()