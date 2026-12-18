# Compares random v preferential targeting over 100 timesteps for the 20 connection runs.
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t as student_t


BASE = Path("results/static")

RUNS = {
    "run_005": "1x activity",
    "run_006": "2x activity",
    "run_007": "3x activity",
    "run_008": "4x activity",
}

CHECK_TIMES = [5, 10, 20, 50, 100]


def paired_history_differences(run):
    """Return one random-minus-preferential value per replicate and timestep."""

    folder = BASE / run

    random_files = sorted(folder.glob("random_rep*.npz"))
    pref_files = sorted(folder.glob("preferential_rep*.npz"))

    if not random_files:
        raise ValueError(f"No results found in {folder}")

    random_ids = {f.stem.removeprefix("random_") for f in random_files}
    pref_ids = {f.stem.removeprefix("preferential_") for f in pref_files}

    if random_ids != pref_ids:
        raise ValueError(f"Replicate IDs do not match in {run}")

    differences = []

    for replicate in sorted(random_ids):
        with ( np.load(folder / f"random_{replicate}.npz") as r, np.load(folder / f"preferential_{replicate}.npz") as p, ):
            if not np.array_equal(r["x0"], p["x0"]):
                raise ValueError(f"Initial opinions differ in {run}, {replicate}")

            difference = ( r["x_history"] - p["x_history"] ).mean(axis=1)
            differences.append(difference)
    return np.stack(differences)


def band(values):
    """Mean and 95% confidence interval half-width across replicates."""

    n = len(values)
    mean = values.mean(axis=0)
    half = ( student_t.ppf(0.975, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n) )
    return mean, half


def compare_over_time():
    fig, ax = plt.subplots(figsize=(11, 6))

    for run, label in RUNS.items():
        differences = paired_history_differences(run)

        mean, half = band(differences)
        timesteps = np.arange(len(mean))

        line, = ax.plot(timesteps, mean, label=label)
        ax.fill_between( timesteps, mean - half, mean + half, color=line.get_color(), alpha=0.15, )

        print(f"\n{run} — {label}")
        print("Time | Mean difference | 95% CI")

        for t in CHECK_TIMES:
            if t >= len(mean):
                continue

            print( f"{t:>4} | {mean[t]:+.4f}          | " f"[{mean[t] - half[t]:+.4f}, " f"{mean[t] + half[t]:+.4f}]" )
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.axvline(20, color="gray", linestyle="--", linewidth=1.5, label="Burn-in end")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Mean opinion difference (random - preferential)")
    ax.set_title("Targeting Strategy Difference Over Time — 20 Bot Connections")
    ax.legend(title="Bot activity")
    ax.grid(alpha=0.2)
    fig.tight_layout()

    output = BASE / "strategy_difference_over_time_20_connections.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print(f"\nFigure saved to: {output}")


if __name__ == "__main__":
    compare_over_time()
