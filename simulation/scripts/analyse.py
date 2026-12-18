# Plots for population and exposure metrics over 100 timesteps. 


from pathlib import Path
import glob 
import argparse
import matplotlib.pyplot as plt
from scipy.stats import t as student_t #used for calculating 95% conf intervals
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True)
args = parser.parse_args()

RESULTS = Path("results/static") / args.run
FIGURES = RESULTS / "figures"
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


def plot_population_metrics():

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


def plot_exposure_metrics():

    for key in ("h2br", "accepted_bot_exposure"):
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


# functions for individual metrics

COLOURS = {
    "no_bot": "black",
    "no_bot_null": "tab:grey",
    "random": "tab:blue",
    "preferential": "tab:orange",}

LABELS = {
    "no_bot": "No bots",
    "no_bot_null": "No-bot null",
    "random": "Random",
    "preferential": "Preferential",}


def paired_differences():

    no_bot_final = load("no_bot", "x_final")
    no_bot_initial = load("no_bot", "x0")

    differences = {}

    for condition in ("no_bot_null", "random", "preferential"):
        final = load(condition, "x_final")
        initial = load(condition, "x0")

        if not np.array_equal(initial, no_bot_initial):
            raise ValueError(f"Initial opinions do not match for {condition}")

        differences[condition] = final - no_bot_final
    return differences

def strip(ax, values_by_condition, ylabel):
  
    for i, (condition, values) in enumerate(values_by_condition.items()):
        values = np.asarray(values, dtype=float)
        mean, half = band(values)

        ax.scatter( np.full(len(values), i), values, color=COLOURS[condition], alpha=0.5, s=18)
        ax.errorbar( i, mean, yerr=half, fmt="o", color="black", capsize=5, markersize=7)
    
    ax.set_xticks(range(len(values_by_condition)))
    ax.set_xticklabels([LABELS.get(c, c) for c in values_by_condition])
    ax.set_ylabel(ylabel)

def plot_individual_revision():
   
    fig, ax = plt.subplots(figsize=(9, 5))

    for condition in ("no_bot", "random", "preferential"):
        final = load(condition, "x_final")
        initial = load(condition, "x0")
        revision = (final - initial).flatten()
        ax.hist( revision, bins=40, range=(-1, 1), histtype="step", linewidth=1.8, color=COLOURS[condition], label=f"{LABELS[condition]} (mean {revision.mean():+.3f})")
        ax.axvline( revision.mean(), color=COLOURS[condition], linestyle=":", linewidth=1.2, )

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Individual opinion revision (final - initial)")
    ax.set_ylabel("Human observations")
    ax.set_title("Distribution of Individual Opinion Revisions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "individual_revision.png", dpi=200)
    plt.close(fig)

def plot_bot_attributable_revision():

    differences = paired_differences()

    max_revision = max(np.max(np.abs(d)) for d in differences.values())
    limit = max(0.1, float(np.ceil(max_revision * 10) / 10))
    fig, (ax_hist, ax_rep) = plt.subplots(1, 2, figsize=(13, 5))

    for condition, revision in differences.items(): ax_hist.hist( revision.flatten(), bins=60, range=(-limit, limit), density=True, histtype="step", linewidth=1.8, color=COLOURS[condition], linestyle="--" if condition == "no_bot_null" else "-", label=LABELS[condition], )
    ax_hist.axvline(0, color="black", linestyle="--")
    ax_hist.set_xlabel("Bot-associated revision (condition - no bot)")
    ax_hist.set_ylabel("Density")
    ax_hist.set_title("Individual Opinion Differences")
    ax_hist.legend()

    replicate_means = {condition: revision.mean(axis=1) for condition, revision in differences.items()}
    strip(ax_rep, replicate_means, "Mean bot-associated revision")
    ax_rep.axhline(0, color="black", linestyle="--")
    ax_rep.set_title("Mean Revision per Replicate (95% CI)")
    fig.tight_layout()
    fig.savefig(FIGURES / "bot_attributable_revision.png", dpi=200)
    plt.close(fig)

def plot_proportion_influence():
  
    differences = paired_differences()
    threshold = 0.1

    print(f"Calibrated influence threshold: {threshold:.4f}")

    either = { condition: np.mean(np.abs(revision) > threshold, axis=1) for condition, revision in differences.items() }
    toward = { condition: np.mean(revision > threshold, axis=1) for condition, revision in differences.items()}
    
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 5))

    strip(ax_a, either, "Proportion of humans")
    ax_a.set_title("Opinion Difference in Either Direction")
    ax_a.set_ylim(0, 1)
    strip(ax_b, toward, "Proportion of humans")
    ax_b.set_title("Opinion Difference Toward Bots")
    ax_b.set_ylim(0, 1)
    fig.suptitle(f"Proportion Influenced (threshold = {threshold:.3f})")
    fig.tight_layout()
    fig.savefig(FIGURES / "proportion_influence.png", dpi=200)
    plt.close(fig)
 
def plot_individual_metrics():

    plot_individual_revision()
    plot_bot_attributable_revision()
    plot_proportion_influence()


# Random v Pref CI analysis


def compare_strategies():

    no_bot = load("no_bot", "x_final")
    random = load("random", "x_final")
    preferential = load("preferential", "x_final")

    random_revision = (random - no_bot).mean(axis=1)
    preferential_revision = (preferential - no_bot).mean(axis=1)

    difference = random_revision - preferential_revision #positive result: random produced greater opinion shift to bot opinion. Negative result: pref produced greater result
    mean, half = band(difference)

    print(f"Mean difference: {mean:+.4f}")
    print(f"95% CI: [{mean - half:.4f}, {mean+half:.4f}]")

# Paired CI for Meng Metrics (entropy, tendency, polarization)
  
def compare_population_metrics():

    for metric in ("entropy", "tendency", "polarization"):
        random = load("random", metric)[:, -1]
        preferential = load("preferential", metric)[:, -1]
        difference = random - preferential

        mean, half = band(difference)

        print(f"\n{metric.capitalize()}")
        print(f"Mean difference: {mean:+.4f}")
        print(f"95% CI: [{mean - half:+.4f}, {mean + half:+.4f}]")

def main():

    plot_population_metrics()
    plot_exposure_metrics()
    plot_individual_metrics()

    print(f"\n")
    print(f"Results for {RESULTS.name}")
    
    compare_strategies()
    compare_population_metrics()
   
if __name__ == "__main__":
    main()