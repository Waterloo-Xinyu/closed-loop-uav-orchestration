"""Plot the completed Fig. 5 experiment on one pair of shared-x, dual-y axes."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from analyze_statistical_experiment import POLICIES, LABELS, COLORS, p_label, validate_trials

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    args = parser.parse_args()
    out = args.results_dir.resolve()
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    metadata = json.loads((out / "analysis_metadata.json").read_text(encoding="utf-8"))
    trial_path = out / "trial_results.csv"
    if hashlib.sha256(trial_path.read_bytes()).hexdigest() != protocol["trial_results_sha256"]:
        raise ValueError("Raw trial data do not match the archived experiment.")
    frame = pd.read_csv(trial_path)
    validate_trials(frame, protocol, pd.read_csv(out / "episode_manifest.csv"))
    summary = pd.read_csv(out / "summary_with_ci.csv").set_index("policy").loc[POLICIES]
    comparisons = pd.read_csv(out / "paired_comparisons.csv")
    # Check that the plotted estimates still correspond to the archived raw trials.
    grouped = frame.groupby("policy")
    np.testing.assert_allclose(summary.success_rate_pct, grouped.mission_success.mean().loc[POLICIES] * 100)
    np.testing.assert_allclose(summary.energy_mean_j, grouped.energy_j.mean().loc[POLICIES])

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10, "axes.labelsize": 11, "xtick.labelsize": 10,
        "ytick.labelsize": 9.5, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig, success_ax = plt.subplots(figsize=(8.6, 6.5))
    energy_ax = success_ax.twinx()
    success_ax.set_zorder(energy_ax.get_zorder() + 1)
    success_ax.patch.set_visible(False)
    x = np.arange(len(POLICIES))

    energy_arrays = [frame.loc[frame.policy == p, "energy_j"].to_numpy() for p in POLICIES]
    boxes = energy_ax.boxplot(
        energy_arrays, positions=x, widths=.48, patch_artist=True,
        showfliers=True, manage_ticks=False,
        boxprops=dict(color="#404040", linewidth=1.2),
        whiskerprops=dict(color="#404040", linewidth=1.1),
        capprops=dict(color="#404040", linewidth=1.1),
        medianprops=dict(color="#d33d39", linewidth=1.9),
        flierprops=dict(marker=".", markersize=2.3, alpha=.22, markeredgecolor="#777777"),
    )
    for patch, color in zip(boxes["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(.72)

    energy = summary.energy_mean_j.to_numpy()
    energy_low = summary.energy_ci_low_j.to_numpy()
    energy_high = summary.energy_ci_high_j.to_numpy()
    energy_handle = energy_ax.errorbar(
        x + .34, energy, yerr=[energy-energy_low, energy_high-energy],
        fmt="D", color="#377ab5", markersize=4.5, capsize=4, elinewidth=1.5,
        label="Energy Mean and 95% CI", zorder=5,
    )
    # Retain the original plot's short blue dashed mean line inside each box.
    for i, value in enumerate(energy):
        energy_ax.hlines(value, i-.23, i+.23, color="#377ab5", linestyle="--", linewidth=1.5, zorder=4)

    success = summary.success_rate_pct.to_numpy()
    success_low = summary.success_ci_low_pct.to_numpy()
    success_high = summary.success_ci_high_pct.to_numpy()
    success_handle = success_ax.errorbar(
        x, success, yerr=[success-success_low, success_high-success],
        fmt="-s", color="#303030", markersize=6.5, linewidth=1.7,
        elinewidth=1.5, capsize=5, label="Success Rate and 95% CI", zorder=6,
    )
    for i, value in enumerate(success):
        success_ax.text(i, success_high[i]+2.5, f"{value:.1f}%",
                        ha="center", va="bottom", fontsize=10.5, fontweight="bold",
                        color="#303030", zorder=7)

    success_ax.set_ylabel("Mission Success Rate (%)")
    success_ax.set_ylim(0, 110)
    success_ax.set_yticks(np.arange(0, 101, 20))
    # Use a visible, zero-based energy axis and enough headroom to separate
    # energy whiskers/outliers from the success confidence intervals.
    separation_level = max(10., float(success_low.min()) - 5.)
    energy_top = max(float(a.max()) for a in energy_arrays)
    energy_limit = max(400., np.ceil(energy_top * 110 / separation_level / 100) * 100)
    energy_ax.set_ylim(0, energy_limit)
    energy_ax.yaxis.set_major_locator(MultipleLocator(100))
    energy_ax.set_ylabel("Mission Energy Consumption (J)", rotation=270, labelpad=19)
    success_ax.set_xlim(-.5, 3.64)
    success_ax.set_xticks(x, LABELS)
    success_ax.tick_params(axis="x", length=0, pad=8)
    success_ax.grid(axis="y", color="#d9d9d9", linestyle="--", linewidth=.6, alpha=.85)
    success_ax.set_axisbelow(True)
    energy_ax.grid(False)

    median_handle = Line2D([0], [0], color="#d33d39", linewidth=1.9, label="Energy Median")
    fig.legend(handles=[success_handle, median_handle, energy_handle],
               loc="upper center", bbox_to_anchor=(.5, .907), ncol=3,
               fontsize=9, frameon=False, handlelength=2., columnspacing=1.6)

    fig.subplots_adjust(left=.095, right=.90, top=.845, bottom=.185)
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / f"fig5_combined.{ext}", dpi=300, facecolor="white",
            bbox_inches="tight", pad_inches=0.02,
        )
    plt.close(fig)

    caption = (
        f"Fig. 5. Mission success and energy consumption over {protocol['num_sequences']} UAVDT "
        f"{protocol['effective_config']['dataset']['split']}-split sequences and "
        f"{protocol['num_unique_episodes']} distinct missions, each evaluated under "
        f"{protocol['num_seeds']} fixed random seeds ({protocol['trials_per_policy']:,} trials per method). "
        "Black squares and error bars show mission success rate and its 95% confidence interval (left axis). "
        "Colored boxes show the energy interquartile range over all missions, including failures; red lines "
        "indicate medians, blue dashed lines indicate means, whiskers extend to the most extreme observations "
        "within 1.5 times the interquartile range, and gray dots indicate outliers (right axis). "
        "Blue diamonds to the right of each box and their error bars show mean energy and its 95% confidence "
        f"interval. All confidence intervals use {metadata['bootstrap_resamples']:,} whole-sequence bootstrap "
        "resamples, preserving paired methods and within-sequence repetitions. Reported p-values are from "
        "two-sided paired sequence-block permutation tests with Holm correction across six comparisons.\n"
    )
    (out / "figure_caption_combined.txt").write_text(caption, encoding="utf-8")
    (out / "combined_figure_metadata.json").write_text(json.dumps(dict(
        raw_trial_sha256=protocol["trial_results_sha256"],
        plot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        success_axis_limits=[0, 110], energy_axis_limits=[0, float(energy_limit)],
        figure="fig5_combined", reuses_existing_statistics=True,
    ), indent=2), encoding="utf-8")
    print(f"Created {out / 'fig5_combined.png'}")
    print(f"Created {out / 'fig5_combined.pdf'}; right-axis limit = {energy_limit:g} J")

if __name__ == "__main__":
    main()
