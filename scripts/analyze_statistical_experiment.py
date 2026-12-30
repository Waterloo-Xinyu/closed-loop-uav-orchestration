"""Analyze paired UAVDT trials without treating repeated sequence trials as independent."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

POLICIES = ["closed_loop_task_oriented", "link_aware_adaptive",
            "task_aware_single_domain", "open_loop_fixed"]
LABELS = ["Our Framework\n(Closed-loop)", "Link-aware\nBaseline",
          "Task-aware\nSingle", "Open-loop\nFixed"]
COLORS = ["#e6b93f", "#7fb8d6", "#93be87", "#b89ac4"]
KEYS = ["seed", "sequence", "target_id", "start_frame", "end_frame"]

def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(p)
    corrected = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(p)
    result[order] = corrected
    return result

def block_sign_flip(differences, rng, n_resamples=99999):
    """Two-sided whole-sequence label swaps, exact for <=20 nonzero blocks.

    The observed statistic is abs(sum of paired sequence differences).
    Its pooled-mean denominator is invariant to swapping labels.
    Assumes independent blocks and paired-label exchangeability under H0.
    """
    d = np.asarray(differences, dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite block differences")
    d = d[d != 0]
    if not len(d):
        return 1.0, "exact", 1
    observed = abs(d.sum())
    tolerance = 1e-12 * max(1.0, np.abs(d).sum())
    extreme = 0
    if len(d) <= 20:
        total = 2 ** len(d)
        for start in range(0, total, 8192):
            masks = np.arange(start, min(start + 8192, total), dtype=np.uint64)
            bits = ((masks[:, None] >> np.arange(len(d), dtype=np.uint64)) & 1).astype(float)
            values = (2 * bits - 1) @ d
            extreme += int((np.abs(values) >= observed - tolerance).sum())
        return extreme / total, "exact", total
    for start in range(0, n_resamples, 8192):
        signs = rng.integers(0, 2, size=(min(8192, n_resamples-start), len(d))) * 2 - 1
        extreme += int((np.abs(signs @ d) >= observed - tolerance).sum())
    return (extreme + 1) / (n_resamples + 1), "monte_carlo_plus_one", n_resamples

def validate_trials(frame, protocol, manifest):
    required = set(KEYS + ["policy", "mission_success", "energy_j"])
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {required-set(frame.columns)}")
    if frame[list(required)].isna().any().any():
        raise ValueError("Missing trial values")
    if not frame.mission_success.isin([0, 1]).all():
        raise ValueError("Success must be binary")
    if not np.isfinite(frame.energy_j).all() or (frame.energy_j < 0).any():
        raise ValueError("Invalid energy")
    if set(frame.policy) != set(POLICIES):
        raise ValueError("Expected exactly four named policies")
    if frame.duplicated(KEYS + ["policy"]).any():
        raise ValueError("Duplicate complete trial identifiers")
    expected = pd.MultiIndex.from_frame(
        pd.DataFrame({"seed": protocol["seeds"]}).merge(manifest[KEYS[1:]], how="cross")[KEYS])
    if expected.has_duplicates:
        raise ValueError("Duplicate expected scenario keys")
    for policy in POLICIES:
        actual = pd.MultiIndex.from_frame(frame.loc[frame.policy == policy, KEYS])
        if len(actual) != len(expected) or len(expected.difference(actual)) or len(actual.difference(expected)):
            raise ValueError(f"Missing/unexpected scenario keys for {policy}")
    if sorted(frame.sequence.unique()) != sorted(protocol["included_sequences"]):
        raise ValueError("Sequence manifest mismatch")

def analyze(frame, n_bootstrap=20000, analysis_seed=20260920):
    rng_boot = np.random.default_rng(analysis_seed)
    rng_test = np.random.default_rng(analysis_seed + 1)
    sequences = sorted(frame.sequence.unique())
    if len(sequences) < 2:
        raise ValueError("At least two independent sequence clusters are needed")
    sums, counts = [], []
    for policy in POLICIES:
        grouped = frame[frame.policy == policy].groupby("sequence")
        sums.append(grouped[["mission_success", "energy_j"]].sum().reindex(sequences).to_numpy())
        counts.append(grouped.size().reindex(sequences).to_numpy())
    # dimensions: sequence x policy x metric
    totals = np.stack(sums, axis=1)
    count = counts[0]
    if any(not np.array_equal(count, c) for c in counts[1:]):
        raise ValueError("Unpaired sequence sample sizes")
    estimate = totals.sum(axis=0) / count.sum()
    draws = rng_boot.integers(0, len(sequences), size=(n_bootstrap, len(sequences)))
    boot = totals[draws].sum(axis=1) / count[draws].sum(axis=1)[:, None, None]
    low, high = np.quantile(boot, [0.025, 0.975], axis=0)
    summary = []
    for i, policy in enumerate(POLICIES):
        group = frame[frame.policy == policy]
        summary.append(dict(
            policy=policy, n_sequences=len(sequences), n_seeds=frame.seed.nunique(),
            n_trials=len(group), n_successes=int(group.mission_success.sum()),
            success_rate_pct=100*estimate[i, 0],
            success_ci_low_pct=100*low[i, 0], success_ci_high_pct=100*high[i, 0],
            energy_mean_j=estimate[i, 1], energy_ci_low_j=low[i, 1],
            energy_ci_high_j=high[i, 1], energy_median_j=group.energy_j.median()))
    comparisons = []
    for i, policy in enumerate(POLICIES[1:], 1):
        for metric, j, scale, unit in [("success", 0, 100, "percentage_points"), ("energy", 1, 1, "J")]:
            differences = totals[:, 0, j] - totals[:, i, j]
            p, method, n = block_sign_flip(differences, rng_test)
            delta_boot = (boot[:, 0, j] - boot[:, i, j]) * scale
            lo, hi = np.quantile(delta_boot, [0.025, 0.975])
            comparisons.append(dict(
                baseline=policy, metric=metric, difference_direction="ours_minus_baseline",
                effect=(estimate[0, j]-estimate[i, j])*scale, unit=unit,
                ci_low=lo, ci_high=hi, p_raw=p, test=method, permutations=n,
                n_sequences=len(sequences), n_nonzero_sequence_differences=int((differences != 0).sum())))
    comparisons = pd.DataFrame(comparisons)
    comparisons["p_holm_6"] = holm_adjust(comparisons.p_raw.to_numpy())
    comparisons["significant_at_0_05"] = comparisons.p_holm_6 < 0.05
    sequence_stats = frame.groupby(["sequence", "policy"], as_index=False).agg(
        n_trials=("mission_success", "size"), success_rate=("mission_success", "mean"),
        energy_mean_j=("energy_j", "mean"))
    seed_stats = frame.groupby(["seed", "policy"], as_index=False).agg(
        n_trials=("mission_success", "size"), n_successes=("mission_success", "sum"),
        success_rate=("mission_success", "mean"), energy_mean_j=("energy_j", "mean"))
    return pd.DataFrame(summary), comparisons, sequence_stats, seed_stats

def p_label(value):
    return f"{value:.3g}" if value >= .001 else f"{value:.2e}"

def plot_results(frame, summary, comparisons, seed_stats, out):
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial", "DejaVu Sans"],
                         "font.size":10, "pdf.fonttype":42, "ps.fonttype":42})
    summary = summary.set_index("policy").loc[POLICIES]
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.7))
    x = np.arange(4)
    ax = axs[0]
    mean = summary.success_rate_pct.to_numpy()
    lo, hi = summary.success_ci_low_pct.to_numpy(), summary.success_ci_high_pct.to_numpy()
    for i in x:
        ax.errorbar(i, mean[i], yerr=[[mean[i]-lo[i]], [hi[i]-mean[i]]],
                    fmt="s", color="#303030", capsize=5, markersize=6, lw=1.5)
        ax.text(i, hi[i]+2, f"{mean[i]:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mission success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(a) Mission success with 95% CI", pad=12)
    ax = axs[1]
    arrays = [frame.loc[frame.policy == p, "energy_j"].to_numpy() for p in POLICIES]
    box = ax.boxplot(arrays, positions=x-.09, widths=.42, patch_artist=True,
                     showfliers=True, medianprops={"color":"#c33434","linewidth":1.6},
                     flierprops={"marker":".","markersize":2,"alpha":.25,"markeredgecolor":"#777777"})
    for patch, color in zip(box["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(.7)
    mean = summary.energy_mean_j.to_numpy()
    lo, hi = summary.energy_ci_low_j.to_numpy(), summary.energy_ci_high_j.to_numpy()
    ax.errorbar(x+.22, mean, yerr=[mean-lo, hi-mean], fmt="D", markersize=4,
                color="#303030", capsize=4, lw=1.4)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Energy per mission (J)")
    ax.set_title("(b) Energy distribution and mean with 95% CI", pad=12)
    ax.legend(handles=[
        Line2D([0],[0], color="#303030", marker="D", linestyle="none", label="Mean and 95% CI"),
        Line2D([0],[0], color="#c33434", lw=1.6, label="Median")], loc="upper left", fontsize=8)
    for ax in axs:
        ax.set_xticks(x, LABELS)
        ax.set_xlim(-.55, 3.6)
        ax.grid(axis="y", color="#dddddd", ls="--", lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    nseq, nseed = frame.sequence.nunique(), frame.seed.nunique()
    n = len(frame)//4
    fig.suptitle(f"{nseq} UAVDT sequences | {nseed} random seeds | {n:,} trials per method", fontsize=12, y=.99)
    notes = []
    for metric in ["success", "energy"]:
        pvals = [comparisons.loc[(comparisons.baseline == p)&(comparisons.metric == metric), "p_holm_6"].iloc[0]
                 for p in POLICIES[1:]]
        notes.append(f"{metric.capitalize()} vs. link / task / open: Holm p = " + " / ".join(map(p_label,pvals)))
    fig.text(.5, .045, notes[0]+"\n"+notes[1], ha="center", va="center", fontsize=8.5, linespacing=1.5)
    fig.subplots_adjust(left=.07, right=.99, top=.86, bottom=.22, wspace=.26)
    for ext in ["png", "svg"]:
        fig.savefig(out/f"fig5_statistical.{ext}", dpi=220)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for policy, label, color in zip(POLICIES, LABELS, COLORS):
        sub = seed_stats[seed_stats.policy == policy].sort_values("seed")
        axs[0].plot(sub.seed, sub.success_rate*100, "-o", color=color, ms=3, label=label.replace("\n"," "))
        axs[1].plot(sub.seed, sub.energy_mean_j, "-o", color=color, ms=3)
    axs[0].set_ylabel("Mission success rate (%)")
    axs[1].set_ylabel("Mean energy per mission (J)")
    for ax in axs:
        ax.set_xlabel("Random seed")
        ax.grid(alpha=.25)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0,0,1,.9))
    fig.savefig(out/"seed_stability.png", dpi=180)
    plt.close(fig)

def write_report(summary, comparisons, seed_stats, protocol, out, n_bootstrap, seed):
    nseq = protocol["num_sequences"]
    nep = protocol["num_unique_episodes"]
    nseed = protocol["num_seeds"]
    trials = protocol["trials_per_policy"]
    lines = [
        "# Fig. 5: statistical supplement",
        "",
        "These are newly executed results from the archived current source/configuration, not a reconstruction of the old plot.",
        "",
        f"Data: {nseq} UAVDT {protocol['effective_config']['dataset']['split']}-split sequences; "
        f"{nep} distinct sequence/target/start/end missions; {nseed} preselected seeds; "
        f"{trials:,} trials per method; {4*trials:,} policy evaluations in total.",
        "",
        "One paired scenario is a complete mission identifier plus a seed. All four methods are run on each scenario. "
        "The original simulator shares channel/edge-load traces and observer biases across methods; "
        "its subsequent perception and propagation noise is consumed in an action-dependent order.",
        "",
        f"CI: 95% marginal percentile bootstrap with {n_bootstrap:,} resamples of whole sequences (analysis seed {seed}). "
        "Every seed, mission, and method belonging to a resampled sequence stays together. "
        "The statistic is the pooled trial mean; sequence-size weights are preserved by resampling sums and counts. "
        "These are not simultaneous confidence intervals.",
        "",
        "Tests: two-sided paired label swaps at the sequence level, applied to the sequence sum differences. "
        "Exact enumeration is used for at most 20 nonzero sequence blocks; larger problems use Monte Carlo with the +1 correction. "
        "Holm correction is applied jointly to all six baseline comparisons (three baselines times two outcomes). "
        "Inference assumes independent sequences and exchangeable paired labels under the null; equivalently, sign-flip inference requires symmetric block differences. "
        "Neither p-values nor bootstrap intervals remove these assumptions.",
        "",
        "| Method | Success (%) [95% CI] | Mean energy (J) [95% CI] |",
        "|---|---:|---:|",
    ]
    for r in summary.itertuples():
        lines.append(f"| {r.policy} | {r.success_rate_pct:.2f} [{r.success_ci_low_pct:.2f}, {r.success_ci_high_pct:.2f}] "
                     f"| {r.energy_mean_j:.2f} [{r.energy_ci_low_j:.2f}, {r.energy_ci_high_j:.2f}] |")
    lines.extend(["", "Differences are ours minus baseline: positive favors ours for success, negative for energy.", "",
        "| Baseline | Metric | Difference [95% CI] | Raw p | Holm p (6 tests) |",
        "|---|---|---:|---:|---:|"])
    for r in comparisons.itertuples():
        lines.append(f"| {r.baseline} | {r.metric} ({r.unit}) | {r.effect:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}] "
                     f"| {p_label(r.p_raw)} | {p_label(r.p_holm_6)} |")
    lines.extend(["", "Per-seed variability (descriptive; fixed benchmark):", "",
                  "| Method | Success SD (pp) | Success range (%) | Mean-energy SD (J) |", "|---|---:|---:|---:|"])
    for p in POLICIES:
        g = seed_stats[seed_stats.policy == p]
        lines.append(f"| {p} | {g.success_rate.std(ddof=1)*100:.2f} | "
                     f"{g.success_rate.min()*100:.2f}–{g.success_rate.max()*100:.2f} | {g.energy_mean_j.std(ddof=1):.2f} |")
    lines.extend(["", "Interpretation limits:", "",
        "- The sampling units for the primary statistical inference are the sequences, not all repeated missions. More seeds reduce simulation noise but do not increase sequence diversity.",
        "- The original cohort deterministically selects the first qualifying tracks from up to 20 sorted train sequences. Claims concern this simulator/cohort; there is no held-out or full-UAVDT generalization test.",
        "- This is an annotation-driven perception proxy with simulated communication, computing, and multi-UAV layers; no detector was trained or evaluated on raw images.",
        "- Energy includes successful and failed missions, with the original stopping/hold behavior. It is not equal-duration power or energy conditioned on success.",
        "- The original success rule requires detection, confirmation and the configured number of tracked frames. Absence of a failed log entry is insufficient.",
        "- The original source/configuration, input annotation hashes and exact mission list are archived. Image bytes are not hashed because the simulator consumes annotations and frame identities, not image pixels.",
        "",
        "Method references:",
        "- [Cluster bootstrap for nested data](https://pmc.ncbi.nlm.nih.gov/articles/PMC5965657/)",
        "- [Winkler et al., Multi-level block permutation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4644991/)",
        "- [SciPy paired permutation-test documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)",
        "- [Holm adjustment documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)",
    ])
    (out/"statistical_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    caption = (
        f"Fig. 5. Performance over {nseq} UAVDT {protocol['effective_config']['dataset']['split']}-split sequences "
        f"and {nep} distinct missions, each evaluated under {nseed} fixed random seeds "
        f"({trials:,} mission trials per method). (a) Mission success rate with 95% sequence-cluster bootstrap "
        f"confidence intervals ({n_bootstrap:,} resamples). (b) Energy distribution over all missions, including failures; "
        "boxes indicate the interquartile range, red lines the median, whiskers extend to the most extreme points "
        "within 1.5 times the interquartile range, and dots indicate outliers. Black diamonds and error bars show "
        "mean energy and its 95% sequence-cluster bootstrap confidence interval. Statistical comparisons use "
        "two-sided paired sequence-block permutation tests with Holm correction across six comparisons. "
        "All methods share the same mission/seed scenarios.\n")
    (out/"figure_caption.txt").write_text(caption, encoding="utf-8")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--analysis-seed", type=int, default=20260920)
    args = p.parse_args()
    if args.bootstrap < 1000:
        p.error("Use at least 1000 bootstrap resamples.")
    out = args.results_dir.resolve()
    protocol = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    if protocol["status"] != "complete":
        raise ValueError("Simulation is incomplete; refusing to analyze a partial run.")
    source = out/"trial_results.csv"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != protocol["trial_results_sha256"]:
        raise ValueError("Raw trial results changed since run completion.")
    frame = pd.read_csv(source)
    manifest = pd.read_csv(out/"episode_manifest.csv")
    validate_trials(frame, protocol, manifest)
    summary, comparisons, sequence_stats, seed_stats = analyze(frame, args.bootstrap, args.analysis_seed)
    for name, data in [("summary_with_ci", summary), ("paired_comparisons", comparisons),
                       ("sequence_summary", sequence_stats), ("seed_summary", seed_stats)]:
        data.to_csv(out/f"{name}.csv", index=False)
    plot_results(frame, summary, comparisons, seed_stats, out)
    write_report(summary, comparisons, seed_stats, protocol, out, args.bootstrap, args.analysis_seed)
    (out/"analysis_metadata.json").write_text(json.dumps(dict(
        bootstrap_resamples=args.bootstrap, analysis_seed=args.analysis_seed,
        familywise_alpha=.05, holm_family_size=6,
        analysis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_trial_sha256=digest, numpy=np.__version__, pandas=pd.__version__,
        matplotlib=matplotlib.__version__, python=sys.version), indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(comparisons.to_string(index=False))

if __name__ == "__main__":
    main()
