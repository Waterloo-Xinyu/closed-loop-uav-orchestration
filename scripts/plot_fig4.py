import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import argparse


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.grid": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


def load_episode_logs(csv_path: str, sequence: str, target_id: int):
    """Load the archived time series for one target."""
    if not os.path.exists(csv_path):
        print(f"  Warning: File not found at {csv_path}. Skipping.")
        return None

    df_all = pd.read_csv(csv_path)

    df = df_all[(df_all['sequence'] == sequence) & (df_all['target_id'] == target_id)].copy()
    if df.empty:
        print(f"  Warning: No data found in {os.path.basename(csv_path)} for {sequence}_{target_id}. Skipping.")
        return None


    df = df.sort_values('frame').reset_index(drop=True)

    df['time_s'] = df['frame'] * 0.1
    return df


def plot_refined_comparison(logs_dir: str, sequence: str, target_id: int, out_dir: str):
    print(f"Generating refined comparison for Sequence {sequence}, Target {target_id}...")


    policies = {
        "closed_loop_task_oriented": "closed_loop_task_oriented_logs.csv",
        "link_aware_adaptive": "link_aware_adaptive_logs.csv",
        "task_aware_single_domain": "task_aware_single_domain_logs.csv",
        "open_loop_fixed": "open_loop_fixed_logs.csv"
    }


    styles = {
        "closed_loop_task_oriented": ("#D4AF37", "-", 2.0, "Our Framework (Closed-loop)"),
        "link_aware_adaptive": ("#1f77b4", "--", 1.5, "Baseline: Link-aware"),
        "task_aware_single_domain": ("#d62728", ":", 1.5, "Baseline: Task-aware Single"),
        "open_loop_fixed": ("#7f7f7f", "-.", 1.5, "Baseline: Open-loop Fixed")
    }


    all_data = {}
    for name, filename in policies.items():
        csv_path = os.path.join(logs_dir, filename)
        df = load_episode_logs(csv_path, sequence, target_id)
        if df is not None:
            all_data[name] = df


    if "closed_loop_task_oriented" not in all_data:
        print("Error: Primary policy logs (closed_loop) not found. Plotting aborted.")
        return


    cl_df = all_data["closed_loop_task_oriented"]
    times_cl = cl_df['time_s']



    fig, axs = plt.subplots(2, 1, figsize=(7.0, 5.5), sharex=True, constrained_layout=True)


    stages = cl_df['stage'].values
    stage_changes = [0]
    for i in range(1, len(stages)):
        if stages[i] != stages[i - 1]:
            stage_changes.append(i)
    stage_changes.append(len(stages) - 1)

    stage_colors = {"search": "#ff7f0e20", "confirmation": "#2ca02c20", "tracking": "#1f77b415"}


    for ax in axs:
        ax.margins(x=0)
        for i in range(len(stage_changes) - 1):
            start = stage_changes[i]
            end = stage_changes[i + 1]
            st = stages[start]
            if st in stage_colors:
                ax.axvspan(times_cl.iloc[start], times_cl.iloc[end], color=stage_colors[st], alpha=0.3)

    # === Panel A: Refined Perception Comparison (Target Confidence) ===
    ax1 = axs[0]
    plot_handles_perc = []


    for p_name in ["closed_loop_task_oriented", "link_aware_adaptive", "task_aware_single_domain", "open_loop_fixed"]:
        if p_name in all_data:
            df = all_data[p_name]
            color, linestyle, linewidth, label = styles[p_name]
            h, = ax1.plot(df['time_s'], df['best_conf'], color=color, linestyle=linestyle, linewidth=linewidth,
                          label=label)
            plot_handles_perc.append(h)

    ax1.set_ylabel("Target Detection Confidence (0-1)")

    ax1.set_ylim(-0.05, 1.30)
    #ax1.set_title(f"(a) Comparison of Perception Performance (Sequence {sequence})")
    ax1.set_title("")

    ax1.text(
        0.5, -0.06,
        f"(a) Comparison of Perception Performance (Sequence {sequence})",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=10,
    )


    ax1.legend(handles=plot_handles_perc, loc="upper right", fontsize=8.5, framealpha=0.9)



    y_positions = {"search": 1.18, "confirmation": 1.06, "tracking": 1.18}

    for i in range(len(stage_changes) - 1):
        start = stage_changes[i]
        end = stage_changes[i + 1]
        st = stages[start]


        if st in stage_colors:

            y_pos = y_positions.get(st, 1.05)



            if i == 0 or i == 1:



                text_x = times_cl.iloc[start] + 0.05
                alignment = "left"
            else:


                text_x = (times_cl.iloc[start] + times_cl.iloc[end]) / 2
                alignment = "center"




            ax1.text(text_x, y_pos, st.capitalize(), color=stage_colors[st][:-2],
                     fontweight="bold", ha=alignment, fontsize=9)


    ax2 = axs[1]
    plot_handles_energy = []


    for p_name in ["closed_loop_task_oriented", "link_aware_adaptive", "task_aware_single_domain", "open_loop_fixed"]:
        if p_name in all_data:
            df = all_data[p_name]
            color, linestyle, linewidth, label = styles[p_name]
            h, = ax2.plot(df['time_s'], df['energy_j'], color=color, linestyle=linestyle, linewidth=linewidth,
                          label=label)
            plot_handles_energy.append(h)


            if p_name == "closed_loop_task_oriented":
                ax2.fill_between(df['time_s'], 0, df['energy_j'], color=color + "15")

    ax2.set_ylabel("Cumulative Energy (J)")
    #ax2.set_title(f"(b) Comparison of Energy Consumption (Sequence {sequence})")
    ax2.set_title("")

    ax2.text(
        0.5, -0.2,
        f"(b) Comparison of Energy Consumption (Sequence {sequence})",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=10,
    )

    ax2.legend(handles=plot_handles_energy, loc="upper left", fontsize=8.5, framealpha=0.9)


    ax2.set_xlabel("Simulation Time (Seconds)")


    for ax in axs:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.2))

        ax.set_xlim(times_cl.iloc[0], times_cl.iloc[-1])


    os.makedirs(out_dir, exist_ok=True)
    out_pdf = os.path.join(out_dir, f"{sequence}_{target_id}_refined_comparison.pdf")
    out_png = os.path.join(out_dir, f"{sequence}_{target_id}_refined_comparison.png")

    plt.savefig(out_pdf, dpi=300, bbox_inches='tight')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully:\n -> {out_pdf}\n -> {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--logs", default="data/fig4")

    parser.add_argument("--seq", default="M0204", help="Sequence ID")
    parser.add_argument("--tid", default=7, type=int, help="Target ID")
    parser.add_argument("--out", default="build/fig4")
    args = parser.parse_args()

    plot_refined_comparison(args.logs, args.seq, args.tid, args.out)
