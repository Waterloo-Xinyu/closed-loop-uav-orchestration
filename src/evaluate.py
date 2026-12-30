from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from .config import DatasetConfig, EvaluationConfig, SimulationConfig
from .dataset_uavdt import UAVDTDataset
from .policies import build_default_policies
from .simulator import SearchTrackingSimulator

def load_config(config_path: str | None, dataset_root: str | None, out_dir: str | None) -> SimulationConfig:
    if config_path is None:
        if dataset_root is None:
            raise ValueError("Either --config or --dataset-root must be provided.")
        cfg = SimulationConfig(dataset=DatasetConfig(root_dir=dataset_root))
        if out_dir is not None:
            cfg.evaluation.save_dir = out_dir
        return cfg

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    dataset_cfg = DatasetConfig(**data["dataset"])
    cfg = SimulationConfig(dataset=dataset_cfg)
    for section in ["timing", "network", "energy", "perception", "roles", "evaluation"]:
        if section in data:
            target = getattr(cfg, section)
            for k, v in data[section].items():
                setattr(target, k, v)
    if dataset_root is not None:
        cfg.dataset.root_dir = dataset_root
    if out_dir is not None:
        cfg.evaluation.save_dir = out_dir
    return cfg

def aggregate_results(records: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        records.groupby("policy")
        .agg(
            mission_success_rate=("mission_success", "mean"),
            energy_per_mission_j=("energy_j", "mean"),
            num_episodes=("mission_success", "count"),
        )
        .reset_index()
    )
    grouped["mission_success_rate"] *= 100.0
    return grouped.sort_values("mission_success_rate", ascending=False)

def plot_summary(summary_df: pd.DataFrame, save_dir: Path) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.5))
    plt.bar(summary_df["policy"], summary_df["mission_success_rate"])
    plt.ylabel("Mission Success Rate (%)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(save_dir / "mission_success_rate.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.bar(summary_df["policy"], summary_df["energy_per_mission_j"])
    plt.ylabel("Energy per Mission (J)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(save_dir / "energy_per_mission.png", dpi=200)
    plt.close()

def save_detailed_logs(results: Dict[str, List[pd.DataFrame]], save_dir: Path) -> None:
    log_dir = save_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for policy_name, log_frames in results.items():
        if not log_frames:
            continue
        merged = pd.concat(log_frames, ignore_index=True)
        merged.to_csv(log_dir / f"{policy_name}_logs.csv", index=False)

def run(cfg: SimulationConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = UAVDTDataset(cfg.dataset)
    episodes = dataset.build_episodes()
    simulator = SearchTrackingSimulator(cfg)
    policies = build_default_policies(cfg)
    save_dir = cfg.save_path
    save_dir.mkdir(parents=True, exist_ok=True)

    records: List[dict] = []
    detailed_logs: Dict[str, List[pd.DataFrame]] = {k: [] for k in policies}

    for episode in tqdm(episodes, desc="Episodes"):
        for policy_name, policy in policies.items():
            result = simulator.rollout(episode, policy, policy_name)
            records.append(result.to_record())
            detailed_logs[policy_name].append(result.logs.assign(sequence=episode.sequence, target_id=episode.target_id))

    records_df = pd.DataFrame(records)
    summary_df = aggregate_results(records_df)

    records_df.to_csv(save_dir / "episode_results.csv", index=False)
    summary_df.to_csv(save_dir / "summary.csv", index=False)
    save_detailed_logs(detailed_logs, save_dir)

    with open(save_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_df.to_dict(orient="records"), f, indent=2)

    if cfg.evaluation.plot:
        plot_summary(summary_df, save_dir)

    return summary_df, records_df

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the case-study baselines on UAVDT.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--dataset-root", type=str, default=None, help="Path to the extracted UAVDT root.")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save outputs.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.dataset_root, args.out_dir)
    summary_df, _ = run(cfg)
    print("\n=== Summary ===")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
