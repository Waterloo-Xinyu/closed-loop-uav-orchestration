from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

@dataclass
class DatasetConfig:
    root_dir: str
    split: str = "train"
    min_track_length: int = 180
    search_window_frames: int = 60
    confirmation_frames: int = 15
    tracking_frames: int = 90
    max_sequences: int | None = 20
    max_episodes_per_sequence: int = 3
    allowed_categories: Tuple[int, ...] = (1, 2, 3)  # car, truck, bus in UAVDT style

@dataclass
class TimingConfig:
    inner_loop_dt_s: float = 0.1
    orchestration_period_s: float = 1.0

    @property
    def frames_per_orchestration(self) -> int:
        return int(round(self.orchestration_period_s / self.inner_loop_dt_s))

@dataclass
class NetworkConfig:
    total_bandwidth_hz: float = 20e6
    noise_power_dbm: float = -96.0
    tx_power_w: float = 1.25
    spectral_efficiency_min: float = 0.25
    spectral_efficiency_max: float = 6.5
    bandwidth_floor: float = 1e-3
    latency_budget_ms: float = 250.0
    edge_queue_ms_mean: float = 18.0
    edge_queue_ms_std: float = 6.0

@dataclass
class EnergyConfig:
    sensing_j_per_sample: float = 0.08
    local_light_j_per_inference: float = 0.45
    local_heavy_j_per_inference: float = 1.35
    edge_compute_j_per_inference: float = 0.60

@dataclass
class PerceptionConfig:
    uav_count: int = 6
    frame_payload_bits: float = 1.2e6
    crop_payload_gain: float = 3.0e6
    edge_inference_ms: float = 40.0
    local_light_ms: float = 22.0
    local_heavy_ms: float = 85.0
    detection_threshold: float = 0.58
    confirmation_threshold: float = 0.62
    tracking_threshold: float = 0.55
    max_consecutive_track_misses: int = 3
    fallback_to_local_heavy: bool = True

@dataclass
class RoleConfig:
    roles: Tuple[str, ...] = ("search", "search", "support", "support", "tracker", "tracker")
    role_quality_bonus: Dict[str, float] = field(
        default_factory=lambda: {"search": 0.03, "support": 0.05, "tracker": 0.10}
    )
    role_bandwidth_bonus: Dict[str, float] = field(
        default_factory=lambda: {"search": 1.0, "support": 1.1, "tracker": 1.35}
    )

@dataclass
class EvaluationConfig:
    random_seed: int = 7
    save_dir: str = "outputs"
    plot: bool = True

@dataclass
class SimulationConfig:
    dataset: DatasetConfig
    timing: TimingConfig = field(default_factory=TimingConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    roles: RoleConfig = field(default_factory=RoleConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @property
    def episode_length_frames(self) -> int:
        return (
            self.dataset.search_window_frames
            + self.dataset.confirmation_frames
            + self.dataset.tracking_frames
        )

    @property
    def save_path(self) -> Path:
        return Path(self.evaluation.save_dir)
