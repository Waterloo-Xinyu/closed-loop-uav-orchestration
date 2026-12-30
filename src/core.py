from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

@dataclass
class OrchestrationAction:
    sensing_rate_hz: float
    bandwidth_allocation: np.ndarray
    offloading_ratio: float
    tracking_roles: List[str]
    active_uav_count: int = 6

    preferred_offload_ids: List[int] | None = None
    preferred_active_ids: List[int] | None = None

    def _sanitize_ids(self, ids: List[int] | None, n: int) -> List[int] | None:
        if ids is None:
            return None
        clean: List[int] = []
        seen = set()
        for idx in ids:
            idx_int = int(idx)
            if 0 <= idx_int < n and idx_int not in seen:
                clean.append(idx_int)
                seen.add(idx_int)
        return clean

    def normalized(self) -> "OrchestrationAction":
        bw = np.asarray(self.bandwidth_allocation, dtype=float)
        bw = np.maximum(bw, 1e-6)
        bw = bw / bw.sum()
        n = len(bw)

        return OrchestrationAction(
            sensing_rate_hz=float(np.clip(self.sensing_rate_hz, 1.0, 7.0)),
            bandwidth_allocation=bw,
            offloading_ratio=float(np.clip(self.offloading_ratio, 0.0, 1.0)),
            tracking_roles=list(self.tracking_roles),
            active_uav_count=int(np.clip(self.active_uav_count, 1, n)),
            preferred_offload_ids=self._sanitize_ids(self.preferred_offload_ids, n),
            preferred_active_ids=self._sanitize_ids(self.preferred_active_ids, n),
        )

@dataclass
class PolicyObservation:
    stage: str
    window_index: int
    frame_index: int
    search_deadline_frame: int
    edge_load: float
    channel_quality: np.ndarray
    view_quality: np.ndarray
    recent_success_rate: float
    consecutive_track_misses: int
    detection_made: bool
    confirmation_hits: int
    selected_uav: int | None = None
    extras: Dict[str, float | int] = field(default_factory=dict)

@dataclass
class RolloutResult:
    policy_name: str
    sequence: str
    target_id: int
    start_frame: int
    end_frame: int
    mission_success: bool
    energy_j: float
    detection_frame: int | None
    confirmation_frame: int | None
    tracking_end_frame: int | None
    tracked_frames: int
    logs: pd.DataFrame

    def to_record(self) -> Dict[str, object]:
        return {
            "policy": self.policy_name,
            "sequence": self.sequence,
            "target_id": self.target_id,
            "mission_success": int(self.mission_success),
            "energy_j": self.energy_j,
            "detection_frame": self.detection_frame,
            "confirmation_frame": self.confirmation_frame,
            "tracking_end_frame": self.tracking_end_frame,
            "tracked_frames": self.tracked_frames,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
        }
