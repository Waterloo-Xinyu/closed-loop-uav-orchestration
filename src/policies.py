from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .config import SimulationConfig
from .core import OrchestrationAction, PolicyObservation
from .simulator import PolicyProtocol

@dataclass
class BasePolicy(PolicyProtocol):
    cfg: SimulationConfig

    @property
    def uav_n(self) -> int:
        return self.cfg.perception.uav_count

    def _equal_bw(self) -> np.ndarray:
        return np.ones(self.uav_n, dtype=float) / self.uav_n

    def _roles(self, ordered_indices: List[int] | None = None) -> List[str]:
        roles = ["support"] * self.uav_n
        if ordered_indices is None:
            ordered_indices = list(range(self.uav_n))
        roles[ordered_indices[0]] = "tracker"
        if self.uav_n > 1:
            roles[ordered_indices[1]] = "tracker"
        for idx in ordered_indices[2:4]:
            roles[idx] = "search"
        return roles

@dataclass
class OpenLoopFixedProvisioning(BasePolicy):
    def act(self, observation: PolicyObservation) -> OrchestrationAction:
        return OrchestrationAction(
            sensing_rate_hz=4.0,
            bandwidth_allocation=self._equal_bw(),
            offloading_ratio=0.35,
            active_uav_count=6,
            tracking_roles=self._roles(list(range(self.uav_n))),
        )

@dataclass
class LinkAwareAdaptiveProvisioning(BasePolicy):
    def act(self, observation: PolicyObservation) -> OrchestrationAction:
        weights = observation.channel_quality.copy().astype(float)
        weights = np.maximum(weights, 1e-3)
        weights /= weights.sum()

        mean_channel = float(np.mean(observation.channel_quality))
        offload = 0.55 if (mean_channel > 3.2 and observation.edge_load < 0.7) else 0.20
        sensing = 4.0 if mean_channel > 2.3 else 3.0
        roles = self._roles(list(np.argsort(observation.channel_quality)[::-1]))

        return OrchestrationAction(
            sensing_rate_hz=sensing,
            bandwidth_allocation=weights,
            offloading_ratio=offload,
            active_uav_count=5,
            tracking_roles=roles,
        )

@dataclass
class TaskAwareSingleDomainAdaptation(BasePolicy):
    """Task aware, but adapts only sensing rate. Other domains stay fixed."""

    def act(self, observation: PolicyObservation) -> OrchestrationAction:
        if observation.stage == "search":
            sensing = 6.0
        elif observation.stage == "confirmation":
            sensing = 7.0
        elif observation.stage == "tracking":
            sensing = 7.0 if observation.consecutive_track_misses > 0 else 5.0
        else:
            sensing = 4.0

        return OrchestrationAction(
            sensing_rate_hz=sensing,
            bandwidth_allocation=self._equal_bw(),
            offloading_ratio=0.35,
            active_uav_count=4,
            tracking_roles=self._roles(list(range(self.uav_n))),
        )

@dataclass
class ClosedLoopTaskOrientedOrchestration(BasePolicy):
    def _order_with_selected(self, utility: np.ndarray, selected_uav: int | None) -> List[int]:
        order = list(np.argsort(utility)[::-1])
        if selected_uav is not None and selected_uav in order:
            order.remove(selected_uav)
            order.insert(0, selected_uav)
        return order

    def _focused_bw(
        self,
        utility: np.ndarray,
        order: List[int],
        primary_gain: float,
        secondary_gain: float,
        tertiary_gain: float = 0.10,
        floor: float = 0.02,
    ) -> np.ndarray:
        bw = np.full(self.uav_n, floor, dtype=float)
        bw[order[0]] += primary_gain * utility[order[0]]
        if self.uav_n > 1:
            bw[order[1]] += secondary_gain * utility[order[1]]
        for idx in order[2:]:
            bw[idx] += tertiary_gain * utility[idx]
        bw = np.maximum(bw, 1e-4)
        bw /= bw.sum()
        return bw

    def _offload_ratio_from_count(self, count: int) -> float:
        count = int(np.clip(count, 0, self.uav_n))
        return count / float(self.uav_n)

    def _apply_role_bandwidth_bonus(self, bw: np.ndarray, roles: List[str]) -> np.ndarray:
        role_mul = np.array(
            [self.cfg.roles.role_bandwidth_bonus.get(r, 1.0) for r in roles],
            dtype=float,
        )
        bw = bw * role_mul
        bw = np.maximum(bw, 1e-4)
        bw /= bw.sum()
        return bw

    def act(self, observation: PolicyObservation) -> OrchestrationAction:
        channel = observation.channel_quality.astype(float)
        view = observation.view_quality.astype(float)
        channel_norm = np.clip((channel - 1.0) / 5.0, 0.0, 1.0)

        if observation.stage == "search":
            utility = 0.50 * channel_norm + 0.50 * view
        elif observation.stage == "confirmation":
            utility = 0.35 * channel_norm + 0.65 * view
        else:  # tracking / fallback
            utility = 0.30 * channel_norm + 0.70 * view

        if observation.selected_uav is not None:
            utility = utility.copy()
            utility[observation.selected_uav] *= 1.12

        order = self._order_with_selected(utility, observation.selected_uav)
        mean_channel = float(np.mean(channel))
        edge_ok = observation.edge_load < 0.72

        search_progress = observation.frame_index / max(1, observation.search_deadline_frame)
        miss_ratio = observation.consecutive_track_misses / max(
            1, self.cfg.perception.max_consecutive_track_misses
        )
        miss_ratio = float(np.clip(miss_ratio, 0.0, 1.0))

        occlusion = float(observation.extras.get("occlusion", 0.0))
        jerk = float(observation.extras.get("jerk", 0.0))
        motion_risk = float(np.clip(25.0 * jerk, 0.0, 1.0))
        risk = max(miss_ratio, 0.70 * occlusion, 0.45 * motion_risk)

        tracked_frames = int(observation.extras.get("tracked_frames", 0))
        tracked_ratio = tracked_frames / max(1, self.cfg.dataset.tracking_frames)

        if observation.stage == "search":

            active_uav_count = 3 if search_progress < 0.7 else 4
            sensing = 3.0 if mean_channel > 2.5 else 2.5

            offload_count = 1 if (edge_ok and mean_channel > 3.0) else 0

            raw_bw = self._focused_bw(
                utility, order, primary_gain=3.5, secondary_gain=1.5, tertiary_gain=0.05, floor=0.01
            )

        elif observation.stage == "confirmation":

            active_uav_count = 3
            sensing = 3.5 if observation.confirmation_hits == 0 else 3.0
            offload_count = 1 if edge_ok else 0

            raw_bw = self._focused_bw(
                utility, order, primary_gain=3.5, secondary_gain=1.5, tertiary_gain=0.05, floor=0.01
            )

        elif observation.stage == "tracking":
            very_stable_tracking = (
                observation.recent_success_rate >= 0.98
                and risk < 0.05
                and observation.consecutive_track_misses == 0
                and tracked_ratio >= 0.60
            )

            stable_tracking = (
                observation.recent_success_rate >= 0.95
                and risk < 0.10
                and observation.consecutive_track_misses == 0
            )

            if observation.consecutive_track_misses > 0 or risk >= 0.50:
                sensing = 3.5
                active_uav_count = 4
                offload_count = 1 if edge_ok else 0
                raw_bw = self._focused_bw(utility, order, primary_gain=3.0, secondary_gain=1.5, tertiary_gain=0.05, floor=0.01)
            elif very_stable_tracking:
                sensing = 2.0
                active_uav_count = 2
                offload_count = 0
                raw_bw = self._focused_bw(utility, order, primary_gain=4.0, secondary_gain=1.0, tertiary_gain=0.0, floor=0.01)
            elif stable_tracking:
                sensing = 2.5
                active_uav_count = 2
                offload_count = 0 if mean_channel < 3.0 else 1
                raw_bw = self._focused_bw(utility, order, primary_gain=3.5, secondary_gain=1.2, tertiary_gain=0.02, floor=0.01)
            elif risk < 0.30:
                sensing = 3.0
                active_uav_count = 3
                offload_count = 1 if edge_ok else 0
                raw_bw = self._focused_bw(utility, order, primary_gain=3.2, secondary_gain=1.4, tertiary_gain=0.04, floor=0.01)
            else:
                sensing = 3.2
                active_uav_count = 3
                offload_count = 1 if edge_ok else 0
                raw_bw = self._focused_bw(utility, order, primary_gain=3.0, secondary_gain=1.5, tertiary_gain=0.05, floor=0.01)

        roles = self._roles(order)
        raw_bw = self._apply_role_bandwidth_bonus(raw_bw, roles)

        preferred_active_ids = order[:active_uav_count]
        preferred_offload_ids = order[:offload_count]

        return OrchestrationAction(
            sensing_rate_hz=sensing,
            bandwidth_allocation=raw_bw,
            offloading_ratio=self._offload_ratio_from_count(offload_count),
            active_uav_count=active_uav_count,
            tracking_roles=roles,
            preferred_offload_ids=preferred_offload_ids,
            preferred_active_ids=preferred_active_ids,
        )

def build_default_policies(cfg: SimulationConfig) -> dict[str, PolicyProtocol]:
    return {
        "open_loop_fixed": OpenLoopFixedProvisioning(cfg),
        "link_aware_adaptive": LinkAwareAdaptiveProvisioning(cfg),
        "task_aware_single_domain": TaskAwareSingleDomainAdaptation(cfg),
        "closed_loop_task_oriented": ClosedLoopTaskOrientedOrchestration(cfg),
    }
