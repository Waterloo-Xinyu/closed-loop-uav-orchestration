from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import hashlib

import numpy as np
import pandas as pd

from .config import SimulationConfig
from .core import OrchestrationAction, PolicyObservation, RolloutResult
from .dataset_uavdt import Episode

@dataclass
class _EpisodeState:
    stage: str = "search"
    detection_made: bool = False
    detection_frame: int | None = None
    confirmation_frame: int | None = None
    tracking_end_frame: int | None = None
    tracked_frames: int = 0
    consecutive_track_misses: int = 0
    confirmation_hits: int = 0
    selected_uav: int | None = None
    energy_j: float = 0.0
    recent_successes: List[int] | None = None

    def __post_init__(self) -> None:
        if self.recent_successes is None:
            self.recent_successes = []

class SearchTrackingSimulator:
    """Hybrid simulator driven by real UAVDT videos and synthetic wireless traces.

    Real components:
      - Frame sequence and object trajectory come from UAVDT.
      - Target size, motion, out-of-view flag, and occlusion are extracted from the
        official annotations.

    Simulated components:
      - Six collaborative UAV observers are emulated from the same target track.
      - Wireless channels, edge load, and sensing/compute/communication energy are
        generated from configurable stochastic models.

    This version includes two closed-loop-friendly changes:
      1. The observation summarizes the whole orchestration window instead of using
         only the first frame of the window.
      2. The policy can explicitly choose preferred active/offloaded UAVs through
         preferred_active_ids / preferred_offload_ids when those fields exist in
         OrchestrationAction.
    """

    def __init__(self, cfg: SimulationConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.evaluation.random_seed)
        self.frames_per_window = cfg.timing.frames_per_orchestration
        self.max_track_gap_frames = 4

    def rollout(self, episode: Episode, policy: "PolicyProtocol", policy_name: str) -> RolloutResult:
        rng = self._episode_rng(episode, policy_name)
        channels = self._generate_channel_matrix(episode.num_frames, rng)
        edge_load = self._generate_edge_load(episode.num_frames, rng)
        view_bias = rng.normal(0.0, 0.06, size=self.cfg.perception.uav_count)
        role_bias = rng.normal(0.0, 0.02, size=self.cfg.perception.uav_count)
        target_features = self._build_target_features(episode)

        state = _EpisodeState()
        logs: List[Dict[str, object]] = []
        search_deadline = self.cfg.dataset.search_window_frames
        confirm_deadline = search_deadline + self.cfg.dataset.confirmation_frames
        last_lock_frame = None

        horizon_frames = min(episode.num_frames, self.cfg.dataset.min_track_length)
        frame_idx = 0
        window_index = 0

        while frame_idx < horizon_frames:
            if state.stage == "done":
                break
            elif state.stage == "failed":
                action = self._terminal_hold_action().normalized()
            else:
                obs = self._build_observation(
                    frame_idx=frame_idx,
                    window_index=window_index,
                    horizon_frames=horizon_frames,
                    search_deadline=search_deadline,
                    state=state,
                    channels=channels,
                    edge_load=edge_load,
                    target_features=target_features,
                    view_bias=view_bias,
                    role_bias=role_bias,
                )
                action = policy.act(obs).normalized()

            per_window_logs, state, last_lock_frame = self._execute_window(
                episode=episode,
                frame_idx=frame_idx,
                horizon_frames=horizon_frames,
                action=action,
                channels=channels,
                edge_load=edge_load,
                target_features=target_features,
                state=state,
                last_lock_frame=last_lock_frame,
                view_bias=view_bias,
                role_bias=role_bias,
                search_deadline=search_deadline,
                confirm_deadline=confirm_deadline,
                rng=rng,
            )
            logs.extend(per_window_logs)

            frame_idx += self.frames_per_window
            window_index += 1

        if state.stage == "tracking" and state.tracked_frames >= self.cfg.dataset.tracking_frames:
            state.stage = "done"
            if state.tracking_end_frame is None:
                state.tracking_end_frame = min(horizon_frames - 1, episode.num_frames - 1)

        mission_success = (
            state.detection_made
            and state.confirmation_frame is not None
            and state.tracked_frames >= self.cfg.dataset.tracking_frames
        )

        return RolloutResult(
            policy_name=policy_name,
            sequence=episode.sequence,
            target_id=episode.target_id,
            start_frame=episode.start_frame,
            end_frame=episode.end_frame,
            mission_success=mission_success,
            energy_j=float(state.energy_j),
            detection_frame=state.detection_frame,
            confirmation_frame=state.confirmation_frame,
            tracking_end_frame=state.tracking_end_frame,
            tracked_frames=int(state.tracked_frames),
            logs=pd.DataFrame(logs),
        )

    def _episode_rng(self, episode: Episode, policy_name: str) -> np.random.Generator:
        key = (
            f"{episode.sequence}|"
            f"{episode.target_id}|"
            f"{episode.start_frame}|"
            f"{episode.end_frame}|"
            f"{self.cfg.evaluation.random_seed}"
        )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        seed = int(digest[:8], 16)
        return np.random.default_rng(seed)

    def _generate_channel_matrix(self, num_frames: int, rng: np.random.Generator) -> np.ndarray:
        uav_n = self.cfg.perception.uav_count
        x = np.zeros((num_frames, uav_n), dtype=float)
        x[0] = rng.uniform(1.2, 4.8, size=uav_n)
        for t in range(1, num_frames):
            drift = rng.normal(0.0, 0.22, size=uav_n)
            x[t] = 0.92 * x[t - 1] + 0.08 * rng.uniform(1.0, 5.5, size=uav_n) + drift
        return np.clip(x, self.cfg.network.spectral_efficiency_min, self.cfg.network.spectral_efficiency_max)

    def _generate_edge_load(self, num_frames: int, rng: np.random.Generator) -> np.ndarray:
        x = np.zeros(num_frames, dtype=float)
        x[0] = rng.uniform(0.25, 0.55)
        for t in range(1, num_frames):
            x[t] = 0.95 * x[t - 1] + 0.05 * rng.uniform(0.15, 0.85) + rng.normal(0.0, 0.02)
        return np.clip(x, 0.05, 0.95)

    def _build_target_features(self, episode: Episode) -> pd.DataFrame:
        df = episode.target_df.copy()
        fw, fh = episode.frame_width, episode.frame_height
        diag = float(np.hypot(fw, fh))
        df["area_frac"] = (df["bbox_width"] * df["bbox_height"]) / (fw * fh)
        df["cx"] = df["bbox_left"] + 0.5 * df["bbox_width"]
        df["cy"] = df["bbox_top"] + 0.5 * df["bbox_height"]
        df["center_dist"] = np.hypot(df["cx"] - fw / 2.0, df["cy"] - fh / 2.0) / diag
        df["speed"] = np.hypot(df["cx"].diff().fillna(0.0), df["cy"].diff().fillna(0.0)) / diag
        df["jerk"] = df["speed"].diff().fillna(0.0).abs()
        df["occlusion_norm"] = df["occlusion"].clip(0, 2) / 2.0
        df["oov_penalty"] = df["out_of_view"].clip(0, 1).astype(float)
        return df

    def _window_bounds(self, frame_idx: int, horizon_frames: int, num_frames: int) -> tuple[int, int]:
        start = frame_idx
        end = min(frame_idx + self.frames_per_window, horizon_frames, num_frames)
        return start, end

    def _window_view_quality(
        self,
        base_visibility_window: np.ndarray,
        view_bias: np.ndarray,
        role_bias: np.ndarray,
    ) -> np.ndarray:
        per_frame = np.clip(
            base_visibility_window[:, None] + view_bias[None, :] + role_bias[None, :],
            0.0,
            1.0,
        )
        return per_frame.mean(axis=0)

    def _build_observation(
        self,
        frame_idx: int,
        window_index: int,
        horizon_frames: int,
        search_deadline: int,
        state: _EpisodeState,
        channels: np.ndarray,
        edge_load: np.ndarray,
        target_features: pd.DataFrame,
        view_bias: np.ndarray,
        role_bias: np.ndarray,
    ) -> PolicyObservation:
        start, end = self._window_bounds(frame_idx, horizon_frames, len(target_features))
        window_df = target_features.iloc[start:end]
        if window_df.empty:
            window_df = target_features.iloc[[min(frame_idx, len(target_features) - 1)]]

        base_visibility_window = window_df.apply(self._base_visibility, axis=1).to_numpy(dtype=float)
        view_quality = self._window_view_quality(base_visibility_window, view_bias, role_bias)
        channel_quality = channels[start:end].mean(axis=0)
        edge_load_mean = float(edge_load[start:end].mean()) if end > start else float(edge_load[start])
        recent_success_rate = float(np.mean(state.recent_successes[-10:])) if state.recent_successes else 0.0

        area_frac = window_df["area_frac"].to_numpy(dtype=float)
        occ = window_df["occlusion_norm"].to_numpy(dtype=float)
        speed = window_df["speed"].to_numpy(dtype=float)
        jerk = window_df["jerk"].to_numpy(dtype=float)
        oov = window_df["oov_penalty"].to_numpy(dtype=float)

        frame_for_policy = min(start, len(target_features) - 1)
        return PolicyObservation(
            stage=state.stage,
            window_index=window_index,
            frame_index=frame_for_policy,
            search_deadline_frame=search_deadline,
            edge_load=edge_load_mean,
            channel_quality=channel_quality.astype(float),
            view_quality=view_quality.astype(float),
            recent_success_rate=recent_success_rate,
            consecutive_track_misses=state.consecutive_track_misses,
            detection_made=state.detection_made,
            confirmation_hits=state.confirmation_hits,
            selected_uav=state.selected_uav,
            extras={
                "target_area_frac": float(area_frac.mean()),
                "target_area_frac_max": float(area_frac.max()),
                "occlusion": float(occ.mean()),
                "occlusion_max": float(occ.max()),
                "speed": float(speed.mean()),
                "speed_max": float(speed.max()),
                "jerk": float(jerk.mean()),
                "jerk_max": float(jerk.max()),
                "oov_mean": float(oov.mean()),
                "channel_mean": float(channel_quality.mean()),
                "channel_min": float(channel_quality.min()),
                "channel_p25": float(np.quantile(channel_quality, 0.25)),
                "view_mean": float(view_quality.mean()),
                "view_min": float(view_quality.min()),
                "tracked_frames": int(state.tracked_frames),
                "window_start": int(start),
                "window_end": int(end - 1),
            },
        )

    def _sanitize_index_list(self, ids: List[int] | None, uav_n: int) -> List[int]:
        if ids is None:
            return []
        clean: List[int] = []
        seen = set()
        for idx in ids:
            idx_int = int(idx)
            if 0 <= idx_int < uav_n and idx_int not in seen:
                clean.append(idx_int)
                seen.add(idx_int)
        return clean

    def _select_active_and_offloaded(
        self,
        action: OrchestrationAction,
        utility: np.ndarray,
    ) -> tuple[set[int], set[int], int]:
        uav_n = self.cfg.perception.uav_count
        offload_count = int(round(action.offloading_ratio * uav_n))
        offload_count = int(np.clip(offload_count, 0, uav_n))

        preferred_active = self._sanitize_index_list(
            getattr(action, "preferred_active_ids", None),
            uav_n,
        )
        preferred_offload = self._sanitize_index_list(
            getattr(action, "preferred_offload_ids", None),
            uav_n,
        )

        if preferred_active:
            active_ids = set(preferred_active[: int(action.active_uav_count)])
        else:
            uav_order = np.argsort(action.bandwidth_allocation)[::-1]
            active_ids = set(uav_order[: int(action.active_uav_count)].tolist())

        if preferred_offload:
            offloaded = set(preferred_offload[:offload_count])
        else:
            offloaded = set(np.argsort(utility)[::-1][:offload_count].tolist())

        offloaded &= active_ids

        if offload_count > 0 and len(offloaded) < offload_count:
            for idx in np.argsort(utility)[::-1].tolist():
                idx = int(idx)
                if idx in active_ids and idx not in offloaded:
                    offloaded.add(idx)
                if len(offloaded) >= offload_count:
                    break

        return active_ids, offloaded, offload_count

    def _execute_window(
        self,
        episode: Episode,
        frame_idx: int,
        horizon_frames: int,
        action: OrchestrationAction,
        channels: np.ndarray,
        edge_load: np.ndarray,
        target_features: pd.DataFrame,
        state: _EpisodeState,
        last_lock_frame: int | None,
        view_bias: np.ndarray,
        role_bias: np.ndarray,
        search_deadline: int,
        confirm_deadline: int,
        rng: np.random.Generator,
    ) -> tuple[list[Dict[str, object]], _EpisodeState, int | None]:
        logs: List[Dict[str, object]] = []
        start, end = self._window_bounds(frame_idx, horizon_frames, episode.num_frames)
        sampled_frames = self._sampled_frames_for_rate(start, end, action.sensing_rate_hz)

        current_channels = channels[start:end].mean(axis=0) if end > start else channels[start].copy()
        base_visibility_window = target_features.iloc[start:end].apply(self._base_visibility, axis=1).to_numpy(dtype=float)
        current_view = self._window_view_quality(base_visibility_window, view_bias, role_bias)

        utility = 0.35 * current_channels + 0.65 * current_view
        for uav_id, role in enumerate(action.tracking_roles):
            utility[uav_id] += self.cfg.roles.role_quality_bonus.get(role, 0.0)

        active_ids, offloaded, offload_count = self._select_active_and_offloaded(action, utility)

        for f in range(start, end):
            tf = target_features.iloc[f]
            frame_success = 0
            frame_latency_violation = 0
            sampled = f in sampled_frames
            best_conf = 0.0
            best_uav = None
            best_latency = None
            best_exec = "none"
            stage_for_log = state.stage
            hold_mode = 0

            if state.stage in {"failed", "done"}:
                hold_mode = 1
                if sampled:
                    hold_energy = self._terminal_hold_energy(channels[f], action.bandwidth_allocation)
                    state.energy_j += hold_energy
                logs.append(
                    {
                        "frame": f,
                        "stage": f"{state.stage}_hold",
                        "sampled": int(sampled),
                        "best_uav": -1,
                        "best_conf": 0.0,
                        "best_latency_ms": np.nan,
                        "exec_mode": "hold",
                        "energy_j": float(state.energy_j),
                        "tracked_frames": int(state.tracked_frames),
                        "consecutive_track_misses": int(state.consecutive_track_misses),
                        "frame_success": 0,
                        "latency_violation": 0,
                        "sensing_rate_hz": float(action.sensing_rate_hz),
                        "offloading_ratio": float(action.offloading_ratio),
                        "offload_count": 0,
                        "active_uav_count": 0,
                        "hold_mode": hold_mode,
                    }
                )
                continue

            if sampled:
                for uav_id in range(self.cfg.perception.uav_count):
                    if uav_id not in active_ids:
                        state.energy_j += 0.03
                        continue

                    role = action.tracking_roles[uav_id]
                    score = self._base_visibility(tf)
                    score += view_bias[uav_id] + role_bias[uav_id]
                    score += self.cfg.roles.role_quality_bonus.get(role, 0.0)
                    score += 0.015 * (channels[f, uav_id] - 2.5)
                    score += rng.normal(0.0, 0.025)
                    score = float(np.clip(score, 0.0, 1.0))

                    bw_hz = max(
                        self.cfg.network.bandwidth_floor,
                        float(action.bandwidth_allocation[uav_id]) * self.cfg.network.total_bandwidth_hz,
                    )
                    payload_bits = (
                        self.cfg.perception.frame_payload_bits
                        + self.cfg.perception.crop_payload_gain * float(tf["area_frac"])
                    )
                    throughput_bps = bw_hz * float(channels[f, uav_id])
                    tx_time_s = payload_bits / max(throughput_bps, 1.0)
                    tx_energy = self.cfg.network.tx_power_w * tx_time_s
                    edge_queue_ms = max(
                        0.0,
                        self.cfg.network.edge_queue_ms_mean * (0.5 + edge_load[f])
                        + rng.normal(0.0, self.cfg.network.edge_queue_ms_std),
                    )

                    if uav_id in offloaded:
                        latency_ms = tx_time_s * 1e3 + edge_queue_ms + self.cfg.perception.edge_inference_ms
                        if (
                            latency_ms > self.cfg.network.latency_budget_ms
                            and self.cfg.perception.fallback_to_local_heavy
                        ):
                            exec_mode = "local_heavy"
                            latency_ms = self.cfg.perception.local_heavy_ms
                            compute_energy = self.cfg.energy.local_heavy_j_per_inference
                            tx_energy = 0.0
                            model_bonus = 0.11
                        else:
                            exec_mode = "edge"
                            compute_energy = self.cfg.energy.edge_compute_j_per_inference
                            model_bonus = 0.16
                    else:
                        exec_mode = "local_light"
                        latency_ms = self.cfg.perception.local_light_ms
                        compute_energy = self.cfg.energy.local_light_j_per_inference
                        model_bonus = 0.03

                    sensing_energy = self.cfg.energy.sensing_j_per_sample
                    state.energy_j += sensing_energy + tx_energy + compute_energy
                    confidence = float(np.clip(score + model_bonus, 0.0, 1.0))

                    if latency_ms > self.cfg.network.latency_budget_ms:
                        frame_latency_violation = 1
                        confidence -= 0.08

                    if confidence > best_conf:
                        best_conf = confidence
                        best_uav = uav_id
                        best_latency = latency_ms
                        best_exec = exec_mode

                if best_uav is None:
                    state.stage = "failed"
                else:
                    state.selected_uav = int(best_uav)

                    if state.stage == "search":
                        if best_conf >= self.cfg.perception.detection_threshold and f < search_deadline:
                            state.detection_made = True
                            state.detection_frame = f
                            state.stage = "confirmation"
                            state.confirmation_hits = 1
                            frame_success = 1
                        elif f >= search_deadline:
                            state.stage = "failed"

                    elif state.stage == "confirmation":
                        if best_conf >= self.cfg.perception.confirmation_threshold:
                            state.confirmation_hits += 1
                            frame_success = 1
                        if state.confirmation_hits >= max(2, self.cfg.dataset.confirmation_frames // 5):
                            state.confirmation_frame = f
                            state.stage = "tracking"
                            last_lock_frame = f
                        elif f >= confirm_deadline:
                            state.stage = "failed"

                    elif state.stage == "tracking":
                        if best_conf >= self.cfg.perception.tracking_threshold:
                            last_lock_frame = f
                            state.tracked_frames += 1
                            state.consecutive_track_misses = 0
                            frame_success = 1
                        else:
                            tracked_by_propagation = self._propagate_track(tf, last_lock_frame, f, rng)
                            if tracked_by_propagation:
                                state.tracked_frames += 1
                                frame_success = 1
                            else:
                                state.consecutive_track_misses += 1

                        if state.consecutive_track_misses > self.cfg.perception.max_consecutive_track_misses:
                            state.stage = "failed"
                        if state.tracked_frames >= self.cfg.dataset.tracking_frames:
                            state.stage = "done"
                            state.tracking_end_frame = f

            else:
                if state.stage == "tracking":
                    tracked_by_propagation = self._propagate_track(tf, last_lock_frame, f, rng)
                    if tracked_by_propagation:
                        state.tracked_frames += 1
                        frame_success = 1
                    else:
                        state.consecutive_track_misses += 1

                    if state.consecutive_track_misses > self.cfg.perception.max_consecutive_track_misses:
                        state.stage = "failed"
                    if state.tracked_frames >= self.cfg.dataset.tracking_frames:
                        state.stage = "done"
                        state.tracking_end_frame = f

            state.recent_successes.append(int(frame_success))
            logs.append(
                {
                    "frame": f,
                    "stage": stage_for_log if state.stage not in {"failed", "done"} else state.stage,
                    "sampled": int(sampled),
                    "best_uav": -1 if best_uav is None else int(best_uav),
                    "best_conf": float(best_conf),
                    "best_latency_ms": np.nan if best_latency is None else float(best_latency),
                    "exec_mode": best_exec,
                    "energy_j": float(state.energy_j),
                    "tracked_frames": int(state.tracked_frames),
                    "consecutive_track_misses": int(state.consecutive_track_misses),
                    "frame_success": int(frame_success),
                    "latency_violation": int(frame_latency_violation),
                    "sensing_rate_hz": float(action.sensing_rate_hz),
                    "offloading_ratio": float(action.offloading_ratio),
                    "offload_count": int(offload_count),
                    "active_uav_count": int(len(active_ids)),
                    "hold_mode": hold_mode,
                }
            )

        return logs, state, last_lock_frame

    def _sampled_frames_for_rate(self, start: int, end: int, sensing_rate_hz: float) -> set[int]:
        duration_s = (end - start) * self.cfg.timing.inner_loop_dt_s
        n_samples = int(np.clip(round(sensing_rate_hz * duration_s), 1, max(1, end - start)))
        positions = np.linspace(start, end - 1, num=n_samples, dtype=int)
        return {int(p) for p in positions.tolist()}

    def _base_visibility(self, row: pd.Series) -> float:
        area_frac = max(float(row["area_frac"]), 1e-6)
        scale_score = np.clip(np.sqrt(area_frac) * 22.0, 0.06, 0.88)
        center_penalty = 0.18 * float(row["center_dist"])
        occ_penalty = 0.20 * float(row["occlusion_norm"])
        oov_penalty = 0.40 * float(row["oov_penalty"])
        speed = float(row["speed"])
        jerk = float(row["jerk"])
        speed_bonus = 0.04 if speed > 0.002 else 0.0
        jerk_penalty = 0.08 * min(jerk * 50.0, 1.0)
        visibility = scale_score - center_penalty - occ_penalty - oov_penalty - jerk_penalty + speed_bonus
        return float(np.clip(visibility, 0.08, 0.92))

    def _propagate_track(
        self,
        row: pd.Series,
        last_lock_frame: int | None,
        current_frame: int,
        rng: np.random.Generator,
    ) -> bool:
        if last_lock_frame is None:
            return False
        if current_frame - last_lock_frame > self.max_track_gap_frames:
            return False
        jerk = float(row["jerk"])
        occ = float(row["occlusion_norm"])
        survive_prob = np.clip(0.97 - 1.1 * jerk - 0.20 * occ, 0.30, 0.985)
        return bool(rng.uniform() < survive_prob)

    def _terminal_hold_action(self) -> OrchestrationAction:
        uav_n = self.cfg.perception.uav_count
        bw = np.ones(uav_n, dtype=float) / uav_n
        roles = ["support"] * uav_n
        return OrchestrationAction(
            sensing_rate_hz=1.5,
            bandwidth_allocation=bw,
            offloading_ratio=0.0,
            active_uav_count=min(2, uav_n),
            tracking_roles=roles,
        )

    def _terminal_hold_energy(self, channel_row: np.ndarray, bandwidth_allocation: np.ndarray) -> float:
        _ = channel_row
        uav_n = self.cfg.perception.uav_count
        active_count = min(2, uav_n)
        bw = np.asarray(bandwidth_allocation, dtype=float)
        if bw.sum() <= 0:
            active_ids = np.arange(active_count)
        else:
            active_ids = np.argsort(bw)[::-1][:active_count]

        total = 0.0
        for _uav_id in active_ids:
            total += self.cfg.energy.sensing_j_per_sample
            total += self.cfg.energy.local_light_j_per_inference
        return float(total)

class PolicyProtocol:
    def act(self, observation: PolicyObservation) -> OrchestrationAction:
        raise NotImplementedError
