from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .config import DatasetConfig

UAVDT_COLUMNS = [
    "frame_index",
    "target_id",
    "bbox_left",
    "bbox_top",
    "bbox_width",
    "bbox_height",
    "out_of_view",
    "occlusion",
    "object_category",
]

ATTRIBUTE_NAMES = [
    "daylight",
    "night",
    "fog",
    "low_alt",
    "medium_alt",
    "high_alt",
    "front_view",
    "side_view",
    "bird_view",
    "long_term",
]

@dataclass
class Episode:
    sequence: str
    target_id: int
    start_frame: int
    end_frame: int
    frame_width: int
    frame_height: int
    frame_paths: List[Path]
    target_df: pd.DataFrame
    attributes: Dict[str, bool]

    @property
    def num_frames(self) -> int:
        return len(self.frame_paths)

class UAVDTDataset:
    """Loads UAVDT MOT annotations and creates search-and-track episodes.

    Expected official file structure (after manual download and extraction):
        <root>/M_attr/{train,test}/M0101_attr.txt
        <root>/UAV-benchmark-M/M0101/img000001.jpg
        <root>/UAV-benchmark-MOTD_v1.0/GT/M0101_gt_whole.txt

    The `*_gt_whole.txt` format follows the public UAVDT structure documented by
    the TensorBay loader: frame_index,target_id,bbox_left,bbox_top,bbox_width,
    bbox_height,out_of_view,occlusion,object_category.
    """

    def __init__(self, cfg: DatasetConfig) -> None:
        self.cfg = cfg
        self.root = Path(cfg.root_dir)
        self.attr_dir = self.root / "M_attr" / cfg.split
        self.image_root = self.root / "UAV-benchmark-M"
        self.gt_dir = self.root / "UAV-benchmark-MOTD_v1.0" / "GT"
        self._validate_paths()

    def _validate_paths(self) -> None:
        expected = [self.attr_dir, self.image_root, self.gt_dir]
        missing = [str(p) for p in expected if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "UAVDT dataset not found in the expected official structure. Missing: "
                + ", ".join(missing)
            )

    def list_sequences(self) -> List[str]:
        sequences = sorted(p.stem[:5] for p in self.attr_dir.glob("*.txt"))
        if self.cfg.max_sequences is not None:
            sequences = sequences[: self.cfg.max_sequences]
        return sequences

    def load_sequence_attributes(self, sequence: str) -> Dict[str, bool]:
        attr_path = self.attr_dir / f"{sequence}_attr.txt"
        with attr_path.open("r", encoding="utf-8") as f:
            values = next(csv.reader(f))
        values = [bool(int(v)) for v in values[: len(ATTRIBUTE_NAMES)]]
        return dict(zip(ATTRIBUTE_NAMES, values))

    def load_sequence_annotations(self, sequence: str) -> pd.DataFrame:
        gt_path = self.gt_dir / f"{sequence}_gt_whole.txt"
        df = pd.read_csv(gt_path, header=None, names=UAVDT_COLUMNS)
        df = df[df["object_category"].isin(self.cfg.allowed_categories)].copy()
        df = df.sort_values(["target_id", "frame_index"]).reset_index(drop=True)
        return df

    def load_image_paths(self, sequence: str) -> Dict[int, Path]:
        seq_dir = self.image_root / sequence
        mapping: Dict[int, Path] = {}
        for p in sorted(seq_dir.glob("img*.jpg")):
            frame_idx = int(p.stem[3:])
            mapping[frame_idx] = p
        if not mapping:
            raise FileNotFoundError(f"No images found for sequence {sequence} in {seq_dir}")
        return mapping

    def build_episodes(self) -> List[Episode]:
        episodes: List[Episode] = []
        required_len = self.cfg.min_track_length
        for sequence in self.list_sequences():
            attrs = self.load_sequence_attributes(sequence)
            ann = self.load_sequence_annotations(sequence)
            image_paths = self.load_image_paths(sequence)
            max_eps = 0
            for target_id, group in ann.groupby("target_id"):
                group = group.sort_values("frame_index").copy()
                if len(group) < required_len:
                    continue
                start = int(group["frame_index"].min())
                stop = int(group["frame_index"].max())
                contiguous_runs = self._split_contiguous(group)
                for run_df in contiguous_runs:
                    if len(run_df) < required_len:
                        continue
                    frame_list = run_df["frame_index"].astype(int).tolist()
                    frame_paths = [image_paths[f] for f in frame_list if f in image_paths]
                    if len(frame_paths) < required_len:
                        continue
                    episode_df = run_df.iloc[:required_len].copy().reset_index(drop=True)
                    episode_frame_paths = frame_paths[:required_len]
                    if episode_df.empty:
                        continue
                    frame_width, frame_height = self._infer_frame_size_from_attrs(attrs)
                    episodes.append(
                        Episode(
                            sequence=sequence,
                            target_id=int(target_id),
                            start_frame=int(episode_df.iloc[0]["frame_index"]),
                            end_frame=int(episode_df.iloc[-1]["frame_index"]),
                            frame_width=frame_width,
                            frame_height=frame_height,
                            frame_paths=episode_frame_paths,
                            target_df=episode_df,
                            attributes=attrs,
                        )
                    )
                    max_eps += 1
                    if max_eps >= self.cfg.max_episodes_per_sequence:
                        break
                if max_eps >= self.cfg.max_episodes_per_sequence:
                    break
        if not episodes:
            raise RuntimeError("No UAVDT episodes matched the filtering criteria.")
        return episodes

    @staticmethod
    def _split_contiguous(group: pd.DataFrame) -> List[pd.DataFrame]:
        group = group.sort_values("frame_index").reset_index(drop=True)
        frames = group["frame_index"].to_numpy()
        cut_points = np.where(np.diff(frames) != 1)[0] + 1

        chunks: List[pd.DataFrame] = []
        start = 0
        for end in cut_points:
            chunk = group.iloc[start:end].reset_index(drop=True)
            if not chunk.empty:
                chunks.append(chunk)
            start = end

        chunk = group.iloc[start:].reset_index(drop=True)
        if not chunk.empty:
            chunks.append(chunk)

        return chunks

    @staticmethod
    def _infer_frame_size_from_attrs(attrs: Dict[str, bool]) -> tuple[int, int]:
        # Official UAVDT videos are recorded at 1080 x 540.
        # Some pre-processing pipelines may preserve the same size.
        return (1080, 540)
