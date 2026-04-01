from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import h5py
import imageio.v3 as iio
import numpy as np


DEFAULT_DATASET_DIR = Path("/DATA/disk0/shared/datasets/xperience-10m-sample")


def decode_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return decode_scalar(value[()])
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class CaptionBound:
    raw: Any
    kind: str
    value: int | None


@dataclass(frozen=True)
class CaptionSegment:
    segment_id: int
    sub_task: str
    start: CaptionBound
    end: CaptionBound
    action_labels: tuple[str, ...]
    raw_segment: dict[str, Any]

    def contains(self, frame_index: int, timestamp_ns: int | None) -> bool:
        lower_ok = True
        upper_ok = True

        if self.start.kind == "timestamp" and self.start.value is not None and timestamp_ns is not None:
            lower_ok = timestamp_ns >= self.start.value
        elif self.start.kind == "frame_index" and self.start.value is not None:
            lower_ok = frame_index >= self.start.value

        if self.end.kind == "timestamp" and self.end.value is not None and timestamp_ns is not None:
            upper_ok = timestamp_ns <= self.end.value
        elif self.end.kind == "frame_index" and self.end.value is not None:
            upper_ok = frame_index <= self.end.value

        return lower_ok and upper_ok


@dataclass
class FrameSample:
    index: int
    frame_number: int
    timestamp_ns: int
    relative_time_sec: float
    active_segment: CaptionSegment | None
    video_frames: dict[str, np.ndarray]
    depth: np.ndarray | None
    depth_confidence: np.ndarray | None
    slam_translation: np.ndarray
    slam_quat_wxyz: np.ndarray
    full_body_keypoints: np.ndarray | None
    body_quats: np.ndarray | None
    contacts: np.ndarray | None
    left_hand_joints: np.ndarray | None
    right_hand_joints: np.ndarray | None
    imu: dict[str, np.ndarray] | None

    def summary(self) -> dict[str, Any]:
        summary = {
            "index": self.index,
            "frame_number": self.frame_number,
            "timestamp_ns": self.timestamp_ns,
            "relative_time_sec": round(self.relative_time_sec, 3),
            "active_sub_task": self.active_segment.sub_task if self.active_segment else None,
            "video_streams": sorted(self.video_frames.keys()),
            "slam_translation": np.round(self.slam_translation, 6).tolist(),
        }
        if self.depth is not None:
            valid = self.depth[self.depth > 0]
            summary["depth_valid_min_m"] = round(float(np.min(valid)), 6) if valid.size else None
            summary["depth_valid_max_m"] = round(float(np.max(valid)), 6) if valid.size else None
        if self.imu is not None:
            summary["imu_center_index"] = int(self.imu["center_index"])
            summary["imu_window_length"] = int(len(self.imu["device_timestamp_ns"]))
        return summary


def parse_caption_bound(value: Any) -> CaptionBound:
    if value is None:
        return CaptionBound(raw=None, kind="unknown", value=None)

    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return CaptionBound(raw=value, kind="timestamp", value=int(text))
        if text.startswith("frame_"):
            digits = "".join(ch for ch in text if ch.isdigit())
            if digits:
                return CaptionBound(raw=value, kind="frame_index", value=int(digits))
        return CaptionBound(raw=value, kind="unknown", value=None)

    if isinstance(value, (int, np.integer)):
        return CaptionBound(raw=int(value), kind="timestamp", value=int(value))

    return CaptionBound(raw=value, kind="unknown", value=None)


def parse_caption_segments(raw_caption: str) -> tuple[dict[str, Any], list[CaptionSegment]]:
    caption = json.loads(raw_caption)
    segments = []
    for raw_segment in caption.get("segments", []):
        action_labels = tuple(action.get("label", "") for action in raw_segment.get("Current Action", []))
        segments.append(
            CaptionSegment(
                segment_id=int(raw_segment.get("segment_id", -1)),
                sub_task=raw_segment.get("Sub Task", ""),
                start=parse_caption_bound(raw_segment.get("start_frame")),
                end=parse_caption_bound(raw_segment.get("end_frame")),
                action_labels=action_labels,
                raw_segment=raw_segment,
            )
        )
    return caption, segments


class XperienceSampleDataset:
    def __init__(self, dataset_dir: str | Path = DEFAULT_DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.annotation_path = self.dataset_dir / "annotation.hdf5"
        if not self.annotation_path.exists():
            raise FileNotFoundError(f"Missing annotation file: {self.annotation_path}")

        self.video_paths = {path.stem: path for path in sorted(self.dataset_dir.glob("*.mp4"))}
        if not self.video_paths:
            raise FileNotFoundError(f"No MP4 files found under {self.dataset_dir}")

        self._h5 = h5py.File(self.annotation_path, "r")
        self.frame_numbers = self._h5["video/frame_number"][:].astype(np.int64)
        self.device_timestamps_ns = np.asarray(
            [int(decode_scalar(value)) for value in self._h5["video/device_timestamp"][:]],
            dtype=np.int64,
        )
        self.video_length_sec = float(self._h5["video/length_sec"][()])
        self.imu_keyframe_indices = self._h5["imu/keyframe_indices"][:].astype(np.int64)
        self.imu_count = int(self._h5["imu/accel_xyz"].shape[0])
        self.metadata = {key: decode_scalar(value[()]) for key, value in self._h5["metadata"].items()}

        self.raw_caption = decode_scalar(self._h5["caption"][()])
        self.caption_config, self.caption_segments = parse_caption_segments(self.raw_caption)

        first_stream = next(iter(self.video_paths))
        first_video_meta = iio.immeta(self.video_paths[first_stream])
        self.video_fps = float(first_video_meta.get("fps", len(self.frame_numbers) / self.video_length_sec))
        self.stream_names = tuple(sorted(self.video_paths))

    def __len__(self) -> int:
        return int(self.frame_numbers.shape[0])

    def close(self) -> None:
        if getattr(self, "_h5", None) is not None:
            self._h5.close()
            self._h5 = None

    def __enter__(self) -> "XperienceSampleDataset":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def validate_index(self, index: int) -> int:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(f"Frame index out of range: {index}")
        return int(index)

    def frame_timestamp_ns(self, index: int) -> int:
        index = self.validate_index(index)
        return int(self.device_timestamps_ns[index])

    def frame_time_sec(self, index: int) -> float:
        index = self.validate_index(index)
        return float(self.device_timestamps_ns[index] - self.device_timestamps_ns[0]) / 1e9

    def active_segment_for_index(self, index: int) -> CaptionSegment | None:
        index = self.validate_index(index)
        timestamp_ns = self.frame_timestamp_ns(index)
        for segment in self.caption_segments:
            if segment.contains(index, timestamp_ns):
                return segment
        return None

    def get_video_frame(self, index: int, stream: str) -> np.ndarray:
        index = self.validate_index(index)
        if stream not in self.video_paths:
            raise KeyError(f"Unknown video stream: {stream}")
        return iio.imread(self.video_paths[stream], index=index)

    def get_imu_window(self, index: int, radius: int = 10) -> dict[str, np.ndarray]:
        index = self.validate_index(index)
        center = int(self.imu_keyframe_indices[index])
        start = max(center - radius, 0)
        stop = min(center + radius + 1, self.imu_count)
        return {
            "center_index": np.array(center, dtype=np.int64),
            "slice_bounds": np.array([start, stop], dtype=np.int64),
            "device_timestamp_ns": self._h5["imu/device_timestamp_ns"][start:stop],
            "accel_xyz": self._h5["imu/accel_xyz"][start:stop],
            "gyro_xyz": self._h5["imu/gyro_xyz"][start:stop],
        }

    def summary(self) -> dict[str, Any]:
        return {
            "dataset_dir": str(self.dataset_dir),
            "frame_count": len(self),
            "video_length_sec": round(self.video_length_sec, 3),
            "video_fps": self.video_fps,
            "imu_count": self.imu_count,
            "streams": list(self.stream_names),
            "caption_main_task": self.caption_config.get("config", {}).get("Main Task"),
            "caption_segment_count": len(self.caption_segments),
        }

    def get_frame(
        self,
        index: int,
        video_streams: Sequence[str] | None = None,
        load_video: bool = True,
        load_depth: bool = True,
        load_mocap: bool = True,
        load_imu: bool = True,
        imu_radius: int = 10,
    ) -> FrameSample:
        index = self.validate_index(index)
        selected_streams = tuple(video_streams or ("stereo_left",))
        video_frames: dict[str, np.ndarray] = {}

        if load_video:
            for stream in selected_streams:
                video_frames[stream] = self.get_video_frame(index, stream)

        depth = self._h5["depth/depth"][index] if load_depth else None
        depth_confidence = self._h5["depth/confidence"][index] if load_depth else None
        full_body_keypoints = self._h5["full_body_mocap/keypoints"][index] if load_mocap else None
        body_quats = self._h5["full_body_mocap/body_quats"][index] if load_mocap else None
        contacts = self._h5["full_body_mocap/contacts"][index] if load_mocap else None
        left_hand_joints = self._h5["hand_mocap/left_joints_3d"][index] if load_mocap else None
        right_hand_joints = self._h5["hand_mocap/right_joints_3d"][index] if load_mocap else None
        imu = self.get_imu_window(index, radius=imu_radius) if load_imu else None

        return FrameSample(
            index=index,
            frame_number=int(self.frame_numbers[index]),
            timestamp_ns=int(self.device_timestamps_ns[index]),
            relative_time_sec=self.frame_time_sec(index),
            active_segment=self.active_segment_for_index(index),
            video_frames=video_frames,
            depth=depth,
            depth_confidence=depth_confidence,
            slam_translation=self._h5["slam/trans_xyz"][index],
            slam_quat_wxyz=self._h5["slam/quat_wxyz"][index],
            full_body_keypoints=full_body_keypoints,
            body_quats=body_quats,
            contacts=contacts,
            left_hand_joints=left_hand_joints,
            right_hand_joints=right_hand_joints,
            imu=imu,
        )

    def iter_samples(
        self,
        step: int = 1,
        start: int = 0,
        stop: int | None = None,
        **kwargs: Any,
    ) -> Iterator[FrameSample]:
        stop = len(self) if stop is None else min(stop, len(self))
        for index in range(start, stop, step):
            yield self.get_frame(index, **kwargs)

