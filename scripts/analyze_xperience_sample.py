#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


DEFAULT_DATASET_DIR = Path("/DATA/disk0/shared/datasets/xperience-10m-sample")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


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


def bytes_to_gib(size_bytes: int) -> float:
    return size_bytes / (1024 ** 3)


def collect_file_inventory(dataset_dir: Path) -> list[dict[str, Any]]:
    files = []
    for path in sorted(p for p in dataset_dir.iterdir() if p.is_file()):
        size_bytes = path.stat().st_size
        files.append(
            {
                "name": path.name,
                "size_bytes": size_bytes,
                "size_gib": round(bytes_to_gib(size_bytes), 3),
            }
        )
    return files


def collect_hdf5_schema(handle: h5py.File) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    def visit(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            entries.append(
                {
                    "kind": "dataset",
                    "name": name,
                    "shape": list(obj.shape),
                    "dtype": str(obj.dtype),
                }
            )
        else:
            entries.append({"kind": "group", "name": name})

    handle.visititems(visit)
    return entries


def summarize_caption(raw_caption: str) -> dict[str, Any]:
    caption = json.loads(raw_caption)
    segments = caption.get("segments", [])
    return {
        "main_task": caption.get("config", {}).get("Main Task"),
        "total_frames_config": caption.get("config", {}).get("total_frames"),
        "total_tokens": caption.get("config", {}).get("total_tokens"),
        "segment_count": len(segments),
        "subtasks": [segment.get("Sub Task") for segment in segments],
        "first_segment": {
            "segment_id": segments[0].get("segment_id"),
            "sub_task": segments[0].get("Sub Task"),
        }
        if segments
        else None,
        "last_segment": {
            "segment_id": segments[-1].get("segment_id"),
            "sub_task": segments[-1].get("Sub Task"),
        }
        if segments
        else None,
    }


def summarize_health_report(raw_health_report: str) -> dict[str, Any] | None:
    if not raw_health_report:
        return None

    report = json.loads(raw_health_report)
    recordings = report.get("recordings", [])
    if not recordings:
        return None

    recording = recordings[0]
    mjpeg = recording.get("mjpeg_corruption", {})
    frame_drops = recording.get("frame_drops", {})
    return {
        "generated_at": report.get("generated_at"),
        "root": report.get("root"),
        "raw_recording_duration_sec": mjpeg.get("duration_sec"),
        "raw_recording_total_frames": mjpeg.get("total_frames"),
        "cam_expected_fps": frame_drops.get("cam", {}).get("expected_fps"),
        "imu_expected_hz": frame_drops.get("imu", {}).get("expected_fps"),
        "file_integrity_complete": recording.get("file_integrity", {}).get("complete"),
    }


def summarize_hdf5(hdf5_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with h5py.File(hdf5_path, "r") as handle:
        schema = collect_hdf5_schema(handle)

        metadata = {key: decode_scalar(value[()]) for key, value in handle["metadata"].items()}
        caption_summary = summarize_caption(decode_scalar(handle["caption"][()]))
        health_report_summary = summarize_health_report(metadata.get("health_report", ""))

        video_length_sec = float(handle["video/length_sec"][()])
        frame_count = int(handle["video/frame_number"].shape[0])
        imu_samples = int(handle["imu/accel_xyz"].shape[0])
        frame_numbers = handle["video/frame_number"][:]
        timestamps = [decode_scalar(handle["video/device_timestamp"][0]), decode_scalar(handle["video/device_timestamp"][-1])]
        slam_trans = handle["slam/trans_xyz"][:]
        point_cloud = handle["slam/point_cloud"][:]
        depth = handle["depth/depth"]
        depth_confidence = handle["depth/confidence"]

        summary = {
            "root_groups": list(handle.keys()),
            "frame_count": frame_count,
            "frame_range": [int(frame_numbers[0]), int(frame_numbers[-1])],
            "video_length_sec": round(video_length_sec, 3),
            "effective_video_fps": round(frame_count / video_length_sec, 3),
            "device_timestamps": timestamps,
            "imu_samples": imu_samples,
            "effective_imu_hz": round(imu_samples / video_length_sec, 3),
            "caption": caption_summary,
            "metadata": {
                "body_height_m": metadata.get("body_height"),
                "device_id": metadata.get("device_id"),
                "device_version": metadata.get("device_version"),
                "time_created": metadata.get("time_created"),
            },
            "health_report": health_report_summary,
            "depth": {
                "shape": list(depth.shape),
                "confidence_shape": list(depth_confidence.shape),
                "depth_min": round(float(handle["depth/depth_min"][()]), 6),
                "depth_max": round(float(handle["depth/depth_max"][()]), 6),
                "depth_scale": float(handle["depth/scale"][()]),
                "mid_frame_valid_depth_min": round(float(np.min(depth[frame_count // 2][depth[frame_count // 2] > 0])), 6),
                "mid_frame_valid_depth_max": round(float(np.max(depth[frame_count // 2][depth[frame_count // 2] > 0])), 6),
            },
            "slam": {
                "trajectory_shape": list(slam_trans.shape),
                "point_cloud_shape": list(point_cloud.shape),
                "trajectory_min_xyz": np.min(slam_trans, axis=0).round(6).tolist(),
                "trajectory_max_xyz": np.max(slam_trans, axis=0).round(6).tolist(),
            },
            "full_body_mocap": {
                "keypoints_shape": list(handle["full_body_mocap/keypoints"].shape),
                "body_quats_shape": list(handle["full_body_mocap/body_quats"].shape),
                "contacts_shape": list(handle["full_body_mocap/contacts"].shape),
            },
            "hand_mocap": {
                "left_joints_shape": list(handle["hand_mocap/left_joints_3d"].shape),
                "right_joints_shape": list(handle["hand_mocap/right_joints_3d"].shape),
            },
        }

    return summary, schema


def collect_video_metadata(dataset_dir: Path) -> list[dict[str, Any]]:
    videos = []
    for path in sorted(dataset_dir.glob("*.mp4")):
        meta = iio.immeta(path)
        videos.append(
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "size_gib": round(bytes_to_gib(path.stat().st_size), 3),
                "fps": meta.get("fps"),
                "duration_sec": meta.get("duration"),
                "codec": meta.get("codec"),
                "resolution": [int(meta["size"][1]), int(meta["size"][0])] if "size" in meta else None,
            }
        )
    return videos


def add_label(image: Image.Image, label: str) -> Image.Image:
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    text_bbox = draw.textbbox((0, 0), label, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    x0 = 10
    y0 = 10
    draw.rectangle((x0 - 4, y0 - 4, x0 + text_width + 4, y0 + text_height + 4), fill=(0, 0, 0))
    draw.text((x0, y0), label, fill=(255, 255, 255), font=font)
    return image


def build_camera_contact_sheet(dataset_dir: Path, frame_index: int, output_path: Path) -> None:
    cell_size = (420, 315)
    columns = 3
    padding = 16
    title_height = 28
    videos = sorted(dataset_dir.glob("*.mp4"))
    rows = int(np.ceil(len(videos) / columns))

    canvas = Image.new(
        "RGB",
        (
            columns * cell_size[0] + (columns + 1) * padding,
            rows * (cell_size[1] + title_height) + (rows + 1) * padding,
        ),
        color=(18, 20, 24),
    )

    for index, path in enumerate(videos):
        row = index // columns
        column = index % columns
        frame = iio.imread(path, index=frame_index)
        image = Image.fromarray(frame).convert("RGB")
        image = ImageOps.contain(image, cell_size)
        labeled = Image.new("RGB", cell_size, color=(30, 34, 40))
        offset = ((cell_size[0] - image.width) // 2, (cell_size[1] - image.height) // 2)
        labeled.paste(image, offset)
        add_label(labeled, path.name)

        x = padding + column * (cell_size[0] + padding)
        y = padding + row * (cell_size[1] + title_height + padding)
        canvas.paste(labeled, (x, y + title_height))

        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        draw.text((x, y), f"frame {frame_index}", fill=(220, 220, 220), font=font)

    canvas.save(output_path, quality=90)


def build_depth_preview(hdf5_path: Path, frame_index: int, output_path: Path) -> None:
    with h5py.File(hdf5_path, "r") as handle:
        depth = handle["depth/depth"][frame_index]
        confidence = handle["depth/confidence"][frame_index]

    valid = depth > 0
    normalized_depth = np.zeros_like(depth, dtype=np.uint8)
    if np.any(valid):
        valid_depth = depth[valid]
        low = float(np.min(valid_depth))
        high = float(np.max(valid_depth))
        scaled = np.clip((depth - low) / max(high - low, 1e-6), 0, 1)
        normalized_depth = (scaled * 255).astype(np.uint8)

    depth_image = Image.fromarray(normalized_depth, mode="L").resize((512, 512), Image.Resampling.NEAREST)
    depth_image = ImageOps.colorize(depth_image, black="#0b132b", white="#f9c74f")

    confidence_scaled = confidence.astype(np.float32)
    confidence_scaled -= confidence_scaled.min()
    if confidence_scaled.max() > 0:
        confidence_scaled /= confidence_scaled.max()
    confidence_image = Image.fromarray((confidence_scaled * 255).astype(np.uint8), mode="L")
    confidence_image = confidence_image.resize((512, 512), Image.Resampling.NEAREST)
    confidence_image = ImageOps.colorize(confidence_image, black="#081c15", white="#95d5b2")

    canvas = Image.new("RGB", (1064, 560), color=(18, 20, 24))
    canvas.paste(add_label(depth_image, f"depth frame {frame_index}"), (16, 24))
    canvas.paste(add_label(confidence_image, f"confidence frame {frame_index}"), (536, 24))
    canvas.save(output_path, quality=90)


def project_points(points: np.ndarray, canvas_size: tuple[int, int], percentiles: tuple[float, float]) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.int32)

    low, high = np.percentile(points, percentiles, axis=0)
    clipped = np.clip(points, low, high)
    span = np.maximum(high - low, 1e-6)
    normalized = (clipped - low) / span
    width, height = canvas_size
    projected = np.empty_like(normalized)
    projected[:, 0] = normalized[:, 0] * (width - 1)
    projected[:, 1] = (1.0 - normalized[:, 1]) * (height - 1)
    return projected.astype(np.int32)


def build_slam_preview(hdf5_path: Path, output_path: Path) -> None:
    with h5py.File(hdf5_path, "r") as handle:
        point_cloud = handle["slam/point_cloud"][:]
        trajectory = handle["slam/trans_xyz"][:]

    point_cloud_xz = point_cloud[:, [0, 2]]
    trajectory_xz = trajectory[:, [0, 2]]

    drawing_size = (900, 600)
    margin = 32
    point_cloud_xy = project_points(point_cloud_xz, drawing_size, (1, 99))
    trajectory_xy = project_points(trajectory_xz, drawing_size, (1, 99))

    canvas = Image.new("RGB", (drawing_size[0] + 2 * margin, drawing_size[1] + 2 * margin), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    for x, y in point_cloud_xy:
        draw.point((x + margin, y + margin), fill=(90, 96, 110))

    if len(trajectory_xy) > 1:
        trajectory_points = [(int(x + margin), int(y + margin)) for x, y in trajectory_xy]
        draw.line(trajectory_points, fill=(240, 181, 40), width=3)
        start_x, start_y = trajectory_points[0]
        end_x, end_y = trajectory_points[-1]
        draw.ellipse((start_x - 5, start_y - 5, start_x + 5, start_y + 5), fill=(60, 180, 75))
        draw.ellipse((end_x - 5, end_y - 5, end_x + 5, end_y + 5), fill=(220, 50, 47))

    add_label(canvas, "SLAM top-down view (x/z), clipped to 1st-99th percentiles")
    canvas.save(output_path, quality=90)


def write_schema(schema: list[dict[str, Any]], output_path: Path) -> None:
    lines = ["kind\tname\tshape\tdtype"]
    for entry in schema:
        lines.append(
            "\t".join(
                [
                    entry["kind"],
                    entry["name"],
                    json.dumps(entry.get("shape", [])),
                    entry.get("dtype", ""),
                ]
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    dataset_dir = dataset_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    hdf5_path = dataset_dir / "annotation.hdf5"
    summary, schema = summarize_hdf5(hdf5_path)
    summary["dataset_dir"] = str(dataset_dir)
    summary["files"] = collect_file_inventory(dataset_dir)
    summary["videos"] = collect_video_metadata(dataset_dir)
    summary["dataset_size_gib"] = round(sum(file["size_bytes"] for file in summary["files"]) / (1024 ** 3), 3)
    summary["schema_entry_count"] = len(schema)

    frame_index = summary["frame_count"] // 2
    summary["preview_frame_index"] = frame_index
    health_report = summary.get("health_report") or {}
    raw_frames = health_report.get("raw_recording_total_frames")
    if raw_frames:
        summary["sample_vs_raw_frame_ratio"] = round(summary["frame_count"] / raw_frames, 4)

    summary_path = output_dir / "summary.json"
    schema_path = output_dir / "annotation_schema.tsv"
    camera_preview_path = output_dir / "camera_midframes.jpg"
    depth_preview_path = output_dir / "depth_midframe.jpg"
    slam_preview_path = output_dir / "slam_topdown.jpg"

    build_camera_contact_sheet(dataset_dir, frame_index, camera_preview_path)
    build_depth_preview(hdf5_path, frame_index, depth_preview_path)
    build_slam_preview(hdf5_path, slam_preview_path)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_schema(schema, schema_path)

    return {
        "summary": str(summary_path),
        "schema": str(schema_path),
        "camera_preview": str(camera_preview_path),
        "depth_preview": str(depth_preview_path),
        "slam_preview": str(slam_preview_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the Xperience-10M sample dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run(args.dataset_dir, args.output_dir)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
