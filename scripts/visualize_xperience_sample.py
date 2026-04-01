#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from xperience_sample import XperienceSampleDataset
from xperience_sample.visualization import build_storyboard, render_frame_dashboard, save_gif


DEFAULT_DATASET_DIR = Path("/DATA/disk0/shared/datasets/xperience-10m-sample")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "visualizations"


def unique_linspace_indices(length: int, count: int) -> list[int]:
    values = np.linspace(0, max(length - 1, 0), num=max(count, 1))
    return sorted({int(round(value)) for value in values})


def run(
    dataset_dir: Path,
    output_dir: Path,
    main_camera: str,
    storyboard_frames: int,
    gif_frames: int,
    dashboard_frames: int,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    with XperienceSampleDataset(dataset_dir) as dataset:
        storyboard_indices = unique_linspace_indices(len(dataset), storyboard_frames)
        dashboard_indices = unique_linspace_indices(len(dataset), dashboard_frames)
        gif_indices = unique_linspace_indices(len(dataset), gif_frames)

        storyboard = build_storyboard(dataset, storyboard_indices, main_camera=main_camera)
        storyboard_path = output_dir / "storyboard.jpg"
        storyboard.save(storyboard_path, quality=92)

        dashboard_paths = []
        gif_images = []
        secondary = tuple(stream for stream in ("stereo_right", "fisheye_cam1") if stream in dataset.stream_names)

        for index in dashboard_indices:
            sample = dataset.get_frame(
                index,
                video_streams=(main_camera, *secondary),
                load_video=True,
                load_depth=True,
                load_mocap=True,
                load_imu=True,
                imu_radius=12,
            )
            dashboard = render_frame_dashboard(dataset, sample, main_camera=main_camera, secondary_cameras=secondary)
            path = output_dir / f"dashboard_frame_{index:04d}.jpg"
            dashboard.save(path, quality=92)
            dashboard_paths.append(str(path))

        for index in gif_indices:
            sample = dataset.get_frame(
                index,
                video_streams=(main_camera, *secondary),
                load_video=True,
                load_depth=True,
                load_mocap=True,
                load_imu=True,
                imu_radius=12,
            )
            dashboard = render_frame_dashboard(dataset, sample, main_camera=main_camera, secondary_cameras=secondary)
            gif_images.append(dashboard.resize((1000, 612), Image.Resampling.LANCZOS))

        gif_path = output_dir / "sample_animation.gif"
        save_gif(gif_images, gif_path, duration_ms=180)

        return {
            "dataset": dataset.summary(),
            "storyboard_indices": storyboard_indices,
            "dashboard_indices": dashboard_indices,
            "gif_indices": gif_indices,
            "storyboard": str(storyboard_path),
            "dashboards": dashboard_paths,
            "gif": str(gif_path),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render visualizations for the Xperience-10M sample dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--main-camera", default="stereo_left")
    parser.add_argument("--storyboard-frames", type=int, default=6)
    parser.add_argument("--dashboard-frames", type=int, default=3)
    parser.add_argument("--gif-frames", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        main_camera=args.main_camera,
        storyboard_frames=args.storyboard_frames,
        gif_frames=args.gif_frames,
        dashboard_frames=args.dashboard_frames,
    )
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
