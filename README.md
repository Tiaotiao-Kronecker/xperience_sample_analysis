# Xperience-10M Sample Analysis

This repository contains a compact analysis workspace for the local `xperience-10m-sample` dataset. It includes:

- dataset inspection and schema export tools
- a reusable Python loader for aligned video, depth, SLAM, mocap, IMU, and caption access
- visualization utilities for storyboards, dashboard frames, and GIF previews
- generated analysis artifacts and notes

The raw dataset is not included in this repository. The scripts assume a local copy at:

```text
/DATA/disk0/shared/datasets/xperience-10m-sample
```

## Repository Layout

```text
xperience_sample_analysis/
├── docs/              # analysis notes and loader/visualization docs
├── outputs/           # analysis outputs generated from annotation.hdf5
├── scripts/           # command-line entry points
├── visualizations/    # storyboard, dashboard frames, and GIF preview
└── xperience_sample/  # reusable loader and visualization helpers
```

## Key Findings

- The trimmed sample spans 5821 indexed frames over 291.05 seconds, which is about 20 FPS.
- The HDF5 sample exposes synchronized video, depth, SLAM, IMU, full-body mocap, hand mocap, calibration, and caption data.
- The main captioned task is `Making pour-over coffee`, with 18 aligned segments.
- The sample export is a trimmed subset of a longer raw capture.
- The caption metadata reports `total_frames = 5822`, while the stored frame index range is `0..5820`. Downstream code should treat this as an off-by-one metadata mismatch.

## Quick Start

If you already have the local virtual environment, use it directly:

```bash
/DATA/disk2/wangchen/projects/xperience_sample_analysis/.venv/bin/python \
  /DATA/disk2/wangchen/projects/xperience_sample_analysis/scripts/analyze_xperience_sample.py
```

```bash
/DATA/disk2/wangchen/projects/xperience_sample_analysis/.venv/bin/python \
  /DATA/disk2/wangchen/projects/xperience_sample_analysis/scripts/visualize_xperience_sample.py
```

If you want to recreate the environment elsewhere, install the Python dependencies used by the scripts:

```bash
python -m venv .venv
. .venv/bin/activate
pip install numpy h5py imageio pillow
```

## Scripts

### Analyze The Sample

Generates a compact machine-readable summary, a TSV schema dump, and representative preview images under `outputs/`.

```bash
python scripts/analyze_xperience_sample.py \
  --dataset-dir /DATA/disk0/shared/datasets/xperience-10m-sample \
  --output-dir outputs
```

Main outputs:

- `outputs/summary.json`
- `outputs/annotation_schema.tsv`
- `outputs/camera_midframes.jpg`
- `outputs/depth_midframe.jpg`
- `outputs/slam_topdown.jpg`

### Render Visualizations

Builds a storyboard, several dashboard frames, and an animated GIF under `visualizations/`.

```bash
python scripts/visualize_xperience_sample.py \
  --dataset-dir /DATA/disk0/shared/datasets/xperience-10m-sample \
  --output-dir visualizations
```

Main outputs:

- `visualizations/storyboard.jpg`
- `visualizations/dashboard_frame_0000.jpg`
- `visualizations/dashboard_frame_2910.jpg`
- `visualizations/dashboard_frame_5820.jpg`
- `visualizations/sample_animation.gif`

## Minimal Loader Example

```python
from xperience_sample import XperienceSampleDataset

with XperienceSampleDataset("/DATA/disk0/shared/datasets/xperience-10m-sample") as dataset:
    sample = dataset.get_frame(
        2910,
        video_streams=("stereo_left", "stereo_right", "fisheye_cam1"),
        load_video=True,
        load_depth=True,
        load_mocap=True,
        load_imu=True,
        imu_radius=12,
    )
    print(sample.summary())
```

Returned samples can include:

- synchronized RGB frames from one or more cameras
- depth and confidence maps
- SLAM translation and orientation
- full-body and hand mocap tensors
- a local IMU window around the selected frame
- the active caption segment for the frame

## Notes

- This repository stores analysis code and generated previews, not the 7.3 GiB source dataset.
- Caption segment bounds may mix timestamp-based and frame-based markers. The loader handles both.
- The final caption segment ends with a `frame_...` marker instead of a timestamp, so alignment logic must support both formats.

## Additional Documentation

- `docs/xperience-10m-sample-analysis.md`
- `docs/dataloader-and-visualization.md`
