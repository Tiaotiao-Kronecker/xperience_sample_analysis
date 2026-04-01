# Dataloader And Visualization

## Dataloader

The reusable loader lives in `xperience_sample/dataset.py` and exposes `XperienceSampleDataset`.

It aligns these modalities on the trimmed sample frame index:

- synchronized video streams
- depth and depth confidence
- SLAM translation and orientation
- full-body mocap and hand mocap
- a local IMU window centered around the frame
- caption segment lookup for the current frame

### Minimal Example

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

### Returned Fields

- `index`, `frame_number`, `timestamp_ns`, `relative_time_sec`
- `active_segment`: current caption segment if one matches this frame
- `video_frames`: dict keyed by stream name such as `stereo_left`
- `depth`, `depth_confidence`
- `slam_translation`, `slam_quat_wxyz`
- `full_body_keypoints`, `body_quats`, `contacts`
- `left_hand_joints`, `right_hand_joints`
- `imu`: centered IMU window with `accel_xyz`, `gyro_xyz`, timestamps, and slice bounds

## Visualization

The visualization entry point is `scripts/visualize_xperience_sample.py`.

It generates:

- a storyboard of evenly spaced frames
- a small set of dashboard images with synchronized RGB, depth, confidence, SLAM, and text metrics
- an animated GIF over evenly spaced frames

### Run It

```bash
/DATA/disk2/wangchen/projects/xperience_sample_analysis/.venv/bin/python \
  /DATA/disk2/wangchen/projects/xperience_sample_analysis/scripts/visualize_xperience_sample.py
```

The default output directory is `visualizations/`.

### Output Shape

Each dashboard includes:

- one main RGB camera view
- two secondary synchronized camera views
- depth and confidence maps
- SLAM top-down trajectory with the current position highlighted
- current sub-task, motion stats, and depth/IMU summaries

## Notes

- Caption segments are aligned primarily through the stored device timestamps.
- The final caption segment ends with a `frame_...` marker instead of a timestamp, so the loader handles both timestamp bounds and frame-index bounds.
- The dataloader is intentionally sample-oriented, not batch-oriented. If you want a PyTorch `Dataset`, this class is the right thin wrapper to build on top of.
