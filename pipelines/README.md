# pipelines

The production entry points, one per robot cell. Each one runs a loop: camera → vision → result
written to the PLC over OPC UA. The PLC program moves the robot.

Run from the repo root.

## GP7_6D_battery_vacuum_pnp.py

GP7 vacuum pick-and-place of a battery using its full 6D pose.

```bash
uv run python pipelines/GP7_6D_battery_vacuum_pnp.py -c config/gp7_6d.yaml
```

- Settings come from [`config/gp7_6d.yaml`](../config/gp7_6d.yaml), validated by `config/settings.py`.
- Vision is `src/stations/gp7_6d.py` (`GP7PoseStation`): YOLO segmentation → FoundationPose
  (in-process, Linux only) → grasp poses. Loading FoundationPose takes a few seconds at start-up.
- When the PLC's `state_motion` is `IDLE`, the pipeline asks the station for a pose and writes three
  TCP arrays: pre-grasp, wrist rotation and approach. `to_gp7_plc_arrays` holds every convention of
  the PLC program: mm, padding to 8 values, which axes are zeroed.
- `plc.enabled: false` runs vision only. `hardware_tests/test_GP7_6D_vision_only.py` does the same
  with logging and pose-jitter statistics.

## GP7_cut_battery.py

GP7 cutting a battery casing at a fixed spindle.

```bash
uv run python pipelines/GP7_cut_battery.py
```

- Settings: `config/gp7_cut_config.py` (search band, ROI per edge, cut offset, PLC/robot switches),
  `config/common.py` (camera, URLs) and `config/vectors_matrices.py` (camera-to-base rotation, marker tip).
- Finds the horizontal seam in an ROI with a Sobel profile (`src/vision/seam_detect.py`), lifts its
  endpoints to 3D with depth, and smooths the seam row over frames.
- When the PLC sets `bFindEdge`, it writes two vectors in robot base coordinates: `point_to_marker`
  (cut-line end → marker tip) and `right_to_left` (along the cut line).
- Keys: `m` switches between long-edge and short-edge ROI, `q`/Esc quits.

## HC10DTP_morrow_pnp.py

HC10DTP visual servoing onto a part. YOLO oriented boxes (OBB) give the target. A PD controller
(`src/vision/visual_controller.py`) steps the robot until the error stays under 5 mm for 2 s.

```bash
uv run python pipelines/HC10DTP_morrow_pnp.py
```

- Gains, deadband and loop rate are constants at the top of `main()`. The PLC and robot URLs are
  hard-coded there too, not taken from `config/`.
- Each run logs control data as CSV to `logs/session_<timestamp>/`.
- The model path `./model/morrow_obb_260108_ncnn_model` is not in the repo; point it at your export.
- This is the finished version of `hardware_tests/test_v4.py` → `test_v6_pi_logging.py`.
