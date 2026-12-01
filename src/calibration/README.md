# src/calibration

Camera calibration with a ChArUco board (7x5 squares, 30 mm squares, 22 mm markers, `DICT_4X4_250`).
Measure the printed square size with calipers and enter it at the top of each script.

| File | Purpose |
|---|---|
| `intrinsic_calib_script_claude.py` | Camera intrinsics and distortion from board images |
| `extrinsic_calib_script_claude.py` | Hand-eye calibration, eye-in-hand or eye-to-hand, using Yaskawa pendant poses |
| `test_charuco_detection.py` | Live check that the board is detected (4x3 test board) |
| `charuco_marker.py` | Live pose of a single ArUco marker (id 2, 22 mm) |
| `yaskawa_to_matrix.py` | Pendant readout (x, y, z mm; Rx, Ry, Rz deg) → 4x4 transform, ZYX convention |

## Intrinsics

```bash
python src/calibration/intrinsic_calib_script_claude.py all      # capture, calibrate, verify
```

Images go to `GP7_intrinsic_images/` in the working directory.

## Hand-eye

```bash
python src/calibration/extrinsic_calib_script_claude.py                # lists commands and workflows
python src/calibration/extrinsic_calib_script_claude.py verify_euler   # 1. check the pendant angle convention
python src/calibration/extrinsic_calib_script_claude.py interactive    # 2. capture and type in poses
python src/calibration/extrinsic_calib_script_claude.py calibrate_json # 3. eye-in-hand (calibrate_e2h_json: eye-to-hand)
python src/calibration/extrinsic_calib_script_claude.py verify_live    # 4. check live
```

For eye-to-hand, the board is mounted on the TCP. Copy the result into `config/vectors_matrices.py`.
