# hardware_tests

Scripts that need real hardware (camera, robot, PLC) or the GPU. You run them
by hand and watch. pytest does not collect them; unit tests are in `tests/`.

| Script | Needs | Purpose |
|---|---|---|
| `test_GP7_6D_vision_only.py` | camera, GPU (FoundationPose) | GP7 6D vision without PLC or robot. Logs each pose and the PLC arrays it would send, then pose-jitter statistics. `--show` opens a live window. |
| `test_v4_nocontrol.py` | camera | HC10DTP detection and display, no control |
| `test_v4.py` → `test_v5.py` → `test_v6_pi_logging.py` | camera, robot, PLC | Visual-servo iterations that became `pipelines/HC10DTP_morrow_pnp.py`; v6 adds CSV logging |
| `test_no_thread.py` | camera | YOLO on RealSense without threads (latency baseline) |
| `test_standard_yolo.py` | none | Validate a YOLO model and save its metrics |
| `example.py` | webcam | Producer/consumer with multiprocessing, a reference sketch |

```bash
uv run python hardware_tests/test_GP7_6D_vision_only.py -n 20   # stop after 20 poses
uv run python hardware_tests/test_GP7_6D_vision_only.py --show   # live window, Esc or q stops
```

The `--show` window shows the camera image with the YOLO mask (green), the pose as a box with
axes (X red, Y green, Z blue), the tracker status (REGISTERING, TRACKING with the mask IoU, POSE
REJECTED, NO OBJECT) and the translation; depth and mask below. In WSL it opens through WSLg.

Keep the battery still during the run; the spread of poses then shows the jitter.

## Broken

- `test_standard_yolo.py` imports `config.config`, which no longer exists.
- `test_v6_pi_logging.py` imports `src.communication.opcua_device`, now `src.communication.opcua.opcua_client`.
