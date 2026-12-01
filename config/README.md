# config

Settings shared by the pipelines. New pipelines should use a YAML file plus a pydantic model in
`settings.py`, as GP7 6D does. The Python constant files are the older style.

| File | Used by | Contents |
|---|---|---|
| `gp7_6d.yaml` | `pipelines/GP7_6D_battery_vacuum_pnp.py` | Camera, YOLO model, FoundationPose server URL, PLC, grasp offsets |
| `settings.py` | GP7 6D | pydantic models for the YAML, and `load_settings()` |
| `plc_opcua_nodes.yaml` | every pipeline that uses `PLCVarInterface` | Pipeline variable name → S7 symbolic path in the PLC |
| `common.py` | GP7 cut, tests | Repo root, default camera mode, robot and PLC OPC UA URLs |
| `gp7_cut_config.py` | `pipelines/GP7_cut_battery.py` | Seam search band, ROI per edge, cut offset, PLC/robot on-off switches |
| `vectors_matrices.py` | GP7 cut, GP7 6D | Hand-eye results: camera → gripper (on-hand camera), camera → base (spindle camera), marker tip |
| `d435i_config.py` | `src/vision/realsense_frame.py` | Depth sensor exposure, gain and laser power |

## gp7_6d.yaml and settings.py

Unknown keys are rejected, so a typo fails at start-up instead of being ignored. Relative paths
resolve against the repo root, so the pipeline works from any working directory.

Use `ws://127.0.0.1:8000/ws` for the pose server, not `localhost`. On Windows, `localhost` tries IPv6
`::1` first, and the WSL relay to the docker container hangs on it.

## plc_opcua_nodes.yaml

Each entry maps a name used in Python to an S7 path, `DB.Member.Sub[i]`. Node ids are built as
`ns=<namespace>;s="DB"."Member"."Sub"[i]`; a full id starting with `ns=` is used as is. A pipeline
declares the names it needs as `PLCVar` attributes (`src/communication/opcua/opcua_client.py`), and a
missing name fails at start-up.

## vectors_matrices.py

These come from hand-eye calibration (`src/calibration/`). Re-run it after moving the camera.

## Known issue

`common.py`: `MODEL_PATH` points to a file that no longer exists, and nothing reads it.
