# ReUsePython

Vision-guided robot cells for battery disassembly: a RealSense D435i, YOLO segmentation,
FoundationPose 6D pose estimation, and Yaskawa robots driven through a Siemens PLC over OPC UA.

## Folder map

| Folder | What it holds |
|---|---|
| [`pipelines/`](pipelines/README.md) | The production entry points, one per robot cell |
| [`config/`](config/README.md) | Camera, PLC, network and per-pipeline settings |
| [`src/`](src/README.md) | The library the pipelines are built from |
| [`assets/`](assets/README.md) | Object meshes for FoundationPose, scaled to real size |
| [`models/`](models/README.md) | Trained YOLO weights and downloaded SAM 2 weights (not in git) |
| [`tests/`](tests/README.md) | pytest unit tests; no hardware needed |
| [`hardware_tests/`](hardware_tests/README.md) | Scripts that need the camera, robot or PLC, run by hand |
| [`playground/`](playground/README.md) | Experiments: edge and seam detection, monocular depth |
| [`template/`](template/README.md) | Skeleton for a new camera pipeline script |

`log/` is not part of the project: colcon (the ROS 2 build tool) writes it when run in this folder.

## Cells

| Pipeline | Robot | Task |
|---|---|---|
| `pipelines/GP7_6D_battery_vacuum_pnp.py` | GP7 | 6D pose of a battery (YOLO mask + FoundationPose), grasp poses sent to the PLC |
| `pipelines/GP7_cut_battery.py` | GP7 at a spindle | Find the casing seam, send the cut line to the PLC |
| `pipelines/HC10DTP_morrow_pnp.py` | HC10DTP | Visual servoing onto a part with YOLO OBB and PD control |

## Setup

Python 3.11 or 3.12, managed with [uv](https://docs.astral.sh/uv/). Works on Windows and on Linux/WSL
(x86_64); PyTorch comes from the CUDA 12.8 index.

```bash
uv sync                      # create .venv from uv.lock
uv run pytest                # unit tests, no hardware
uv run python pipelines/GP7_6D_battery_vacuum_pnp.py -c config/gp7_6d.yaml
```

Run scripts from the repo root, so that `src`, `config` and `pipelines` import as packages.

`uv sync` deletes any package that is not in `uv.lock`. Add dependencies with `uv add <pkg>`, not
`uv pip install`, or the next sync removes them.

### Camera in WSL

The D435i reaches WSL through [usbipd-win](https://github.com/dorssel/usbipd-win):

```powershell
usbipd bind --busid <BUSID>          # once, admin PowerShell
usbipd attach --wsl --busid <BUSID>  # after every replug, normal (non-admin) PowerShell
```

`attach` must run as the Windows user that owns the WSL distribution. Run from an admin account
without one, it fails with "There are no WSL distributions installed". The camera's firmware
(5.16) needs `pyrealsense2>=2.59`; older wheels see the device but cannot stream from it.

### FoundationPose

FoundationPose runs in its own docker container (checkout in `~/FoundationPose`), and the pipelines
talk to it over a websocket (`ws://127.0.0.1:8000/ws`). The server code is in
[`src/foundationpose_server/`](src/foundationpose_server/README.md).

## Known issues

- `config/common.py`: `MODEL_PATH` points to a file that no longer exists. Nothing reads it.
- `pipelines/HC10DTP_morrow_pnp.py` loads `./model/morrow_obb_260108_ncnn_model`, which is not in the repo.
- `hardware_tests/test_standard_yolo.py` imports `config.config`, and `hardware_tests/test_v6_pi_logging.py`
  imports `src.communication.opcua_device`. Neither module exists any more.
- The scripts in `src/scripts/yolo/` and `src/scripts/export.py` use Windows `\` paths, which fail on Linux.
- `.vscode/settings.json` points to a Windows venv in another folder.
