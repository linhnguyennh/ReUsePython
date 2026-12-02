# ReUsePython

Vision-guided robot cells for battery disassembly: a RealSense D435i, YOLO segmentation,
FoundationPose 6D pose estimation, and Yaskawa robots driven through a Siemens PLC over OPC UA.

## Cells

| Pipeline | Robot | Task |
|---|---|---|
| `pipelines/GP7_6D_battery_vacuum_pnp.py` | GP7 | 6D pose of a battery (YOLO mask + FoundationPose), grasp poses sent to the PLC |
| `pipelines/GP7_cut_battery.py` | GP7 at a spindle | Find the casing seam, send the cut line to the PLC |
| `pipelines/HC10DTP_morrow_pnp.py` | HC10DTP | Visual servoing onto a part with YOLO OBB and PD control |

## Folders

| Folder | What it holds |
|---|---|
| [`pipelines/`](pipelines/README.md) | Production entry points, one per robot cell |
| [`config/`](config/README.md) | Camera, PLC, network and per-pipeline settings |
| [`src/`](src/README.md) | The library the pipelines are built from |
| [`assets/`](assets/README.md) | Object meshes for FoundationPose, scaled to real size |
| [`models/`](models/README.md) | YOLO and SAM 2 weights (not in git) |
| [`tests/`](tests/README.md) | pytest unit tests, no hardware needed |
| [`hardware_tests/`](hardware_tests/README.md) | Scripts that need the camera, robot or PLC, run by hand |
| [`playground/`](playground/README.md) | Experiments: edge and seam detection, monocular depth |
| [`template/`](template/README.md) | Skeleton for a new camera pipeline script |

`log/` is written by colcon (ROS 2) when it runs in this folder and is gitignored.

## Setup

Python 3.12 with [uv](https://docs.astral.sh/uv/). PyTorch comes from the CUDA 12.8 index.
Runs on Windows and Linux/WSL (x86_64); FoundationPose is Linux only.

```bash
uv sync                      # create .venv from uv.lock
uv run pytest                # unit tests, no hardware
uv run python pipelines/GP7_6D_battery_vacuum_pnp.py -c config/gp7_6d.yaml
```

- Run scripts from the repo root, so `src`, `config` and `pipelines` import as packages.
- Add dependencies with `uv add <pkg>`. `uv sync` removes anything not in `uv.lock`, including
  packages installed with `uv pip install`.

### FoundationPose (Linux)

FoundationPose runs in-process in this venv; there is no container any more. It needs:

- The FoundationPose checkout at `~/FoundationPose`, with `mycpp` built for Python 3.12 and the
  weights in `~/FoundationPose/weights/`. The checkout must be on `sys.path` to import `estimater`.
- nvdiffrast and pytorch3d, which `uv sync` compiles against the venv's torch. They must build
  with the CUDA 12.8 toolkit, but `/usr/local/cuda` points to 13.x on this machine, so the first
  sync (or any rebuild) needs:

  ```bash
  CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH uv sync --inexact
  ```

  The build takes about 7 minutes.

The code is in [`src/pose_estimation/`](src/pose_estimation/README.md); the checkout path, mesh
and pose checks are set under `pose_estimation:` in `config/gp7_6d.yaml`. The ROS 2 node
`~/ros2_ws/src/reuse_ros/reuse_ros/foundationpose_node.py` uses the same estimator.

### Camera in WSL

The D435i reaches WSL through [usbipd-win](https://github.com/dorssel/usbipd-win):

```powershell
usbipd bind --busid <BUSID>          # once, admin PowerShell
usbipd attach --wsl --busid <BUSID>  # after every replug, normal (non-admin) PowerShell
```

- `attach` must run as the Windows user that owns the WSL distribution. From another account it
  fails with "There are no WSL distributions installed".
- The camera firmware (5.16) needs `pyrealsense2>=2.59`. Older wheels see the device but cannot stream.

## Known issues

- `pipelines/HC10DTP_morrow_pnp.py` loads `./model/morrow_obb_260108_ncnn_model`, which is not in the repo.
- `config/common.py`: `MODEL_PATH` points to a file that no longer exists. Nothing reads it.
- `hardware_tests/test_standard_yolo.py` imports `config.config`, and `hardware_tests/test_v6_pi_logging.py`
  imports `src.communication.opcua_device`. Neither module exists any more.
- `src/scripts/yolo/` and `src/scripts/export.py` use Windows `\` paths, which fail on Linux.
- `.vscode/settings.json` points to a Windows venv in another folder.
