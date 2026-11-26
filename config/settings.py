from pathlib import Path
from typing import Annotated, TypeVar

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict

from config.common import ROOT_DIR


def resolve_path(path: Path) -> Path:
    """Resolve a relative path against the repo root, so scripts work from any working directory."""
    path = Path(path)
    return path if path.is_absolute() else (ROOT_DIR / path).resolve()


RepoPath = Annotated[Path, AfterValidator(resolve_path)]


class _Settings(BaseModel):
    # Unknown keys raise an error, so a typo in the YAML fails loudly instead of being ignored
    model_config = ConfigDict(extra="forbid", validate_default=True)


class CameraSettings(_Settings):
    width: int = 640
    height: int = 480
    fps: int = 30
    enable_decimation: bool = False
    enable_spatial: bool = True
    enable_temporal: bool = True
    enable_hole_filling: bool = False


class SegmentationSettings(_Settings):
    model_path: RepoPath
    conf: float = 0.6
    device: str = "cuda"


class PoseServerSettings(_Settings):
    url: str = "ws://127.0.0.1:8000/ws"  # not localhost: IPv6 ::1 hangs through the WSL relay
    connect_retries: int = 5
    retry_delay_s: float = 2.0


class PLCSettings(_Settings):
    enabled: bool = False
    url: str = "opc.tcp://192.168.0.1:4840"
    node_map: RepoPath = Path("config/plc_opcua_nodes.yaml")


class GraspSettings(_Settings):
    approach_offset_m: float = 0.120
    gripper_depth_m: float = 0.06


class GP7PnPSettings(_Settings):
    log_level: str = "INFO"
    debug_pose: bool = True
    camera: CameraSettings = CameraSettings()
    segmentation: SegmentationSettings
    pose_server: PoseServerSettings = PoseServerSettings()
    plc: PLCSettings = PLCSettings()
    grasp: GraspSettings = GraspSettings()


SettingsT = TypeVar("SettingsT", bound=BaseModel)


def load_settings(path: Path, model: type[SettingsT]) -> SettingsT:
    path = resolve_path(path)
    with open(path, "r") as f:
        return model.model_validate(yaml.safe_load(f) or {})
