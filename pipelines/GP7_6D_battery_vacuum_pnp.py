from pathlib import Path
import argparse
import sys
import time
import numpy as np
import logging
from enum import IntEnum

from asyncua import ua

from src.communication.opcua.opcua_client import PLCVar, PLCVarInterface, OPCUAClient
from src.stations.errors import ErrorCode, StationError
from src.stations.gp7_6d import GP7PoseStation, GraspResult
from config.common import ROOT_DIR
from config.settings import GP7PnPSettings, load_settings

DEFAULT_CONFIG = ROOT_DIR / "config" / "gp7_6d.yaml"

logger = logging.getLogger(__name__)


class MotionState(IntEnum):
    IDLE = 0
    MOVE_PREGRASP = 1
    MOVE_WRIST = 2
    MOVE_APPROACH = 3
    GRASP = 4
    STATE_5 = 5

class GP7PosePLC(PLCVarInterface):
    """PLC variables this pipeline uses. Names are keys in plc_opcua_nodes.yaml."""
    pregrasp_tcp     = PLCVar(ua.VariantType.Float)
    wrist_rotate_tcp = PLCVar(ua.VariantType.Float)
    approach_tcp     = PLCVar(ua.VariantType.Float)
    state_motion     = PLCVar()
    get_6D_pose_data = PLCVar()

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="GP7 6D battery vacuum pick-and-place")
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG,
                        help="pipeline YAML config, relative paths resolve against the repo root (default: %(default)s)")
    return parser.parse_args(argv)

def check_files(settings : GP7PnPSettings):
    #FAIL EARLY WITH A CLEAR MESSAGE INSTEAD OF DEEP INSIDE A WORKER THREAD
    missing = []
    if not settings.segmentation.model_path.is_file():
        missing.append(f"YOLO model: {settings.segmentation.model_path}")
    if settings.plc.enabled and not settings.plc.node_map.is_file():
        missing.append(f"PLC node map: {settings.plc.node_map}")
    if missing:
        raise FileNotFoundError("Required files not found:\n  " + "\n  ".join(missing))

def to_gp7_plc_arrays(result : GraspResult) -> dict[str, list[float]]:
    """GraspResult -> the 8-element TCPPosition arrays the current GP7 PLC program expects.

    All conventions of this PLC program live here: mm, padding to 8, pregrasp X zeroed,
    only RX used for the wrist (at index 3), approach X/Y zeroed.
    """
    #Pad value
    pre_grasp_position = result.pregrasp_m*1000.0 #Scale to mm
    approach_vector = result.approach_m*1000.0

    pre_grasp_position = np.pad(pre_grasp_position, (0, 8 - len(pre_grasp_position)), mode='constant')
    pre_grasp_position[0] = 0.0

    rx_only = result.rotation_deg[0]
    #gripper_delta_y_compensate = np.sign(rx_only)*GRIPPER_WIDTH/2
    wrist_rotation = np.zeros(8)

    #wrist_rotation[1] = gripper_delta_y_compensate
    wrist_rotation[3] = rx_only

    approach_vector[0] = 0.0 #X to zero
    approach_vector[1] = 0.0 #Y to zero

    approach_vector = np.pad(approach_vector, (0, 8 - len(approach_vector)), mode='constant')
    return {
        "pregrasp": pre_grasp_position.tolist(),
        "wrist_rotation": wrist_rotation.tolist(),
        "approach": approach_vector.tolist(),
    }

def send_to_plc(plc_io : GP7PosePLC, arrays : dict[str, list[float]]):
    if plc_io.get_6D_pose_data:
        plc_io.pregrasp_tcp = arrays["pregrasp"]
        logger.info("PREGRASP SENT")
        plc_io.wrist_rotate_tcp = arrays["wrist_rotation"]
        logger.info("WRIST ROTATION SENT")
        plc_io.approach_tcp = arrays["approach"]

def main(argv=None):
    args = parse_args(argv)
    settings = load_settings(args.config, GP7PnPSettings)
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logger.info("Loaded config: %s", args.config)
    check_files(settings)

    plc_client = None
    exit_code = 0
    try:
        #OPCUA CLIENTS (connect first so a wrong PLC address fails before the camera starts)
        if settings.plc.enabled:
            plc_client = OPCUAClient(settings.plc.url)

            #Python to PLC interface, node ids from yaml
            plc_io = GP7PosePLC(plc_client, settings.plc.node_map)
        else:
            logger.info("PLC connection disabled in config")

        with GP7PoseStation(settings) as station:
            #KEEP MAIN ALIVE
            while True:
                if settings.plc.enabled:
                    raw_state = plc_io.state_motion
                    try:
                        state_motion = MotionState(raw_state)
                    except ValueError: #None when the read failed, or a state this script doesn't know
                        logger.warning("Unreadable or unknown PLC state_motion: %r", raw_state)
                        time.sleep(1)
                        continue

                    match state_motion:
                        case MotionState.IDLE:
                            try:
                                result = station.get_6d_pose(timeout_s=0.5)
                            except StationError as e:
                                if e.code == ErrorCode.TIMEOUT: #no pose yet, ask again
                                    continue
                                logger.exception("6D pose failed: %s", e)
                            else:
                                send_to_plc(plc_io, to_gp7_plc_arrays(result))
                            time.sleep(2)

                time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt triggered...")
    except Exception:
        logger.exception("Pipeline stopped on error")
        exit_code = 1
    finally:
        if plc_client is not None:
            try:
                plc_client.stop_communication()
            except Exception:
                logger.exception("Failed to stop PLC client")
        logger.info("All threads terminated")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
