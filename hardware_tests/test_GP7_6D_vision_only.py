"""Vision-only test of the GP7 6D pipeline: RealSense -> YOLO segmentation -> FoundationPose -> grasp.

No PLC and no robot. FoundationPose runs in-process (Linux, ~/FoundationPose checkout).
Each pose is logged together with the TCP arrays the real pipeline would send to the PLC
(dry run), and a summary of pose stability is printed at the end. Keep the battery still
during the run, the spread then shows the pose jitter.

Run from the repo root:
    uv run python hardware_tests/test_GP7_6D_vision_only.py                  # until Ctrl+C
    uv run python hardware_tests/test_GP7_6D_vision_only.py -n 20            # stop after 20 poses
    uv run python hardware_tests/test_GP7_6D_vision_only.py --show           # with a live window (Esc/q closes)
    uv run python hardware_tests/test_GP7_6D_vision_only.py --mesh assets/eas_cylindrical/eas_cylindrical.obj --period 0.5

Not a pytest file: it needs the camera and GPU. pytest only collects tests/.
"""
from contextlib import nullcontext
from pathlib import Path
import argparse
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config.common import ROOT_DIR
from config.settings import GP7PnPSettings, load_settings
from pipelines.GP7_6D_battery_vacuum_pnp import to_gp7_plc_arrays
from src.stations.errors import ErrorCode, StationError
from src.pose_estimation.viewer import PoseViewer
from src.stations.gp7_6d import GP7PoseStation, GraspResult
from src.utils.logger_helper import log_title

DEFAULT_CONFIG = ROOT_DIR / "config" / "gp7_6d.yaml"

logger = logging.getLogger("vision_only")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="GP7 6D vision-only test (no PLC, no robot)")
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG,
                        help="pipeline YAML config (default: %(default)s)")
    parser.add_argument("-n", "--num-poses", type=int, default=0,
                        help="stop after this many poses, 0 = run until Ctrl+C (default: %(default)s)")
    parser.add_argument("--period", type=float, default=1.0,
                        help="seconds to wait after each pose (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=0.5,
                        help="seconds to wait for a pose per request (default: %(default)s)")
    parser.add_argument("--startup-timeout", type=float, default=60.0,
                        help="fail if no first pose arrives within this many seconds of the station starting "
                             "(default: %(default)s)")
    parser.add_argument("--mesh", type=Path, help="override pose_estimation.mesh_file from the config (mesh in mm)")
    parser.add_argument("--device", help="override segmentation.device from the config, e.g. cpu")
    parser.add_argument("--quiet-pose", action="store_true",
                        help="turn off the station's per-pose debug log (debug_pose)")
    parser.add_argument("--show", action="store_true",
                        help="live window: camera image with YOLO mask, pose box and axes, status; "
                             "depth and mask below. Esc or q closes it and stops the test")
    return parser.parse_args(argv)


def build_settings(args) -> GP7PnPSettings:
    settings = load_settings(args.config, GP7PnPSettings)
    settings.plc.enabled = False  # never connect to the PLC here, whatever the config says
    if args.mesh:
        settings.pose_estimation.mesh_file = args.mesh.expanduser().resolve()
    if args.device:
        settings.segmentation.device = args.device
    if args.quiet_pose:
        settings.debug_pose = False
    return settings


class WindowClosed(Exception):
    pass


def wait(seconds : float, viewer : PoseViewer | None):
    """time.sleep that keeps the window responsive."""
    if viewer is None:
        time.sleep(seconds)
        return
    end = time.monotonic() + seconds
    while True:
        if not viewer.pump():
            raise WindowClosed
        if time.monotonic() >= end:
            return


def get_pose(station : GP7PoseStation, timeout_s : float, viewer : PoseViewer | None) -> GraspResult:
    """station.get_6d_pose(timeout_s), keeping the window responsive while waiting."""
    if viewer is None:
        return station.get_6d_pose(timeout_s=timeout_s)
    end = time.monotonic() + timeout_s
    while True:
        try:
            return station.get_6d_pose(timeout_s=0)
        except StationError as e:
            if e.code != ErrorCode.TIMEOUT or time.monotonic() >= end:
                raise
        if not viewer.pump():
            raise WindowClosed


def log_result(index : int, result : GraspResult, dt_s : float | None):
    arrays = to_gp7_plc_arrays(result)
    since_last = f"{dt_s:.2f} s since last" if dt_s is not None else "first pose"
    log_title(logger, f" POSE {index} ({since_last}) ")
    logger.info("pregrasp [m]   : %s", np.round(result.pregrasp_m, 4))
    logger.info("rotation [deg] : %s", np.round(result.rotation_deg, 2))
    logger.info("approach [m]   : %s", np.round(result.approach_m, 4))
    logger.info("PLC dry run -> pregrasp_tcp     %s", np.round(arrays["pregrasp"], 1))
    logger.info("PLC dry run -> wrist_rotate_tcp %s", np.round(arrays["wrist_rotation"], 2))
    logger.info("PLC dry run -> approach_tcp     %s", np.round(arrays["approach"], 1))


def log_summary(results : list[GraspResult], timeouts : int, errors : int, elapsed_s : float):
    log_title(logger, " SUMMARY ")
    logger.info("poses: %d, timeouts: %d, errors: %d, run time: %.1f s", len(results), timeouts, errors, elapsed_s)
    if len(results) < 2:
        return
    pregrasp = np.array([r.pregrasp_m for r in results]) * 1000.0  # mm
    rotation = np.array([r.rotation_deg for r in results])
    logger.info("pregrasp mean [mm]  : %s", np.round(pregrasp.mean(axis=0), 1))
    logger.info("pregrasp std  [mm]  : %s", np.round(pregrasp.std(axis=0), 2))
    logger.info("pregrasp range [mm] : %s", np.round(np.ptp(pregrasp, axis=0), 2))
    logger.info("rotation mean [deg] : %s", np.round(rotation.mean(axis=0), 2))
    logger.info("rotation std  [deg] : %s", np.round(rotation.std(axis=0), 2))
    logger.info("rotation range [deg]: %s", np.round(np.ptp(rotation, axis=0), 2))


def main(argv=None):
    args = parse_args(argv)
    settings = build_settings(args)
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logger.info("Loaded config: %s (PLC disabled for this test)", args.config)
    logger.info("Mesh: %s, YOLO device: %s", settings.pose_estimation.mesh_file, settings.segmentation.device)

    if not settings.segmentation.model_path.is_file():
        logger.error("YOLO model not found: %s", settings.segmentation.model_path)
        return 1
    if args.show and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        logger.error("--show needs a display (DISPLAY/WAYLAND_DISPLAY not set)")  # Qt would abort the process
        return 1

    results : list[GraspResult] = []
    timeouts = errors = 0
    start = time.monotonic()
    last_pose_t = None
    exit_code = 0
    try:
        with GP7PoseStation(settings, publish_views=args.show) as station, \
                (PoseViewer(station.views, station.draw_pose) if args.show else nullcontext()) as viewer:
            logger.info("Station started, waiting for poses (%s to stop)", "Esc/q in the window or Ctrl+C" if viewer else "Ctrl+C")
            start = time.monotonic()  # loading FoundationPose does not count towards --startup-timeout
            while args.num_poses == 0 or len(results) < args.num_poses:
                try:
                    result = get_pose(station, args.timeout, viewer)
                except StationError as e:
                    if e.code != ErrorCode.TIMEOUT:
                        errors += 1
                        logger.error("6D pose failed: %s", e)
                        continue
                    timeouts += 1
                    if not results and time.monotonic() - start > args.startup_timeout:
                        logger.error("No pose within %.0f s. Is the battery in view (YOLO conf %.2f)? "
                                     "Poses are also dropped when they do not match the mask (min_mask_iou).", args.startup_timeout, settings.segmentation.conf)
                        exit_code = 1
                        break
                    continue

                now = time.monotonic()
                results.append(result)
                log_result(len(results), result, None if last_pose_t is None else now - last_pose_t)
                last_pose_t = now
                wait(args.period, viewer)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt, stopping...")
    except WindowClosed:
        logger.info("Window closed, stopping...")
    except Exception:
        logger.exception("Vision test stopped on error")
        exit_code = 1

    log_summary(results, timeouts, errors, time.monotonic() - start)
    if not results and exit_code == 0:
        exit_code = 1  # interrupted before any pose arrived
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
