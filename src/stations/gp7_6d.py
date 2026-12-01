"""GP7 6D battery pose station: camera -> YOLO segmentation -> FoundationPose -> grasp.

Knows nothing about the PLC. Callers ask for one result with get_6d_pose() and decide
themselves how to trigger it and where to send it.
"""
from dataclasses import dataclass
from queue import Empty
import logging
import time

import numpy as np
from ultralytics import YOLO
from websockets.exceptions import InvalidHandshake

from config.settings import GP7PnPSettings
from config.vectors_matrices import T_CAM_TO_GRIPPER_GP7_ONHAND, ROBOT_Z
from src.communication.ws.client_ws import StreamClientWebSocket
from src.pose_math.pose_process_fn import *
from src.stations.errors import ErrorCode, StationError
from src.utils.logger_helper import log_title
from src.vision.pipeline_workers import SegmentationWorker
from src.vision.realsense_stream import RealSenseStream

logger = logging.getLogger(__name__)


@dataclass
class GraspResult:
    """Grasp in the gripper frame, in plain units. PLC-specific formatting happens elsewhere."""
    pregrasp_m : np.ndarray     # xyz of the pregrasp point
    rotation_deg : np.ndarray   # rx, ry, rz (intrinsic ZYX, Yaskawa convention)
    approach_m : np.ndarray     # approach vector, length = gripper depth


def compute_grasp(
        pose_obj_to_cam : np.ndarray,
        T_cam_to_gripper : np.ndarray,
        robot_z : np.ndarray,
        offset_approach_meter : float,
        gripper_depth : float,
        debug : bool = False
) -> GraspResult:
    """Object pose in camera frame (4x4) -> grasp. Pure maths, no camera or PLC needed."""
    #INPUT POSE --> TRANSFORM TO GRIPPER FRAME
    pose_obj_to_gripper = transform_pose(pose_obj_to_cam, T_cam_to_gripper)
    #GET R MATRIX
    obj_to_gripper_R_matrix = get_rotation_matrix(pose_obj_to_gripper)

    #GET p VECTOR
    pose_position = get_position(pose_obj_to_gripper)

    #GET XYZ AXES
    pose_x_axis = get_x_axis(obj_to_gripper_R_matrix)
    pose_y_axis = get_y_axis(obj_to_gripper_R_matrix)
    pose_z_axis = get_z_axis(obj_to_gripper_R_matrix)
    pose_z_axis = -pose_z_axis #FLIP Z AXIS (NOT SURE WHY THO BUT IT WORKS)

    #GENERATE BEST AXIS TO ALIGN ROBOT Z WITH (MAX DOT PRODUCT)
    pose_axis_to_align, dot_to_align = compare_dot_product(pose_y_axis, pose_x_axis, robot_z)

    #CHECK ALIGNMENT DIRECTION (dot <0 towards, >0 away)
    is_away = dot_to_align >= 0
    if not is_away:
        pose_axis_to_align = -pose_axis_to_align

    #GENERATE RX RY RZ FOR ROBOT in RZRYRX SEQUENCE
    rz, ry, rx = align_axis(robot_z, pose_axis_to_align)
    #CALCULATE PREGRASP POSITION AND APPROACH VECTOR
    pre_grasp_position, approach_vector = pre_grasp_xyz(pose_position, pose_axis_to_align, offset_approach_meter, gripper_depth)

    if debug:
        logger.info("Transformed pose: \n%s", pose_obj_to_gripper)
        log_title(logger, "DOT PRODUCT OF ROBOT Z AND AXES")
        dot_x = np.dot(robot_z,pose_x_axis)
        dot_y = np.dot(robot_z,pose_y_axis)
        dot_z = np.dot(robot_z,pose_z_axis)
        logger.info("dot_BLUE_X: %.2f, dot_GREEN_Y: %.2f, dot_RED_Z: %.2f", dot_x, dot_y, dot_z)
        log_title(logger, "ANGLE TO ROTATE")
        logger.info("RX: %.2f, RY: %.2f, RZ: %.2f", rx,ry,rz)
        log_title(logger, "OBJECT POS, PREGRASP, APPROACH")
        logger.info("OBJECT POS: %s", pose_position)
        logger.info("PREGRASP: %s \nAPPROACH: %s" ,pre_grasp_position, approach_vector)
        log_title(logger,"")
    return GraspResult(
        pregrasp_m=pre_grasp_position,
        rotation_deg=np.array([rx, ry, rz]),
        approach_m=approach_vector,
    )


class GP7PoseStation:
    """Owns the camera, segmentation and pose client. Use as a context manager:

        with GP7PoseStation(settings) as station:
            result = station.get_6d_pose()
    """

    def __init__(self, settings : GP7PnPSettings, T_cam_to_gripper : np.ndarray = T_CAM_TO_GRIPPER_GP7_ONHAND):
        self.settings = settings
        self.T_cam_to_gripper = T_cam_to_gripper
        self.robot_z = ROBOT_Z
        #(name, stop function) of everything started so far, stopped in reverse order
        self._cleanup = []
        self._pose_queue = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False

    def start(self):
        try:
            #REALSENSE THREAD
            cam = self.settings.camera
            rs_stream = RealSenseStream(
                width=cam.width, height=cam.height, fps=cam.fps,
                enable_decimation=cam.enable_decimation,
                enable_spatial=cam.enable_spatial,
                enable_temporal=cam.enable_temporal,
                enable_hole_filling=cam.enable_hole_filling
            )
            rs_stream.start()
            self._cleanup.append(("camera", rs_stream.stop))

            #SEGMENTATION THREAD
            seg = self.settings.segmentation
            segmentor = SegmentationWorker(
                model = YOLO(str(seg.model_path)),
                frame_queue = rs_stream.frame_queue,
                max_queue_size=1,
                conf=seg.conf,
                device=seg.device,
                verbose = False
            )
            segmentor.start()
            self._cleanup.append(("segmentation", lambda: (segmentor.stop(), segmentor.join(timeout=2))))

            #POSE RECEIVER THREAD
            ws_client = StreamClientWebSocket(
                ws_url=self.settings.pose_server.url,
                frame_and_mask_queue=segmentor.mask_queue,
            )
            self._connect_pose_server(ws_client)
            self._cleanup.append(("pose client", ws_client.stop))
            self._pose_queue = ws_client.pose_queue
        except BaseException: #also Ctrl+C during startup, e.g. while retrying the pose server
            self.stop() #don't leave the camera open when a later part fails
            raise

    def stop(self):
        while self._cleanup:
            name, stop = self._cleanup.pop()
            try:
                stop()
            except Exception:
                logger.exception("Failed to stop %s", name)
        self._pose_queue = None

    def _connect_pose_server(self, ws_client : StreamClientWebSocket):
        retries = self.settings.pose_server.connect_retries
        for attempt in range(1, retries + 1):
            try:
                ws_client.start()
                return
            except (OSError, InvalidHandshake) as e: #ConnectionRefusedError, TimeoutError, server rejected upgrade
                logger.warning("Pose server %s not reachable (attempt %d/%d): %s", ws_client.ws_url, attempt, retries, e)
                if attempt < retries:
                    time.sleep(self.settings.pose_server.retry_delay_s)
        raise ConnectionError(f"Could not connect to pose server at {ws_client.ws_url} after {retries} attempts")

    def get_6d_pose(self, timeout_s : float = 0.5) -> GraspResult:
        """One grasp result, or StationError.

        Uses the latest pose streamed by the pose server, which can come from a frame taken
        before this call. Taking a fresh frame per request is a later step.
        """
        if self._pose_queue is None:
            raise StationError(ErrorCode.NOT_READY, "station not started")
        try:
            pose_obj_to_cam = self._pose_queue.get(timeout=timeout_s)
        except Empty:
            raise StationError(ErrorCode.TIMEOUT, f"no pose received within {timeout_s} s") from None

        grasp = self.settings.grasp
        try:
            return compute_grasp(pose_obj_to_cam, self.T_cam_to_gripper, self.robot_z,
                                 grasp.approach_offset_m, grasp.gripper_depth_m, self.settings.debug_pose)
        except Exception as e:
            raise StationError(ErrorCode.COMPUTE_FAILED, str(e)) from e
