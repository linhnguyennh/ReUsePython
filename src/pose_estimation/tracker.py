"""FoundationPose 6D pose estimation, in-process.

PoseTracker holds the per-frame logic: register when a mask appears, then track. When the mask
disappears (object left the view), forget the object and register again next time it is back.

Every pose is checked against the YOLO mask of its own frame (IoU of the mesh outline drawn at
the pose vs the mask). Below min_mask_iou the pose is dropped; after max_bad_frames drops in a
row the object is registered again. This catches tracking that silently lost the object, e.g.
when it moved during the ~5 s registration. Same logic as the ROS 2 node
~/ros2_ws/src/reuse_ros/reuse_ros/foundationpose_node.py.

PoseEstimationWorker runs a PoseTracker on a thread, fed by SegmentationWorker.mask_queue.
Optionally it also reports every pose and status to a ViewFeed for the live window (viewer.py).
"""
from pathlib import Path
import contextlib
from queue import Empty, Queue
import logging
import sys
import threading
import time

import cv2
import numpy as np

from src.pose_estimation.viewer import ViewFeed
from src.utils.queue_helper import put_latest

logger = logging.getLogger(__name__)


def load_estimator(fp_dir: Path, mesh_file: Path, mesh_scale: float = 0.001,
                   est_refine_iter: int = 5, track_refine_iter: int = 2):
    """Create a FoundationPoseEstimator from the FoundationPose checkout in `fp_dir`.

    FoundationPose is not a package: it imports its own modules from its folder, so that folder
    goes on sys.path. Loading the weights takes a few seconds.
    """
    fp_dir, mesh_file = Path(fp_dir), Path(mesh_file)
    if not (fp_dir / "estimater.py").is_file():
        raise FileNotFoundError(f"Not a FoundationPose checkout: {fp_dir}")
    if not mesh_file.is_file():
        raise FileNotFoundError(f"Mesh not found: {mesh_file}")
    if str(fp_dir) not in sys.path:
        sys.path.append(str(fp_dir))
    try:  # FoundationPose's Utils.py swallows this error and fails much later with "'NoneType' has no attribute"
        import mycpp.build.mycpp  # noqa: F401
    except ImportError as e:
        raise ImportError(
            f"mycpp for Python {sys.version_info.major}.{sys.version_info.minor} not found in "
            f"{fp_dir}/mycpp/build ({e})") from e
    from src.pose_estimation.foundationpose_class import FoundationPoseEstimator

    t0 = time.perf_counter()
    estimator = FoundationPoseEstimator(
        mesh_file=str(mesh_file),
        est_refine_iter=est_refine_iter,
        track_refine_iter=track_refine_iter,
        mesh_scale=mesh_scale,
    )
    logger.info("FoundationPose ready with %s (%.1f s)", mesh_file.name, time.perf_counter() - t0)
    return estimator


def intrinsics_to_K(intrinsics) -> np.ndarray:
    """pyrealsense2 intrinsics -> 3x3 camera matrix."""
    return np.array([
        [intrinsics.fx, 0, intrinsics.ppx],
        [0, intrinsics.fy, intrinsics.ppy],
        [0, 0, 1],
    ], dtype=np.float64)


def mask_iou(vertices: np.ndarray, pose: np.ndarray, mask: np.ndarray, K: np.ndarray) -> float:
    """IoU of the mesh outline at `pose` (object in camera frame, metres) with the boolean `mask`.

    The outline is the convex hull of the projected vertices: exact for a convex object like the
    battery cell, and segment_object already turns the YOLO mask into a convex hull too.
    """
    v = vertices @ pose[:3, :3].T + pose[:3, 3]
    if (v[:, 2] <= 1e-3).any():  # part of the object behind the camera: certainly wrong
        return 0.0
    uv = (v[:, :2] / v[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    uv = np.clip(uv, -1e4, 1e4).round().astype(np.int32)  # keep far-off points cv2-safe
    drawn = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(drawn, cv2.convexHull(uv), 1)
    drawn = drawn.astype(bool)
    union = np.count_nonzero(drawn | mask)
    return np.count_nonzero(drawn & mask) / union if union else 0.0


class PoseTracker:
    """Turns (rgb, depth, mask) frames into checked object poses. Not thread-safe; one caller.

    `estimator` is a FoundationPoseEstimator, or anything with register/track/reset/initialized
    and mesh.vertices.
    """

    def __init__(self, estimator, min_mask_pixels: int = 300, min_mask_iou: float = 0.6, max_bad_frames: int = 3):
        self.estimator = estimator
        self.min_mask_pixels = min_mask_pixels
        self.min_mask_iou = min_mask_iou
        self.max_bad_frames = max_bad_frames
        self.status = "WAITING FOR FRAMES"
        self._bad_frames = 0

    def reset(self):
        self.estimator.reset()
        self._bad_frames = 0

    def will_register(self, mask: np.ndarray) -> bool:
        """True if update() with this mask would run the slow (~5 s) registration."""
        return not self.estimator.initialized and np.count_nonzero(mask > 0) >= self.min_mask_pixels

    def update(self, rgb: np.ndarray, depth_mm: np.ndarray, mask: np.ndarray, K: np.ndarray) -> np.ndarray | None:
        """One frame in, the object pose in the camera frame (4x4, metres) out, or None.

        rgb: (H, W, 3) uint8 in RGB order. depth_mm: (H, W) depth aligned to colour, in mm.
        mask: (H, W), object where > 0.
        """
        mask = mask > 0
        if np.count_nonzero(mask) < self.min_mask_pixels:
            if self.estimator.initialized:
                logger.info("Object lost, will register again when it is back")
            self.reset()
            self.status = "NO OBJECT"
            return None

        if not self.estimator.initialized:
            self.status = "REGISTERING"
            t0 = time.perf_counter()
            pose = self.estimator.register(rgb, depth_mm, mask, K)
            logger.info("Registered in %.2f s", time.perf_counter() - t0)
        else:
            pose = self.estimator.track(rgb, depth_mm, K)

        if pose is None or not np.isfinite(pose).all():
            logger.warning("Invalid pose (None/NaN/inf), registering again")
            self.reset()
            self.status = "INVALID POSE"
            return None

        iou = mask_iou(self.estimator.mesh.vertices, pose, mask, K)
        if iou < self.min_mask_iou:
            self._bad_frames += 1
            self.status = f"POSE REJECTED (IoU {iou:.2f})"
            if self._bad_frames >= self.max_bad_frames:
                logger.warning("Pose does not match the mask for %d frames (IoU %.2f < %.2f), registering again",
                               self._bad_frames, iou, self.min_mask_iou)
                self.reset()
            return None

        self._bad_frames = 0
        self.status = f"TRACKING (IoU {iou:.2f})"
        return pose


class PoseEstimationWorker(threading.Thread):
    """Runs a PoseTracker on the newest (color_frame, depth_frame, mask) from SegmentationWorker.

    Frames are pyrealsense2 frames: colour in BGR, depth aligned to colour in raw units.
    Accepted poses go to pose_queue (newest only). A slow registration drops frames instead of
    building a backlog, because the input queue only holds the newest frame.

    With a `view_feed`, the pose (None if rejected) and tracker status of every processed frame go
    there too, and status REGISTERING before each registration, for the live window.

    `gpu_lock`, if given, is held during each update. Share it with the SegmentationWorker so YOLO
    and FoundationPose take turns: overlapping, both take several times longer than alone.
    """

    def __init__(self, tracker: PoseTracker, frame_and_mask_queue: Queue, K: np.ndarray,
                 depth_scale: float, max_queue_size: int = 1, view_feed: ViewFeed | None = None,
                 gpu_lock=None):
        super().__init__(daemon=True, name="pose_estimation")
        self.tracker = tracker
        self.K = K
        self._depth_to_mm = depth_scale * 1000.0
        self._frame_and_mask_queue = frame_and_mask_queue
        self._pose_queue = Queue(maxsize=max_queue_size)
        self._view_feed = view_feed
        self._gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        self.running = False

    def _publish(self, pose, status):
        if self._view_feed is not None:
            self._view_feed.put_pose(pose, status)

    def run(self):
        self.running = True
        logger.info("Pose estimation thread started")
        while self.running:
            try:
                color_frame, depth_frame, mask = self._frame_and_mask_queue.get(timeout=0.5)
            except Empty:
                continue
            rgb = np.ascontiguousarray(np.asanyarray(color_frame.get_data())[..., ::-1])  # FoundationPose expects RGB
            depth_mm = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self._depth_to_mm
            if self.tracker.will_register(mask):
                self._publish(None, "REGISTERING")  # takes ~5 s, the window shows it meanwhile
            try:
                with self._gpu_lock:
                    pose = self.tracker.update(rgb, depth_mm, mask, self.K)
            except Exception:  # keep the thread alive, try again on the next frame
                logger.exception("Pose estimation failed, registering again")
                self.tracker.reset()
                self._publish(None, "ERROR (see log)")
                continue
            if pose is not None:
                put_latest(self._pose_queue, pose)
            self._publish(pose, self.tracker.status)
        logger.info("Pose estimation thread stopped")

    def stop(self):
        self.running = False

    @property
    def pose_queue(self) -> Queue:
        return self._pose_queue
