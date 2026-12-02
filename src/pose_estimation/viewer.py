"""Live view of the pose estimation: camera image with YOLO mask and pose, depth, mask.

The window runs at camera rate and never waits for FoundationPose. A ViewFeed collects the
newest camera frame (camera thread), YOLO mask (segmentation thread) and accepted pose and
tracker status (pose estimation thread); PoseViewer draws them together. The mask and pose can
therefore trail the image by a frame or two when the object moves, and during the ~5 s
registration the image stays live with status REGISTERING.

OpenCV GUI calls must all come from one thread, so call PoseViewer.pump() regularly from the main
thread.

Window layout: the camera image on top (mask in green, pose box and axes, status), depth and mask
side by side below at half size. Axis colours: X red, Y green, Z blue, as FoundationPose draws them.
(The old server_fp window gave FoundationPoseEstimator.visualize() a BGR image where it expects
RGB, so it showed red and blue swapped: X blue, Z red.)
"""
from dataclasses import dataclass
from typing import Callable
import logging

import cv2
import numpy as np

from src.utils.queue_helper import LatestSlot

logger = logging.getLogger(__name__)

WINDOW_NAME = "GP7 6D: RealSense -> YOLO -> FoundationPose"
MASK_ALPHA = 0.4            # green blended into the masked pixels
DEPTH_VIS_MAX_MM = 2000.0   # depth colour map saturates here
AXIS_LENGTH_M = 0.1

GREEN, RED, BLUE, YELLOW, WHITE = (0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 255, 255)  # BGR

# corners of the unit box as indices into (min, max), and the 12 edges between them
_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(_CORNERS[a] - _CORNERS[b]).sum() == 1]


@dataclass
class PoseView:
    """What the window shows for one camera frame."""
    bgr: np.ndarray             # (H, W, 3) uint8
    depth_mm: np.ndarray        # (H, W) depth aligned to colour, mm
    mask: np.ndarray | None     # (H, W) newest YOLO mask, object where > 0
    pose: np.ndarray | None     # newest accepted object pose in camera frame (4x4, m)
    status: str                 # PoseTracker.status
    K: np.ndarray               # (3, 3) colour camera matrix


class ViewFeed:
    """Collects the newest frame, mask, pose and status from the threads that produce them.

    The put_* methods are called on the camera, segmentation and pose estimation threads and only
    store references; get() on the viewer's thread does the conversion.
    """

    def __init__(self):
        self.K = None               # set once the camera is open
        self.depth_scale = None     # depth units -> m
        self._frames = LatestSlot()
        self._mask = None
        self._pose_status = (None, "STARTING")

    def put_frame(self, color_frame, depth_frame):
        """pyrealsense2 frames: colour in BGR, depth aligned to colour."""
        self._frames.put((color_frame, depth_frame))

    def put_mask(self, mask):
        self._mask = mask

    def put_pose(self, pose, status: str):
        self._pose_status = (pose, status)  # one assignment: the viewer never sees a mixed pair

    def get(self, timeout: float | None = 0) -> PoseView | None:
        """The newest frame as a PoseView, or None if there is no new frame."""
        if self.K is None:
            return None
        frames = self._frames.get(timeout)
        if frames is None:
            return None
        color_frame, depth_frame = frames
        bgr = np.asanyarray(color_frame.get_data()).copy()  # drawing must not touch the camera frame
        depth_mm = np.asanyarray(depth_frame.get_data()).astype(np.float32) * (self.depth_scale * 1000.0)
        pose, status = self._pose_status
        return PoseView(bgr, depth_mm, self._mask, pose, status, self.K)


def draw_pose(bgr, pose, K, bbox, to_origin, thickness=2):
    """Draw the object's oriented bounding box and XYZ axes in place, like FoundationPose's
    draw_posed_3d_box + draw_xyz_axis but without their full-image passes.

    pose: object in camera frame (4x4, m). bbox (2, 3) min/max and to_origin (4x4) as on
    FoundationPoseEstimator, with the mesh in metres.
    """
    center = pose @ np.linalg.inv(to_origin)
    corners = bbox[_CORNERS, [0, 1, 2]]                                             # (8, 3)
    axes = np.vstack([np.zeros(3), np.eye(3) * AXIS_LENGTH_M])                      # origin, X, Y, Z
    pts = np.vstack([corners, axes]) @ center[:3, :3].T + center[:3, 3]
    if (pts[:, 2] <= 1e-3).any():  # behind the camera
        return bgr
    uv = (pts[:, :2] / pts[:, 2:3]) @ np.diag([K[0, 0], K[1, 1]]) + K[:2, 2]
    uv = np.clip(uv, -1e4, 1e4).round().astype(int).tolist()  # cv2-safe ints, also for far-off points
    for a, b in _EDGES:
        cv2.line(bgr, uv[a], uv[b], GREEN, thickness, cv2.LINE_AA)
    origin = uv[8]
    for i, color in zip((9, 10, 11), (RED, GREEN, BLUE)):
        cv2.line(bgr, origin, uv[i], color, thickness + 1, cv2.LINE_AA)
    return bgr


def _text(img, text, org, color=WHITE, scale=0.6):
    """Text with a dark outline, readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _status_color(status: str):
    if status.startswith("TRACKING"):
        return GREEN
    if status.startswith(("POSE REJECTED", "INVALID", "ERROR")):
        return RED
    return YELLOW


def render_view(view: PoseView, draw: Callable | None = None) -> np.ndarray:
    """PoseView -> BGR image for cv2.imshow. Draws on view.bgr.

    draw(bgr, pose, K) draws the pose in place, e.g. draw_pose with the object's bbox bound.
    Without it, only the pose translation is written.
    """
    bgr = view.bgr
    h, w = bgr.shape[:2]

    mask = np.zeros((h, w), bool) if view.mask is None else view.mask
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    mask = mask > 0

    # 1. Camera image: green blended into the masked pixels, then the pose
    px = bgr[mask].astype(np.float32) * (1.0 - MASK_ALPHA)
    px[:, 1] += 255.0 * MASK_ALPHA
    bgr[mask] = px.astype(np.uint8)
    if view.pose is not None:
        if draw is not None:
            try:
                draw(bgr, view.pose, view.K)
            except Exception as e:  # never let a strange pose stop the view
                logger.error("Drawing the pose failed: %s", e)
        t = view.pose[:3, 3] * 1000.0
        _text(bgr, f"t [mm]: x={t[0]:.0f} y={t[1]:.0f} z={t[2]:.0f}", (8, h - 12))
    _text(bgr, view.status, (8, 24), _status_color(view.status), scale=0.7)

    # 2. Depth and mask at half size: shrink first, then colour (4x fewer pixels)
    half = (w // 2, h // 2)
    depth_mm = cv2.resize(view.depth_mm, half, interpolation=cv2.INTER_NEAREST)
    depth = cv2.applyColorMap(cv2.convertScaleAbs(depth_mm, alpha=255.0 / DEPTH_VIS_MAX_MM), cv2.COLORMAP_JET)
    depth[depth_mm <= 0] = 0  # no depth = black
    mask_img = cv2.cvtColor(cv2.resize(mask.view(np.uint8) * 255, half, interpolation=cv2.INTER_NEAREST),
                            cv2.COLOR_GRAY2BGR)
    _text(depth, f"Depth (0-{DEPTH_VIS_MAX_MM / 1000:.0f} m)", (6, 20), scale=0.5)
    _text(mask_img, f"YOLO mask ({np.count_nonzero(mask)} px)", (6, 20), scale=0.5)
    bottom = cv2.hconcat([depth, mask_img])
    if bottom.shape[1] != w:  # odd width
        bottom = cv2.resize(bottom, (w, bottom.shape[0]))
    return cv2.vconcat([bgr, bottom])


class PoseViewer:
    """OpenCV window showing the newest view from a ViewFeed. Use from the main thread:

        with PoseViewer(station.views, station.draw_pose) as viewer:
            while viewer.pump():
                ...

    pump() returns False once the window is closed (Esc, q, or the window's close button).
    """

    def __init__(self, feed: ViewFeed, draw: Callable | None = None, window_name: str = WINDOW_NAME):
        self._feed = feed
        self._draw = draw
        self.window_name = window_name
        self._sized = False
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def pump(self, wait_ms: int = 10) -> bool:
        """Show the newest frame if there is one, handle window events for `wait_ms`."""
        view = self._feed.get(timeout=0)
        if view is not None:
            img = render_view(view, self._draw)
            if not self._sized:  # the window can be resized freely afterwards
                cv2.resizeWindow(self.window_name, img.shape[1], img.shape[0])
                self._sized = True
            cv2.imshow(self.window_name, img)
        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (27, ord("q")):
            return False
        return cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) >= 1

    def close(self):
        try:
            cv2.destroyWindow(self.window_name)
            cv2.waitKey(1)  # lets the window actually disappear
        except cv2.error:
            pass  # already closed with the close button
