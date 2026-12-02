"""Live-view tests: LatestSlot, ViewFeed, draw_pose, render_view, and what PoseEstimationWorker reports.
No GPU or camera."""
from queue import Queue
import threading
import time

import numpy as np

from src.pose_estimation.tracker import PoseEstimationWorker, PoseTracker
from src.pose_estimation.viewer import GREEN, RED, PoseView, ViewFeed, draw_pose, render_view
from src.utils.queue_helper import LatestSlot
from test_pose_tracker import DEPTH, GOOD_MASK, H, K, RGB, W, FakeEstimator, pose_at


class FakeFrame:
    def __init__(self, data):
        self._data = data

    def get_data(self):
        return self._data


def test_latest_slot_keeps_only_the_newest_item():
    slot = LatestSlot()
    assert slot.get(timeout=0) is None
    slot.put(1)
    slot.put(2)
    assert slot.get(timeout=0) == 2
    assert slot.get(timeout=0) is None


def test_latest_slot_get_wakes_up_on_put():
    slot = LatestSlot()
    threading.Timer(0.05, slot.put, args=("x",)).start()
    t0 = time.monotonic()
    assert slot.get(timeout=2) == "x"
    assert time.monotonic() - t0 < 1


def test_view_feed_combines_newest_frame_mask_and_pose():
    feed = ViewFeed()
    bgr = np.full((H, W, 3), 7, np.uint8)
    feed.put_frame(FakeFrame(bgr), FakeFrame(np.full((H, W), 500, np.uint16)))
    assert feed.get() is None  # camera not open yet: no K

    feed.K, feed.depth_scale = K, 0.001
    feed.put_mask(GOOD_MASK)
    feed.put_pose(pose_at(), "TRACKING (IoU 0.90)")
    view = feed.get()
    assert view.mask is GOOD_MASK and view.status == "TRACKING (IoU 0.90)"
    np.testing.assert_array_equal(view.pose, pose_at())
    assert view.depth_mm[0, 0] == 500.0  # raw units * depth_scale -> mm
    view.bgr[:] = 0
    assert bgr[0, 0, 0] == 7  # the camera frame is never drawn on
    assert feed.get() is None  # nothing new since


def make_view(pose=None, status="TRACKING (IoU 0.90)", mask=GOOD_MASK):
    bgr = np.zeros((H, W, 3), np.uint8)
    bgr[..., 2] = 200  # red
    return PoseView(bgr, DEPTH, mask, pose, status, K)


def test_render_view_layout_and_mask_blend():
    img = render_view(make_view())
    assert img.shape == (H + H // 2, W, 3)  # camera image on top, depth | mask at half size below
    assert tuple(img[5, W - 5]) == (0, 0, 200)  # outside the mask: unchanged
    ys, xs = np.nonzero(GOOD_MASK)
    b, g, r = img[ys[len(ys) // 2], xs[len(xs) // 2]]
    assert g > 90 and r < 200  # inside the mask: green blended in


def test_render_view_without_mask_or_with_odd_mask_size():
    assert render_view(make_view(mask=None)).shape == (H + H // 2, W, 3)
    assert render_view(make_view(mask=np.zeros((H // 2, W // 2), np.uint8))).shape == (H + H // 2, W, 3)


def test_render_view_draws_only_accepted_poses_and_survives_draw_errors():
    calls = []
    render_view(make_view(pose=pose_at()), lambda bgr, pose, K_: calls.append(pose))
    render_view(make_view(pose=None, status="POSE REJECTED (IoU 0.20)"), lambda bgr, pose, K_: calls.append(pose))
    assert len(calls) == 1

    def broken(bgr, pose, K_):
        raise ValueError("strange pose")
    assert render_view(make_view(pose=pose_at()), broken).shape == (H + H // 2, W, 3)


def test_draw_pose_box_and_axes():
    bgr = np.zeros((H, W, 3), np.uint8)
    bbox = np.array([[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]])
    draw_pose(bgr, pose_at(z=0.5), K, bbox, np.eye(4))
    # from the centre (320, 240): X axis to the right, Y axis down, 0.1 m at 0.5 m = 120 px
    assert tuple(bgr[240, 380]) == RED
    assert tuple(bgr[300, 320]) == GREEN
    # box, front face top edge (z = 0.45 m): y = 240 - 600 * 0.05 / 0.45 = 173
    assert tuple(bgr[173, 300]) == GREEN
    assert bgr[100, 100].sum() == 0


def test_draw_pose_behind_camera_draws_nothing():
    bgr = np.zeros((H, W, 3), np.uint8)
    draw_pose(bgr, pose_at(z=-0.5), K, np.array([[-0.05] * 3, [0.05] * 3]), np.eye(4))
    assert bgr.sum() == 0


def test_worker_reports_registering_before_registration_then_tracking():
    estimator = FakeEstimator([pose_at(), pose_at()])
    events = estimator.calls  # register/track calls, and (below) the reported statuses, in order

    class RecordingFeed(ViewFeed):
        def put_pose(self, pose, status):
            events.append((status, pose is not None))
            super().put_pose(pose, status)

    frames = Queue()
    worker = PoseEstimationWorker(PoseTracker(estimator), frames, K, depth_scale=0.001, view_feed=RecordingFeed())
    frames.put((FakeFrame(RGB[..., ::-1]), FakeFrame(DEPTH.astype(np.uint16)), GOOD_MASK))
    worker.start()
    try:
        assert worker.pose_queue.get(timeout=2) is not None
        time.sleep(0.05)  # the status is reported right after the pose
    finally:
        worker.stop()
        worker.join(timeout=2)

    assert events[0] == ("REGISTERING", False)
    assert events[1] == "register"
    assert events[2][0].startswith("TRACKING") and events[2][1]


def test_worker_without_view_feed_still_delivers_poses():
    estimator = FakeEstimator([pose_at()])
    frames = Queue()
    worker = PoseEstimationWorker(PoseTracker(estimator), frames, K, depth_scale=0.001)
    frames.put((FakeFrame(RGB[..., ::-1]), FakeFrame(DEPTH.astype(np.uint16)), GOOD_MASK))
    worker.start()
    try:
        assert worker.pose_queue.get(timeout=2) is not None
    finally:
        worker.stop()
        worker.join(timeout=2)


def test_worker_waits_for_the_gpu_lock():
    estimator = FakeEstimator([pose_at()])
    frames, lock = Queue(), threading.Lock()
    worker = PoseEstimationWorker(PoseTracker(estimator), frames, K, depth_scale=0.001, gpu_lock=lock)
    frames.put((FakeFrame(RGB[..., ::-1]), FakeFrame(DEPTH.astype(np.uint16)), GOOD_MASK))
    with lock:  # e.g. YOLO running
        worker.start()
        time.sleep(0.2)
        assert estimator.calls == []
    try:
        assert worker.pose_queue.get(timeout=2) is not None
    finally:
        worker.stop()
        worker.join(timeout=2)
