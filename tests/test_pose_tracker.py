"""PoseTracker tests with a fake estimator: no GPU or FoundationPose needed."""
import numpy as np
import pytest

from src.pose_estimation.tracker import PoseTracker, mask_iou

K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
H, W = 480, 640

# 10 cm cube centred on the origin
CUBE = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)])


def pose_at(x=0.0, y=0.0, z=0.5) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = [x, y, z]
    return pose


def drawn_mask(pose) -> np.ndarray:
    """The mask a perfect segmentation would give for the cube at `pose`."""
    import cv2
    v = CUBE + pose[:3, 3]
    uv = ((v[:, :2] / v[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).round().astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(uv), 255)
    return mask


class FakeEstimator:
    def __init__(self, poses):
        self.poses = list(poses)  # returned by register/track in order
        self.mesh = type("Mesh", (), {"vertices": CUBE})()
        self.initialized = False
        self.calls = []

    def register(self, rgb, depth, mask, K):
        self.calls.append("register")
        self.initialized = True
        return self.poses.pop(0)

    def track(self, rgb, depth, K):
        self.calls.append("track")
        return self.poses.pop(0)

    def reset(self):
        self.initialized = False


RGB = np.zeros((H, W, 3), np.uint8)
DEPTH = np.full((H, W), 500.0, np.float32)
GOOD_MASK = drawn_mask(pose_at())


def test_mask_iou_is_one_for_matching_pose_and_low_for_shifted_pose():
    assert mask_iou(CUBE, pose_at(), GOOD_MASK > 0, K) == pytest.approx(1.0, abs=0.02)
    assert mask_iou(CUBE, pose_at(x=0.2), GOOD_MASK > 0, K) == 0.0


def test_mask_iou_of_object_behind_camera_is_zero():
    assert mask_iou(CUBE, pose_at(z=-0.5), GOOD_MASK > 0, K) == 0.0


def test_registers_once_then_tracks():
    est = FakeEstimator([pose_at(), pose_at(), pose_at()])
    tracker = PoseTracker(est)

    poses = [tracker.update(RGB, DEPTH, GOOD_MASK, K) for _ in range(3)]

    assert est.calls == ["register", "track", "track"]
    assert all(p is not None for p in poses)
    assert tracker.status.startswith("TRACKING")


def test_lost_mask_forgets_object_and_registers_again():
    est = FakeEstimator([pose_at(), pose_at()])
    tracker = PoseTracker(est)
    tracker.update(RGB, DEPTH, GOOD_MASK, K)

    assert tracker.update(RGB, DEPTH, np.zeros((H, W), np.uint8), K) is None
    assert tracker.status == "NO OBJECT"
    tracker.update(RGB, DEPTH, GOOD_MASK, K)

    assert est.calls == ["register", "register"]


def test_nan_pose_is_dropped_and_triggers_registration():
    bad = pose_at()
    bad[0, 3] = np.nan
    est = FakeEstimator([pose_at(), bad, pose_at()])
    tracker = PoseTracker(est)
    tracker.update(RGB, DEPTH, GOOD_MASK, K)

    assert tracker.update(RGB, DEPTH, GOOD_MASK, K) is None
    tracker.update(RGB, DEPTH, GOOD_MASK, K)

    assert est.calls == ["register", "track", "register"]


def test_poses_that_do_not_match_the_mask_are_dropped_then_registered_again():
    off = pose_at(x=0.2)
    est = FakeEstimator([pose_at(), off, off, off, pose_at()])
    tracker = PoseTracker(est, max_bad_frames=3)
    tracker.update(RGB, DEPTH, GOOD_MASK, K)

    assert [tracker.update(RGB, DEPTH, GOOD_MASK, K) for _ in range(3)] == [None, None, None]
    assert tracker.update(RGB, DEPTH, GOOD_MASK, K) is not None

    assert est.calls == ["register", "track", "track", "track", "register"]


def test_one_good_pose_resets_the_bad_frame_count():
    off = pose_at(x=0.2)
    est = FakeEstimator([pose_at(), off, off, pose_at(), off, off, pose_at()])
    tracker = PoseTracker(est, max_bad_frames=3)

    for _ in range(7):
        tracker.update(RGB, DEPTH, GOOD_MASK, K)

    assert est.calls.count("register") == 1
