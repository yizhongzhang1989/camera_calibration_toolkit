"""Offline six-plus-six SCARA calibration; no camera, robot or dashboard required."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .calibration_patterns import load_pattern_from_json
from .intrinsic_calibration import IntrinsicCalibrator
from .scara_eye_in_hand_calibration import ScaraEyeInHandCalibrator
from .utils import end2base_from_json

HALCON_INTRINSIC_DIR = "intrinsic_calib_halcon_test_images"
SCARA_HAND_EYE_DIR = "scara_eye_in_hand_test_data"
SLOTS = tuple(f"{i:02}" for i in range(1, 7))


def scaled_for_sample(image):
    """Store the same optical resolution for calibration, review and CI."""
    h, w = image.shape[:2]
    if max(h, w) <= 640:
        return image.copy()
    scale = 640 / max(h, w)
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _views(root, group):
    root = Path(root)
    # New samples use a self-contained flat directory per calibration. Keep
    # older ZIPs with intrinsic/ and handeye/ beneath one common config readable.
    directory = root / group if (root / group).is_dir() else root
    if group == "intrinsic" and root.name == SCARA_HAND_EYE_DIR and directory == root:
        root = directory = root.with_name(HALCON_INTRINSIC_DIR)
    paths = [directory / (slot + ".png") for slot in SLOTS]
    if set(paths) != set(directory.glob("*.png")):
        raise ValueError(f"{group}: expected six images 01.png through 06.png")
    frames = [cv2.imread(str(path)) for path in paths]
    if any(im is None or max(im.shape[:2]) > 640 for im in frames):
        raise ValueError(f"{group}: invalid image or longest side exceeds 640 pixels")
    if any(im.shape != frames[0].shape for im in frames):
        raise ValueError(f"{group}: inconsistent image sizes")
    config = json.loads((root / "chessboard_config.json").read_text(encoding="utf-8"))
    return [str(p) for p in paths], load_pattern_from_json(config)


def _check_detections(model):
    expected = len(model.calibration_pattern.generate_object_points())
    for slot, points in zip(SLOTS, model.image_points):
        if points is None or len(points) != expected:
            raise ValueError(
                f"{slot}: expected all {expected} circles and the orientation triangle"
            )


def _check_intrinsic_views(model):
    # Zhang's two rotation constraints per homography. Five independent
    # constraints are needed for a general intrinsic matrix. Normalize pixels
    # before comparing singular values, and reject near-parallel board sweeps.
    size = np.asarray(model.image_size)
    rows = []
    for objects, pixels in zip(model.object_points, model.image_points):
        uv = (pixels.reshape(-1, 2) - size / 2) / max(size)
        h, _ = cv2.findHomography(objects[:, :2], uv)
        if h is None:
            raise ValueError("Degenerate board projection")
        x, y = h[:, 0], h[:, 1]
        for m in (np.outer(x, y), np.outer(x, x) - np.outer(y, y)):
            row = (m + m.T)[np.triu_indices(3)]
            rows.append(row / np.linalg.norm(row))
    singular = np.linalg.svd(rows, compute_uv=False)
    if singular[4] / singular[0] < 0.002:
        raise ValueError("Insufficient tilt diversity: tilt the board about different axes")


def calibrate_intrinsics(root):
    paths, pattern = _views(root, "intrinsic")
    model = IntrinsicCalibrator(image_paths=paths, calibration_pattern=pattern)
    model.detect_pattern_points()
    _check_detections(model)
    _check_intrinsic_views(model)
    result = model.calibrate()
    if (
        not result
        or not np.isfinite(model.camera_matrix).all()
        or not np.isfinite(model.distortion_coefficients).all()
        or not np.isfinite(model.rms_error)
    ):
        raise ValueError("Invalid intrinsic calibration")
    return model


def calibrate_handeye(root, intrinsics, board_z=0.0):
    paths, pattern = _views(root, "handeye")
    if pattern.to_json() != intrinsics.calibration_pattern.to_json():
        raise ValueError("Board definition changed since intrinsic calibration")
    folder = Path(paths[0]).parent
    if {p.stem for p in folder.glob("*.json") if p.name != "chessboard_config.json"} != set(SLOTS):
        raise ValueError("Expected one matching TCP JSON per image")
    tools = []
    matrices = []
    for name in paths:
        data = json.loads(Path(name).with_suffix(".json").read_text(encoding="utf-8"))
        tools.append((data.get("active_tcp"), data.get("tool")))
        try:
            end = end2base_from_json(data)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{Path(name).stem}: {exc}") from exc
        if "tcp_pose" in data:
            tcp = data["tcp_pose"]
            check = np.eye(4)
            check[:3, :3] = Rotation.from_quat(tcp["orientation"]).as_matrix()
            check[:3, 3] = tcp["position"]
            if not np.allclose(end, check, atol=1e-6, rtol=0):
                raise ValueError(f"{Path(name).stem}: TCP and end2base do not match")
        if any(np.allclose(end, other, atol=1e-5, rtol=0) for other in matrices):
            raise ValueError("Hand-eye samples require distinct measured TCP poses")
        matrices.append(end)
    if any(tool != tools[0] for tool in tools):
        raise ValueError("TCP changed during the hand-eye captures")
    model = ScaraEyeInHandCalibrator(
        image_paths=paths,
        end2base_matrices=matrices,
        calibration_pattern=pattern,
        camera_matrix=intrinsics.camera_matrix,
        distortion_coefficients=intrinsics.distortion_coefficients,
        board_z=board_z,
    )
    if not model.images or model.image_size != intrinsics.image_size:
        raise ValueError("Check same-stem end2base JSONs and camera resolution")
    model.calibrate()
    _check_detections(model)
    if model.scara["pnp_views"] != len(SLOTS):
        raise ValueError("Every hand-eye image must yield a valid board pose")
    return model
