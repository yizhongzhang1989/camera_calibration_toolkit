"""Large symmetric tag intersections and true OpenCV method selection regressions."""
import cv2
import numpy as np
import pytest
from core.calibration_patterns import StandardChessboard
from core.calibration_patterns.grid_board import GridBoard
from core.eye_in_hand_calibration import EyeInHandCalibrator
from core.eye_to_hand_calibration import EyeToHandCalibrator


def saddle_image():
    image = np.full((640, 640), 245, np.uint8)
    image[120:520, 120:520] = 15
    for y in (80, 520):
        for x in (80, 520):
            image[y:y+40, x:x+40] = 15
    return cv2.GaussianBlur(image, (5, 5), 1)


def test_large_corner_seeds_refine_to_physical_intersections():
    board = GridBoard(1, 1, .022, .0066, enable_symm_corners=True)
    seeds = np.array([[128, 112], [530, 127], [511, 529], [111, 512]], np.float32)
    points, ids = board._refine_symmetric_corners(saddle_image(), seeds, [0])
    expected = np.array([[119.5, 119.5], [519.5, 119.5], [519.5, 519.5], [119.5, 519.5]])
    assert ids.tolist() == [0]
    assert np.max(np.linalg.norm(points-expected, axis=1)) < .2


def test_occluded_intersection_rejects_tag_without_using_camera_fit():
    board = GridBoard(1, 1, .022, .0066, enable_symm_corners=True)
    image = saddle_image()
    image[95:145, 495:545] = 245
    seeds = np.array([[119.5,119.5],[519.5,119.5],[519.5,519.5],[119.5,519.5]],np.float32)
    points, ids = board._refine_symmetric_corners(image, seeds, [0])
    assert len(ids) == len(points) == 0


def test_partial_subpixel_window_at_image_border_rejects_whole_tag():
    board = GridBoard(1, 1, .022, .0066, enable_symm_corners=True)
    image = saddle_image()[110:]
    seeds = np.array([[119.5, 9.5], [519.5, 9.5], [519.5, 409.5], [119.5, 409.5]], np.float32)
    points, ids = board._refine_symmetric_corners(image, seeds, [0])
    assert len(ids) == len(points) == 0


@pytest.mark.parametrize('cls',[EyeInHandCalibrator,EyeToHandCalibrator])
def test_selected_handeye_method_reaches_opencv(monkeypatch, cls):
    called = []
    def capture(*args, **kwargs):
        assert len(args) == 4
        called.append(kwargs['method'])
        return np.eye(3), np.zeros((3,1))
    monkeypatch.setattr(cv2,'calibrateHandEye',capture)
    model = cls()
    poses = [np.eye(4) for _ in range(4)]
    model._solve_primary(poses, poses, cv2.CALIB_HAND_EYE_PARK)
    model._solve_primary(poses, poses, cv2.CALIB_HAND_EYE_DANIILIDIS)
    assert called == [cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_DANIILIDIS]


@pytest.mark.parametrize("cls", [EyeInHandCalibrator, EyeToHandCalibrator])
@pytest.mark.parametrize("shape", [(-1, 2), (-1, 1, 2)])
def test_handeye_detector_layouts_preserve_pixel_rms(monkeypatch, cls, shape):
    pattern = StandardChessboard(2, 2, 0.02)
    camera_matrix = np.array([[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]])
    secondary = np.eye(4)
    secondary[2, 3] = 1.0
    projected, _ = cv2.projectPoints(
        pattern.generate_object_points(), np.zeros(3), secondary[:3, 3],
        camera_matrix, np.zeros(5)
    )
    observed = projected + np.array([3., 4.], dtype=np.float32)
    monkeypatch.setattr(
        pattern, "detect_corners", lambda image: (True, observed.reshape(shape), None)
    )
    model = cls(
        images=[np.zeros((480, 640, 3), np.uint8) for _ in range(3)],
        end2base_matrices=[np.eye(4) for _ in range(3)],
        calibration_pattern=pattern,
        camera_matrix=camera_matrix,
        distortion_coefficients=np.zeros(5),
    )
    assert model.detect_pattern_points()
    rms_error, errors = model._calculate_reprojection_errors(np.eye(4), secondary)
    assert rms_error == pytest.approx(5.0)
    assert errors == pytest.approx([5.0] * 3)
