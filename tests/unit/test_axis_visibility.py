"""Coordinate overlays must not turn off-camera geometry into visible axes."""

import cv2
import numpy as np
import pytest

from core.base_calibrator import BaseCalibrator
from core.intrinsic_calibration import IntrinsicCalibrator


K = np.array([[300., 0., 320.], [0., 300., 240.], [0., 0., 1.]])


def draw(image, tvec, distortion=None, lengths=(.05, .05, .05)):
    return BaseCalibrator._draw_visible_pattern_axes(
        image, np.zeros(3), np.array(tvec, dtype=float), K,
        np.zeros(5) if distortion is None else distortion, lengths,
    )


def test_offscreen_origin_folded_into_image_by_distortion_is_not_drawn():
    image = np.zeros((480, 640, 3), np.uint8)
    distortion = np.array([0., 0., 0., 0., -.159])
    tvec = np.array([-1.2, 0., 1.])
    naive = cv2.projectPoints(np.zeros((1, 3)), np.zeros(3), tvec, K, distortion)[0].ravel()
    assert 0 < naive[0] < 640 and 0 < naive[1] < 480
    assert draw(image, tvec, distortion) == "hidden (origin outside view)"
    assert not image.any()


def test_visible_axes_keep_the_real_origin_and_direction():
    image = np.zeros((480, 640, 3), np.uint8)
    assert draw(image, [.1, .05, 1.]) == "pattern origin"
    # Origin projects to (350, 255), X points right, Y points down.
    # Sample before the Z label, whose glyph overlaps the X axis at x=360.
    np.testing.assert_array_equal(image[255, 355], [0, 0, 255])
    np.testing.assert_array_equal(image[265, 350], [0, 255, 0])
    assert not image[240, 320].any()  # Not re-anchored at the image centre.


@pytest.mark.parametrize("tvec", [[0, 0, -1], [0, 0, 0], [np.nan, 0, 1]])
def test_invalid_or_behind_camera_origin_is_not_drawn(tvec):
    image = np.zeros((480, 640, 3), np.uint8)
    assert draw(image, tvec).startswith("hidden")
    assert not image.any()


def test_axes_crossing_camera_plane_are_clipped_before_projection(monkeypatch):
    original = cv2.projectPoints
    projected = []

    def checked(points, rvec, tvec, camera_matrix, distortion):
        camera = points @ cv2.Rodrigues(rvec)[0].T + np.asarray(tvec).reshape(1, 3)
        assert np.all(camera[:, 2] > 0)
        ideal = camera @ camera_matrix.T
        ideal = ideal[:, :2] / ideal[:, 2:]
        assert np.all(ideal >= -1e-8)
        assert np.all(ideal <= np.array([639, 479]) + 1e-8)
        projected.append(points)
        return original(points, rvec, tvec, camera_matrix, distortion)

    monkeypatch.setattr(cv2, "projectPoints", checked)
    image = np.zeros((480, 640, 3), np.uint8)
    assert draw(image, [.03, .02, .1], lengths=(.2, .2, .2)) == "pattern origin (clipped)"
    assert len(projected) == 3 and image.any()


def test_nonfinite_projection_never_reaches_integer_drawing(monkeypatch):
    monkeypatch.setattr(cv2, "projectPoints", lambda points, *args:
                        (np.full((len(points), 1, 2), np.nan), None))
    image = np.zeros((480, 640, 3), np.uint8)
    assert draw(image, [0, 0, 1]) == "hidden (invalid projection)"
    assert not image.any()


def test_both_report_image_types_apply_visibility_guard(monkeypatch):
    model = IntrinsicCalibrator(images=[np.zeros((480, 640, 3), np.uint8)])
    model.camera_matrix, model.distortion_coefficients = K.copy(), np.zeros(5)
    model.rvecs, model.tvecs = [np.zeros(3)], [np.array([0., 0., 1.])]
    model.object_points = [np.array([[0, 0, 0], [.05, 0, 0], [0, .05, 0]], np.float32)]
    model.image_points = [cv2.projectPoints(model.object_points[0], model.rvecs[0],
                                          model.tvecs[0], K, np.zeros(5))[0]]
    model.calibration_completed = True
    called = []

    def guard(*args, **kwargs):
        called.append(args[4])
        return "hidden (origin outside view)"

    monkeypatch.setattr(model, "_draw_visible_pattern_axes", guard)
    assert len(model.draw_reprojection_on_images()) == 1
    assert len(model.draw_axes_on_undistorted_images()) == 1
    assert len(called) == 2
