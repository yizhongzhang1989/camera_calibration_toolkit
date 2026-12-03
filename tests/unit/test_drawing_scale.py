"""Annotation ratios follow image size without scaling measured coordinates."""

import cv2
import numpy as np
import pytest

from core.drawing import DrawingStyle
from core.intrinsic_calibration import IntrinsicCalibrator
from core.calibration_patterns import GridBoard, StandardChessboard, CharucoBoard


@pytest.mark.parametrize(
    "shape,scale",
    [
        ((540, 960), 1),
        ((2160, 3840), 4),
        ((270, 480), 0.5),
        ((768, 1024), 1024 / 960),
        ((960, 540), 540 / 960),
    ],
)
def test_reference_viewport_and_aspect_ratio(shape, scale):
    style = DrawingStyle(np.zeros((*shape, 3), np.uint8))
    assert style.scale == pytest.approx(scale)
    assert style.stroke(-1) == -1
    assert style.stroke(1) >= 1
    assert style.px(0) == 0


def test_actual_text_and_marker_occupy_same_fraction_at_4k():
    bounds = []
    for scale in (1, 4):
        image = np.zeros((540 * scale, 960 * scale, 3), np.uint8)
        style = DrawingStyle(image)
        style.putText(
            image,
            "RMS Error: 0.123 pixels",
            (10 * scale, 100 * scale),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        y, x = np.where(image.any(axis=2))
        bounds.append(np.array([x.min(), y.min(), x.max(), y.max()]) / scale)
        image[:] = 0
        style.circle(image, (400 * scale, 300 * scale), 6, (0, 255, 0), 2)
        y, x = np.where(image.any(axis=2))
        assert abs((x.max() + x.min()) / 2 - 400 * scale) < 1
        assert abs((y.max() + y.min()) / 2 - 300 * scale) < 1
        assert (x.max() - x.min()) / scale == pytest.approx(14, abs=1)
    np.testing.assert_allclose(bounds[0], bounds[1], atol=1)


def model(scale):
    image = np.zeros((540 * scale, 960 * scale, 3), np.uint8)
    m = IntrinsicCalibrator(images=[image])
    m.camera_matrix = np.array(
        [[600.0 * scale, 0, 480.0 * scale], [0, 600.0 * scale, 270.0 * scale], [0, 0, 1]]
    )
    m.distortion_coefficients = np.zeros(5)
    m.rvecs, m.tvecs = [np.zeros(3)], [np.array([0.0, 0.0, 1.0])]
    m.object_points = [
        np.array([[0.1, 0.1, 0], [0.15, 0.1, 0], [0.15, 0.15, 0], [0.1, 0.15, 0]], np.float32)
    ]
    m.image_points = [
        cv2.projectPoints(m.object_points[0], m.rvecs[0], m.tvecs[0], m.camera_matrix, np.zeros(5))[
            0
        ]
        + 0.1 * scale
    ]
    m.point_ids = [None]
    m.per_image_errors, m.rms_error = [0.1414 * scale], 0.1414 * scale
    m.calibration_completed = True
    return m


@pytest.mark.parametrize(
    "method",
    [
        "draw_reprojection_on_images",
        "draw_axes_on_undistorted_images",
        "vis_image_points_distribution",
        "vis_reprojection_error",
    ],
)
def test_every_report_renderer_scales_text_and_strokes(monkeypatch, method):
    original = cv2.putText
    calls = []

    def capture(image, text, origin, font, font_scale, color, thickness, **kwargs):
        calls.append((text, origin, font_scale, thickness))
        return original(image, text, origin, font, font_scale, color, thickness, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture)
    before = []
    for scale in (1, 4):
        calls.clear()
        m = model(scale)
        k = m.camera_matrix.copy()
        points = m.image_points[0].copy()
        getattr(m, method)()
        np.testing.assert_array_equal(m.camera_matrix, k)
        np.testing.assert_array_equal(m.image_points[0], points)
        if scale == 1:
            before = list(calls)
        else:
            assert len(calls) == len(before) > 0
            for old, new in zip(before, calls):
                np.testing.assert_allclose(np.array(old[1]) * 4, new[1], atol=4)
                assert new[2] == pytest.approx(old[2] * 4)
                assert new[3] == old[3] * 4


@pytest.mark.parametrize(
    "pattern",
    [StandardChessboard(3, 3, 0.02), GridBoard(1, 1, 0.02, 0.006), CharucoBoard(3, 3, 0.03, 0.02)],
)
def test_pattern_labels_scale_without_changing_input_or_background(pattern):
    image = np.full((2160, 3840, 3), 91, np.uint8)
    if isinstance(pattern, StandardChessboard):
        corners = np.array(
            [[[1200 + x * 120.0, 800 + y * 120.0]] for y in range(3) for x in range(3)], np.float32
        )
        ids = None
    elif isinstance(pattern, GridBoard):
        corners = np.array(
            [[1200.0, 800.0], [1440.0, 800.0], [1440.0, 1040.0], [1200.0, 1040.0]], np.float32
        )
        ids = np.array([0])
    else:
        corners = np.array([[[1200.0, 800.0]], [[1440.0, 800.0]]], np.float32)
        ids = np.array([[0], [1]])
    original = corners.copy()
    output = pattern.draw_corners(image, corners, ids)
    np.testing.assert_array_equal(corners, original)
    assert np.all(output[:300, :300] == 91)
    # A scaled symbol extends at least 8 pixels away from the first corner.
    assert np.any(output[785:816, 1185:1216] != 91)
