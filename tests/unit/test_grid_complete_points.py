"""Full-board and subset coordinates must use the same marker/corner ordering."""

import numpy as np
import pytest

from core.calibration_patterns import GridBoard


@pytest.mark.parametrize("reverse_x,reverse_y", [(False, False), (True, False), (False, True)])
def test_complete_points_include_every_marker_in_id_order(reverse_x, reverse_y):
    board = GridBoard(
        width=3, height=2, marker_size=0.02, marker_spacing=0.005,
        reverse_x=reverse_x, reverse_y=reverse_y,
    )
    points = board.generate_object_points()
    assert points.shape == (24, 3)
    assert len(np.unique(points, axis=0)) == 24
    for marker_id in range(6):
        np.testing.assert_array_equal(
            points[4 * marker_id:4 * (marker_id + 1)],
            board.generate_object_points(np.array([marker_id])),
        )
    np.testing.assert_array_equal(
        board.generate_object_points(np.array([5, 0, 3])),
        points.reshape(6, 4, 3)[[5, 0, 3]].reshape(-1, 3),
    )


def test_standard_opencv_marker_geometry_preserved():
    board = GridBoard(width=3, height=2, marker_size=0.02, marker_spacing=0.005)
    expected = np.asarray(board.grid_board.getObjPoints()).reshape(-1, 3)
    np.testing.assert_array_equal(board.generate_object_points(), expected)
