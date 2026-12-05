"""Synthetic perspective/noise regression for symmetric marker junctions."""
import unittest

import cv2
import numpy as np

from core.calibration_patterns.grid_board import GridBoard


class TestSymmetricContourSeeds(unittest.TestCase):
    def board(self):
        return GridBoard(width=6, height=6, marker_size=.022,
                         marker_spacing=.0066, border_bits=2,
                         enable_symm_corners=True, reverse_x=True,
                         dictionary_id=cv2.aruco.DICT_APRILTAG_36H11)

    def test_perspective_noisy_junctions_keep_identity_and_location(self):
        board = self.board()
        raw = board.generate_pattern_image(pixel_per_square=120, border_pixels=35)
        h, w = raw.shape[:2]
        source = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        destination = np.float32([[130, 35], [1060, 170], [955, 845], [35, 715]])
        transform = cv2.getPerspectiveTransform(source, destination)
        image = cv2.warpPerspective(raw, transform, (1120, 890), borderValue=255)
        image = cv2.GaussianBlur(image, (3, 3), .7)
        # Match the renderer's integer spacing when computing pixel truth.
        # These are generated raster boundaries, not nominal metric corners.
        spacing = int(.0066 * int(120 / .022))
        pixels = []
        for marker in range(36):
            x = 35 + spacing + (5-marker % 6) * (120+spacing) - .5
            y = 35 + spacing + (marker // 6) * (120+spacing) - .5
            pixels.extend([[x, y], [x+120, y], [x+120, y+120], [x, y+120]])
        expected = cv2.perspectiveTransform(
            np.array(pixels, dtype=float).reshape(-1, 1, 2), transform).reshape(-1, 2)
        rng = np.random.default_rng(723)
        for frame in range(4):
            with self.subTest(frame=frame):
                noisy = np.clip(image.astype(float)*.72 + 30 +
                                rng.normal(0, 1.4, image.shape), 0, 255).astype('uint8')
                ok, encoded = cv2.imencode('.jpg', noisy, [cv2.IMWRITE_JPEG_QUALITY, 84])
                self.assertTrue(ok)
                found, points, ids = board.detect_corners(
                    cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE))
                self.assertTrue(found)
                np.testing.assert_array_equal(ids, np.arange(36))
                self.assertLess(float(np.linalg.norm(points-expected, axis=1).max()), 1.)

    def test_occluded_junction_still_rejects_whole_marker(self):
        board = self.board()
        image = board.generate_pattern_image(pixel_per_square=120, border_pixels=35)
        spacing = int(.0066 * int(120 / .022))
        x = 35 + spacing + 3 * (120+spacing)
        y = 35 + spacing + 2 * (120+spacing)
        image[y-15:y+16, x-15:x+16] = 128
        found, _, ids = board.detect_corners(image)
        self.assertTrue(found)
        self.assertNotIn(14, ids)
        self.assertGreater(len(ids), 30)
