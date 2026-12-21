"""Traditional rectangular HALCON-style circle plate, with a keyed black frame."""

import cv2
import numpy as np

from .base import CalibrationPattern


def _project(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, np.float64).reshape(-1, 1, 2), matrix)[:, 0]


def _ordered_grid(centers, width, height):
    """The hull starts at an arbitrary corner, so try both rectangular layouts."""
    points = np.asarray(centers, np.float32)
    hull = cv2.convexHull(points, clockwise=False)
    quad = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
    if len(quad) != 4 or cv2.contourArea(quad) < 800:
        return None
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    uv = _project(points, cv2.getPerspectiveTransform(quad, unit))
    for cols, rows in ((width, height), (height, width)):
        xy = uv * [cols - 1, rows - 1]
        cells = np.rint(xy)
        if np.max(np.abs(xy - cells)) > 0.32 or np.any(cells < 0) or np.any(cells >= [cols, rows]):
            continue
        indices = cells[:, 1] * cols + cells[:, 0]
        if len(np.unique(indices)) == cols * rows:
            return points[np.argsort(indices)].reshape(rows, cols, 2)
    return None


def _orientation(gray, grid):
    """Sample *inside* each inner frame corner. Only one may contain the triangle."""
    # Extrapolate locally to avoid amplifying radial distortion at the frame edges.
    test = np.mgrid[0.49:0.69:6j, 0.49:0.69:6j].reshape(2, -1).T
    test = test[test.sum(axis=1) > 1.09]
    scores = []
    for i in range(4):
        corner = np.rot90(grid, i)[:3, :3].reshape(-1, 2)
        xy = np.mgrid[:3, :3].T.reshape(-1, 2).astype(float)
        transform, _ = cv2.findHomography(xy, corner)
        if transform is None:
            return None
        probes = _project(np.vstack((-test, [[0, 0], [0.5, 0.5]])), transform)
        if np.any(probes < 1) or np.any(probes >= np.array(gray.shape[::-1]) - 1):
            return None
        samples = (
            cv2.remap(gray, probes.astype(np.float32)[:, None, :], None, cv2.INTER_LINEAR)
            .ravel()
            .astype(float)
        )
        dark, white = samples[-2:]
        if white - dark < 30:
            return None
        scores.append(float((white - np.mean(samples[:-2])) / (white - dark)))
    best, second = np.argsort(scores)[-2:][::-1]
    if scores[best] < 0.60 or scores[second] > 0.35:
        return None
    return np.rot90(grid, int(best))


def _refine(gray, points, grid, expected_radius):
    """Find subpixel half-contrast edges in local rectified coordinates.

    The center of a projected ellipse is generally not the projection of the
    physical center. Fit each rim in the rectified plane, then project back.
    """
    matrix, _ = cv2.findHomography(grid, points)
    if matrix is None:
        return None
    angles = np.arange(48) * (2 * np.pi / 48)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    half_window = min(0.15, 0.7 * expected_radius, 0.5 - expected_radius)
    radii = np.linspace(expected_radius - half_window, expected_radius + half_window, 31)
    plane = _project(points, np.linalg.inv(matrix))
    samples = plane[:, None, None, :] + rays[None, :, None, :] * radii[None, None, :, None]
    uv = _project(samples, matrix).reshape(-1, len(radii), 2).astype(np.float32)
    values = cv2.remap(gray, uv, None, cv2.INTER_LINEAR).astype(float)
    lo, hi = values[:, :3].mean(axis=1), values[:, -3:].mean(axis=1)
    if np.any(hi - lo < 24):
        return None
    threshold = (lo + hi) / 2
    j = np.argmax(values >= threshold[:, None], axis=1)
    if np.any(j == 0):
        return None
    rows = np.arange(len(j))
    left, right = values[rows, j - 1], values[rows, j]
    radius = radii[j - 1] + (radii[1] - radii[0]) * (threshold - left) / (right - left)
    radius = radius.reshape(len(points), -1)
    if np.any(np.abs(np.median(radius, axis=1) - expected_radius) > 0.05):
        return None
    rims = (plane[:, None, :] + rays * radius[..., None]).astype(np.float32)
    centers = [cv2.fitEllipse(rim)[0] for rim in rims]
    return _project(centers, matrix).astype(np.float32).reshape(-1, 1, 2)


class HalconBoard(CalibrationPattern):
    """Rectangular grid of dark circles with an upper-left orientation triangle."""

    PATTERN_INFO = {"id": "halcon_board", "category": "circles", "icon": "⚫"}
    MAX_DIMENSION = 25

    def __init__(
        self, pitch=None, *, width=7, height=7, spacing=None, diameter_ratio=None, diameter=None
    ):
        super().__init__(
            "halcon_board",
            "Halcon Board",
            "Rectangular circle grid with an orientation triangle at the upper left",
        )
        self.validate_dimensions(width, height, min_size=3)
        if max(width, height) > self.MAX_DIMENSION:
            raise ValueError(f"Halcon Board supports up to {self.MAX_DIMENSION} rows and columns")
        # Earlier HC150 configurations called the center spacing 'pitch'.
        if pitch is not None and spacing is not None and pitch != spacing:
            raise ValueError("Conflicting spacing and legacy pitch")
        if spacing is None:
            spacing = 0.015 if pitch is None else pitch
        self.validate_physical_size(spacing, "spacing")
        if isinstance(spacing, bool) or not np.isfinite(spacing):
            raise ValueError("Spacing must be positive and finite")
        # Old configurations stored the absolute diameter in metres.
        if diameter is not None:
            if diameter_ratio is not None:
                raise ValueError("Specify diameter_ratio or legacy diameter, not both")
            self.validate_physical_size(diameter, "diameter")
            if isinstance(diameter, bool):
                raise ValueError("Invalid circle diameter")
            diameter_ratio = diameter / spacing
        if diameter_ratio is None:
            diameter_ratio = 0.5
        if type(diameter_ratio) not in (int, float) or not 0 < diameter_ratio < 1:
            raise ValueError("diameter_ratio must be strictly between 0 and 1")
        self.width, self.height = width, height
        self.spacing = self.pitch = float(spacing)
        self.diameter_ratio = float(diameter_ratio)
        self.count = width * height
        # The origin is the centroid even when there is no central circle.
        self.grid = np.mgrid[:width, :height].T.reshape(-1, 2).astype(float)
        self.grid -= [(width - 1) / 2, (height - 1) / 2]

    @property
    def diameter(self):
        """Physical mark diameter in metres, derived from the configured ratio."""
        return self.spacing * self.diameter_ratio

    @classmethod
    def get_configuration_schema(cls):
        pattern = cls()
        return dict(
            name=pattern.name,
            description=pattern.description,
            icon=cls.PATTERN_INFO["icon"],
            parameters=[
                dict(
                    name="width",
                    label="Columns (width)",
                    type="integer",
                    default=pattern.width,
                    min=3,
                    max=cls.MAX_DIMENSION,
                    description="Number of circles along X",
                ),
                dict(
                    name="height",
                    label="Rows (height)",
                    type="integer",
                    default=pattern.height,
                    min=3,
                    max=cls.MAX_DIMENSION,
                    description="Number of circles along Y",
                ),
                dict(
                    name="spacing",
                    label="Spacing (m)",
                    type="float",
                    default=pattern.spacing,
                    min=0.000001,
                    step="any",
                    description="Center-to-center distance",
                ),
                dict(
                    name="diameter_ratio",
                    label="Diameter Ratio",
                    type="float",
                    default=pattern.diameter_ratio,
                    min=0,
                    max=1,
                    step="any",
                    description="Circle diameter / center spacing, strictly between 0 and 1",
                ),
            ],
        )

    def get_pattern_size(self):
        return self.width, self.height

    def get_display_name(self):
        return self.name

    def _get_parameters_dict(self):
        return dict(
            width=self.width,
            height=self.height,
            spacing=self.spacing,
            diameter_ratio=self.diameter_ratio,
        )

    @classmethod
    def from_json(cls, json_data):
        params = json_data["parameters"]
        if "diameter_ratio" in params and params["diameter_ratio"] is None:
            raise ValueError("diameter_ratio must be strictly between 0 and 1")
        return cls(
            **{
                k: params[k]
                for k in ("width", "height", "spacing", "diameter_ratio", "pitch", "diameter")
                if k in params
            }
        )

    def generate_object_points(self, point_ids=None):
        return np.column_stack((self.grid * self.spacing, np.zeros(self.count))).astype(np.float32)

    def detect_corners(self, image, **kwargs):
        gray = self.convert_to_grayscale(image)
        # All separated dark marks are holes in the same bright inner region.
        # A second, locally thresholded pass handles uneven illumination.
        for adaptive in (False, True):
            if adaptive:
                block = max(31, min(gray.shape) // 5 | 1)
                mask = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 10
                )
            else:
                mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
            if hierarchy is None:
                continue
            parents = hierarchy[0, :, 3]
            candidates, counts = np.unique(parents, return_counts=True)
            for parent in candidates[(counts >= self.count) & (candidates >= 0)]:
                ellipses = []
                for index in np.flatnonzero(parents == parent):
                    contour = contours[index]
                    area = cv2.contourArea(contour)
                    if area < 15 or len(contour) < 8:
                        continue
                    center, axes, _ = cv2.fitEllipse(contour)
                    minor, major = sorted(axes)
                    if minor < 0.18 * major or not 0.78 < area / (np.pi * minor * major / 4) < 1.15:
                        continue
                    ellipses.append((area, center))
                if len(ellipses) < self.count:
                    continue
                grid = _ordered_grid(
                    [c for _, c in sorted(ellipses, reverse=True)[: self.count]],
                    self.width,
                    self.height,
                )
                if grid is None:
                    continue
                ordered = _orientation(gray, grid)
                if ordered is not None and ordered.shape[:2] == (self.height, self.width):
                    points = _refine(
                        gray, ordered.reshape(-1, 2), self.grid, self.diameter_ratio / 2
                    )
                    if points is not None:
                        return True, points, None
        return False, None, None

    def draw_corners(self, image, corners, point_ids=None):
        if corners is not None:
            points = np.rint(np.asarray(corners).reshape(-1, 2)).astype(np.int32)
            for center in points:
                cv2.circle(image, tuple(center), 3, (40, 220, 100), 1, cv2.LINE_AA)
            cv2.circle(image, tuple(points[0]), 7, (0, 190, 255), 2, cv2.LINE_AA)
            matrix, _ = cv2.findHomography(self.grid, np.asarray(corners).reshape(-1, 2))
            if matrix is None:
                return image
            origin, x, y = np.rint(
                _project([[0, 0], [(self.width - 1) / 2, 0], [0, (self.height - 1) / 2]], matrix)
            ).astype(np.int32)
            for axis, end, color in (("X", x, (30, 45, 240)), ("Y", y, (230, 100, 0))):
                cv2.arrowedLine(image, tuple(origin), tuple(end), color, 2, cv2.LINE_AA)
                cv2.putText(
                    image, axis, tuple(end + [4, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )
        return image

    def generate_pattern_image(self, pixel_per_square=80, border_pixels=0, **kwargs):
        step = int(pixel_per_square)
        margin = int(border_pixels)
        if step < 4 or margin < 0:
            raise ValueError("Use at least four pixels per pitch and a nonnegative margin")
        size = (np.array([self.width, self.height]) + 3) * step + 2 * margin
        image = np.full((size[1], size[0], 3), 255, np.uint8)
        outer = margin + step
        edge = outer + round(0.25 * step)
        for inset, value in ((outer, 0), (edge, 255)):
            cv2.rectangle(image, (inset, inset), tuple(size - inset), (value,) * 3, -1)
        cv2.fillConvexPoly(
            image,
            np.int32([[edge, edge], [edge + step * 0.5, edge], [edge, edge + step * 0.5]]),
            (0, 0, 0),
            cv2.LINE_AA,
        )
        for point in self.grid:
            cv2.circle(
                image,
                tuple(np.rint(size / 2 + point * step).astype(int)),
                max(1, round(step * self.diameter_ratio / 2)),
                (0, 0, 0),
                -1,
                cv2.LINE_AA,
            )
        return image
