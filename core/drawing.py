"""Resolution-aware annotation sizes; measured image coordinates stay unchanged."""

import cv2
import numpy as np


class DrawingStyle:
    """Use the toolkit's 960x540 examples as the nominal annotation canvas.

    Uniformly scaling an image scales its annotations by the same amount. The
    smaller viewport ratio keeps legends within portrait or non-16:9 images.
    Coordinates passed to drawing methods are always full-resolution pixels;
    only fonts, radii, strokes and explicitly requested UI offsets are scaled.
    """

    def __init__(self, image):
        height, width = image.shape[:2]
        self.scale = min(width / 960.0, height / 540.0)

    def px(self, value):
        return int(round(value * self.scale))

    def stroke(self, value):
        return value if value < 0 else max(1, self.px(value))

    def putText(self, image, text, origin, font, fontScale, color, thickness=1, **kwargs):
        return cv2.putText(
            image,
            text,
            origin,
            font,
            fontScale * self.scale,
            color,
            self.stroke(thickness),
            **kwargs,
        )

    def getTextSize(self, text, font, fontScale, thickness):
        return cv2.getTextSize(text, font, fontScale * self.scale, self.stroke(thickness))

    def circle(self, image, center, radius, color, thickness=1, **kwargs):
        return cv2.circle(
            image, center, max(1, self.px(radius)), color, self.stroke(thickness), **kwargs
        )

    def line(self, image, start, end, color, thickness=1, **kwargs):
        return cv2.line(image, start, end, color, self.stroke(thickness), **kwargs)

    def arrowedLine(self, image, start, end, color, thickness=1, **kwargs):
        return cv2.arrowedLine(image, start, end, color, self.stroke(thickness), **kwargs)

    def drawMarker(
        self,
        image,
        position,
        color,
        markerType=cv2.MARKER_CROSS,
        markerSize=20,
        thickness=1,
        **kwargs,
    ):
        return cv2.drawMarker(
            image,
            position,
            color,
            markerType,
            max(1, self.px(markerSize)),
            self.stroke(thickness),
            **kwargs,
        )

    def polylines(self, image, points, closed, color, thickness=1, **kwargs):
        return cv2.polylines(image, points, closed, color, self.stroke(thickness), **kwargs)

    def chessboard(self, image, pattern_size, corners):
        if self.scale == 1:
            return cv2.drawChessboardCorners(image, pattern_size, corners, True)
        colors = (
            (0, 0, 255),
            (0, 128, 255),
            (0, 200, 200),
            (0, 255, 0),
            (200, 200, 0),
            (255, 0, 0),
            (255, 0, 255),
        )
        points = np.rint(np.asarray(corners).reshape(-1, 2)).astype(int)
        for i, point in enumerate(points):
            color = colors[(i // pattern_size[0]) % len(colors)]
            if i:
                self.line(image, tuple(points[i - 1]), tuple(point), color)
            self.circle(image, tuple(point), 4, color)
            self.drawMarker(image, tuple(point), color, cv2.MARKER_CROSS, 8)
        return image

    def charuco(self, image, corners, ids):
        if self.scale == 1:
            return cv2.aruco.drawDetectedCornersCharuco(image, corners, ids, (0, 0, 255))
        for point, identity in zip(np.asarray(corners).reshape(-1, 2), np.asarray(ids).ravel()):
            x, y = np.rint(point).astype(int)
            self.drawMarker(image, (x, y), (0, 0, 255), cv2.MARKER_SQUARE, 6)
            self.putText(
                image,
                str(identity),
                (x + self.px(5), y - self.px(5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
            )
        return image

    def markers(self, image, corners, ids=None):
        if self.scale == 1:
            return cv2.aruco.drawDetectedMarkers(image, corners, ids)
        for i, marker in enumerate(corners):
            points = np.rint(np.asarray(marker).reshape(-1, 2)).astype(np.int32)
            self.polylines(image, [points], True, (0, 255, 0))
            self.drawMarker(image, tuple(points[0]), (0, 0, 255), cv2.MARKER_SQUARE, 6)
            if ids is not None:
                center = np.rint(np.asarray(marker).reshape(-1, 2).mean(axis=0)).astype(int)
                self.putText(
                    image,
                    str(np.asarray(ids).ravel()[i]),
                    tuple(center),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                )
        return image
