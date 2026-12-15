"""Plate tracking across video frames."""

from abc import ABC, abstractmethod
import math
import cv2
import numpy as np
from barbell_detector import PlateDetection


class PlateTracker(ABC):
    @abstractmethod
    def initialize(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> None:
        pass

    @abstractmethod
    def update(self, frame: np.ndarray) -> tuple[bool, tuple[float, float], float]:
        pass


class CSRTPlateTracker(PlateTracker):
    def __init__(self) -> None:
        self.tracker = cv2.TrackerCSRT_create()

    def initialize(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> None:
        self.tracker.init(frame, box)

    def update(self, frame: np.ndarray) -> tuple[bool, tuple[float, float], float]:
        ok, box = self.tracker.update(frame)
        if not ok:
            return False, (float("nan"), float("nan")), 0.0
        x, y, w, h = box
        center = (float(x + w / 2.0), float(y + h / 2.0))
        confidence = max(0.0, min(1.0, min(w, h) / 100.0))
        return True, center, confidence


class KLTPlateTracker(PlateTracker):
    """Track a plate center from the robust median motion of its corner features."""

    def __init__(
        self,
        max_corners: int = 100,
        minimum_features: int = 4,
        quality_level: float = 0.01,
        min_distance: float = 5.0,
        max_error: float = 40.0,
        forward_backward_threshold: float = 1.5,
    ) -> None:
        if max_corners < 1 or minimum_features < 1 or minimum_features > max_corners:
            raise ValueError("Feature limits must be positive and minimum_features <= max_corners.")
        if (
            not 0.0 < quality_level <= 1.0
            or min_distance <= 0
            or max_error <= 0
            or forward_backward_threshold <= 0
        ):
            raise ValueError("KLT feature and flow thresholds must be positive.")
        self.max_corners = max_corners
        self.minimum_features = minimum_features
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.max_error = max_error
        self.forward_backward_threshold = forward_backward_threshold
        self._previous_gray: np.ndarray | None = None
        self._points: np.ndarray | None = None
        self._center: tuple[float, float] | None = None
        self._box_size: tuple[int, int] | None = None

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame
        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        raise ValueError("KLT tracking expects a grayscale or BGR frame.")

    def _feature_mask(
        self,
        gray: np.ndarray,
        center: tuple[float, float],
        existing_points: np.ndarray | None = None,
    ) -> np.ndarray:
        if self._box_size is None:
            raise RuntimeError("KLT tracker has not been initialized.")
        width, height = self._box_size
        x0 = max(0, int(round(center[0] - width / 2.0)))
        y0 = max(0, int(round(center[1] - height / 2.0)))
        x1 = min(gray.shape[1], int(round(center[0] + width / 2.0)))
        y1 = min(gray.shape[0], int(round(center[1] + height / 2.0)))
        mask = np.zeros(gray.shape, dtype=np.uint8)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 255
        if existing_points is not None:
            for point in existing_points.reshape(-1, 2):
                cv2.circle(
                    mask,
                    (int(round(point[0])), int(round(point[1]))),
                    max(1, int(round(self.min_distance))),
                    0,
                    thickness=-1,
                )
        return mask

    def _add_features(self, gray: np.ndarray, points: np.ndarray | None) -> np.ndarray | None:
        if points is not None and len(points) == 0:
            points = None
        current_count = 0 if points is None else len(points)
        available = self.max_corners - current_count
        if available <= 0 or self._center is None:
            return points
        mask = self._feature_mask(gray, self._center, points)
        new_points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=available,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=7,
            useHarrisDetector=False,
        )
        if new_points is None:
            return points
        if points is None:
            return new_points.astype(np.float32)
        return np.concatenate((points, new_points.astype(np.float32)), axis=0)

    def initialize(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> None:
        x, y, width, height = box
        if width <= 0 or height <= 0:
            raise ValueError("KLT initialization box must have positive dimensions.")
        gray = self._to_gray(frame)
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(gray.shape[1], x + width)
        y1 = min(gray.shape[0], y + height)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("KLT initialization box must overlap the frame.")
        self._box_size = (x1 - x0, y1 - y0)
        self._center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        self._previous_gray = gray
        self._points = self._add_features(gray, None)
        if self._points is None or len(self._points) < self.minimum_features:
            self._previous_gray = None
            self._points = None
            self._center = None
            self._box_size = None
            raise ValueError("KLT initialization found too few trackable features in the box.")

    def update(self, frame: np.ndarray) -> tuple[bool, tuple[float, float], float]:
        if self._previous_gray is None or self._center is None:
            raise RuntimeError("KLT tracker must be initialized before update.")
        gray = self._to_gray(frame)
        if gray.shape != self._previous_gray.shape:
            raise ValueError("KLT update frames must have the same dimensions.")
        if self._points is None:
            self._previous_gray = gray
            self._points = self._add_features(gray, None)
            return False, (float("nan"), float("nan")), 0.0

        next_points, forward_status, forward_error = cv2.calcOpticalFlowPyrLK(
            self._previous_gray,
            gray,
            self._points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if next_points is None or forward_status is None:
            next_points = np.empty((0, 1, 2), dtype=np.float32)
            valid_points = next_points
            displacements = np.empty((0, 2), dtype=np.float32)
            forward_backward_errors = np.empty(0, dtype=np.float32)
        else:
            backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
                gray,
                self._previous_gray,
                next_points,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(
                    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    30,
                    0.01,
                ),
            )
            if backward_points is None or backward_status is None:
                valid = np.zeros(len(self._points), dtype=bool)
                forward_backward_errors = np.full(
                    len(self._points),
                    np.inf,
                    dtype=np.float32,
                )
            else:
                forward_backward_errors = np.linalg.norm(
                    self._points.reshape(-1, 2) - backward_points.reshape(-1, 2),
                    axis=1,
                )
                valid = (
                    (forward_status.reshape(-1) != 0)
                    & (backward_status.reshape(-1) != 0)
                    & (forward_backward_errors <= self.forward_backward_threshold)
                )
            if forward_error is not None:
                valid &= forward_error.reshape(-1) <= self.max_error
            next_xy = next_points.reshape(-1, 2)
            valid &= (
                (next_xy[:, 0] >= 0)
                & (next_xy[:, 0] < gray.shape[1])
                & (next_xy[:, 1] >= 0)
                & (next_xy[:, 1] < gray.shape[0])
            )
            valid_points = next_points[valid].astype(np.float32)
            displacements = (
                next_xy[valid] - self._points.reshape(-1, 2)[valid]
            ).astype(np.float32)
            forward_backward_errors = forward_backward_errors[valid]

        self._previous_gray = gray
        if len(displacements) < self.minimum_features:
            self._points = self._add_features(gray, valid_points)
            return False, (float("nan"), float("nan")), 0.0

        median_displacement = np.median(displacements, axis=0)
        residuals = np.linalg.norm(displacements - median_displacement, axis=1)
        inliers = residuals <= max(2.0, self.forward_backward_threshold * 2.0)
        if int(np.count_nonzero(inliers)) < self.minimum_features:
            self._points = self._add_features(gray, valid_points)
            return False, (float("nan"), float("nan")), 0.0

        median_displacement = np.median(displacements[inliers], axis=0)
        self._center = (
            self._center[0] + float(median_displacement[0]),
            self._center[1] + float(median_displacement[1]),
        )
        retained_points = valid_points[inliers]
        self._points = self._add_features(gray, retained_points)
        feature_confidence = min(1.0, len(retained_points) / 20.0)
        flow_confidence = float(
            np.exp(
                -np.median(forward_backward_errors[inliers])
                / self.forward_backward_threshold
            )
        )
        confidence = float(np.clip(feature_confidence * flow_confidence, 0.0, 1.0))
        return True, self._center, confidence


def is_motion_consistent(
    observed_center: tuple[float, float],
    predicted_center: tuple[float, float],
    plate_radius_px: float,
    pixels_per_meter: float,
    fps: float,
    elapsed_frames: int = 1,
    maximum_acceleration_m_s2: float = 25.0,
) -> bool:
    if (
        plate_radius_px <= 0
        or pixels_per_meter <= 0
        or fps <= 0
        or elapsed_frames <= 0
        or maximum_acceleration_m_s2 <= 0
    ):
        raise ValueError("Motion-gate parameters must be positive.")
    elapsed_seconds = elapsed_frames / fps
    acceleration_allowance_px = (
        pixels_per_meter
        * 0.5
        * maximum_acceleration_m_s2
        * elapsed_seconds**2
    )
    tolerance_px = max(plate_radius_px * 0.25, acceleration_allowance_px)
    return (
        math.hypot(
            observed_center[0] - predicted_center[0],
            observed_center[1] - predicted_center[1],
        )
        <= tolerance_px
    )


def detector_point_to_tracker_box(
    detection: PlateDetection,
    frame: np.ndarray,
) -> tuple[int, int, int, int]:
    """Build a padded tracker box from the fitted plate ellipse when available."""
    height, width = frame.shape[:2]
    if detection.ellipse_axes is not None:
        major_axis, minor_axis = detection.ellipse_axes
        angle = math.radians(detection.ellipse_angle_degrees)
        box_width = math.ceil(
            math.hypot(
                major_axis * math.cos(angle),
                minor_axis * math.sin(angle),
            )
            * 1.15
        )
        box_height = math.ceil(
            math.hypot(
                major_axis * math.sin(angle),
                minor_axis * math.cos(angle),
            )
            * 1.15
        )
    else:
        box_width = box_height = int(max(40, detection.radius * 2.4))

    box_x = int(max(0, detection.x - box_width / 2.0))
    box_y = int(max(0, detection.y - box_height / 2.0))
    box_width = int(min(box_width, width - box_x))
    box_height = int(min(box_height, height - box_y))
    return box_x, box_y, box_width, box_height
