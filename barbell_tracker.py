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
