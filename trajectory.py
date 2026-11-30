"""Trajectory storage and smoothing."""

from dataclasses import dataclass
import numpy as np
from scipy.signal import savgol_filter


@dataclass
class TrajectoryPoint:
    frame: int
    timestamp: float
    raw_x: float
    raw_y: float
    camera_x: float
    camera_y: float
    world_x: float
    world_y: float
    confidence: float
    camera_motion_dx_px: float = float("nan")
    camera_motion_dy_px: float = float("nan")
    camera_motion_rotation_deg: float = float("nan")
    camera_motion_matches: int = 0
    camera_motion_inliers: int = 0
    camera_motion_inlier_ratio: float = float("nan")
    camera_correction_dx_px: float = 0.0
    camera_correction_dy_px: float = 0.0
    camera_stabilization_status: str = "reference"


class Trajectory:
    def __init__(self) -> None:
        self.points: list[TrajectoryPoint] = []

    def append(self, point: TrajectoryPoint) -> None:
        self.points.append(point)

    def array(self, attribute: str) -> np.ndarray:
        return np.asarray([getattr(point, attribute) for point in self.points], dtype=float)

    def smooth(
        self,
        window: int = 5,
        method: str = "savitzky-golay",
        x_attribute: str = "world_x",
        y_attribute: str = "world_y",
    ) -> tuple[np.ndarray, np.ndarray]:
        x = self.array(x_attribute)
        y = self.array(y_attribute)
        indices = np.arange(len(x))

        def interpolate_missing(values: np.ndarray) -> np.ndarray:
            valid = np.isfinite(values)
            if not valid.any():
                return np.zeros_like(values)
            return np.interp(indices, indices[valid], values[valid])

        x = interpolate_missing(x)
        y = interpolate_missing(y)

        if len(x) < 3:
            return x, y
        window = max(3, min(window, len(x)))
        if window % 2 == 0:
            window -= 1
        if method == "moving-average":
            kernel = np.ones(window) / window
            return np.convolve(x, kernel, mode="same"), np.convolve(y, kernel, mode="same")
        if window >= 3:
            polyorder = min(2, window - 1)
            return (
                savgol_filter(x, window, polyorder),
                savgol_filter(y, window, polyorder),
            )
        return x, y
