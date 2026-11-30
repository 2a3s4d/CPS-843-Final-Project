"""Plate localization using manual selection or preprocessed Hough circles."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PlateDetection:
    x: float
    y: float
    radius: float
    confidence: float
    ellipse_axes: tuple[float, float] | None = None
    ellipse_angle_degrees: float = 0.0


class PlateDetector(ABC):
    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        expected_center: tuple[float, float] | None = None,
    ) -> PlateDetection | None:
        """Return the plate center, radius, and confidence, or None."""


class ManualPlateDetector(PlateDetector):
    def detect(
        self,
        frame: np.ndarray,
        expected_center: tuple[float, float] | None = None,
    ) -> PlateDetection | None:
        window = "Select plate, press ENTER or SPACE"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        selection = cv2.selectROI(window, frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow(window)
        x, y, width, height = selection
        if width <= 0 or height <= 0:
            return None
        radius = min(width, height) / 2.0
        return PlateDetection(
            float(x + width / 2.0),
            float(y + height / 2.0),
            float(radius),
            1.0,
        )


class HoughPlateDetector(PlateDetector):
    def __init__(self, min_radius: int = 20, max_radius: int = 250) -> None:
        if min_radius <= 0 or max_radius < min_radius:
            raise ValueError("Circle radius limits must be positive and ordered.")
        self.min_radius = min_radius
        self.max_radius = max_radius

    @staticmethod
    def _edge_support(edges: np.ndarray, x: float, y: float, radius: float) -> float:
        height, width = edges.shape
        angles = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
        support = 0
        for offset in (-2, -1, 0, 1, 2):
            xs = np.rint(x + (radius + offset) * np.cos(angles)).astype(int)
            ys = np.rint(y + (radius + offset) * np.sin(angles)).astype(int)
            valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            support += int(np.count_nonzero(edges[ys[valid], xs[valid]]))
        return support / (5.0 * len(angles))

    @staticmethod
    def _ellipse_edge_support(
        edges: np.ndarray,
        center_x: float,
        center_y: float,
        width: float,
        height: float,
        angle_degrees: float,
    ) -> float:
        image_height, image_width = edges.shape
        angles = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
        theta = np.deg2rad(angle_degrees)
        major_radius = width / 2.0
        minor_radius = height / 2.0
        local_x = major_radius * np.cos(angles)
        local_y = minor_radius * np.sin(angles)
        xs = np.rint(
            center_x + local_x * np.cos(theta) - local_y * np.sin(theta)
        ).astype(int)
        ys = np.rint(
            center_y + local_x * np.sin(theta) + local_y * np.cos(theta)
        ).astype(int)
        valid = (xs >= 0) & (xs < image_width) & (ys >= 0) & (ys < image_height)
        dilated = cv2.dilate(edges, np.ones((5, 5), dtype=np.uint8))
        return float(np.count_nonzero(dilated[ys[valid], xs[valid]]) / len(angles))

    def detect(
        self,
        frame: np.ndarray,
        expected_center: tuple[float, float] | None = None,
    ) -> PlateDetection | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced = cv2.bilateralFilter(enhanced, d=9, sigmaColor=50, sigmaSpace=50)
        edges = cv2.Canny(enhanced, 50, 140)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturated = cv2.inRange(
            hsv,
            np.array([0, 65, 30], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        plate_color_masks = [
            cv2.inRange(hsv, np.array([30, 60, 30], dtype=np.uint8), np.array([95, 255, 255], dtype=np.uint8)),
            cv2.bitwise_or(
                cv2.inRange(hsv, np.array([0, 60, 30], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8)),
                cv2.inRange(hsv, np.array([168, 60, 30], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8)),
            ),
            cv2.inRange(hsv, np.array([90, 60, 30], dtype=np.uint8), np.array([135, 255, 255], dtype=np.uint8)),
        ]

        height, width = gray.shape
        minimum_distance = max(30, int(min(width, height) * 0.12))
        candidates: list[tuple[float, float, float, float, float, float, float, bool]] = []
        for threshold in (42, 34, 27):
            circles = cv2.HoughCircles(
                enhanced,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=minimum_distance,
                param1=110,
                param2=threshold,
                minRadius=self.min_radius,
                maxRadius=self.max_radius,
            )
            if circles is not None:
                for circle in circles[0]:
                    x, y, radius = map(float, circle)
                    if radius >= self.min_radius:
                        candidates.append(
                            (x, y, radius, radius * 2.0, radius * 2.0, 0.0, 0.0, False)
                        )

        minimum_area = max(120.0, np.pi * self.min_radius**2 * 0.25)
        maximum_area = np.pi * self.max_radius**2
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        for color_mask in plate_color_masks:
            color_mask = cv2.morphologyEx(
                color_mask,
                cv2.MORPH_CLOSE,
                close_kernel,
                iterations=2,
            )
            contours, _ = cv2.findContours(
                color_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_NONE,
            )
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < minimum_area or area > maximum_area or len(contour) < 5:
                    continue
                (x, y), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
                if axis_a < axis_b:
                    axis_a, axis_b = axis_b, axis_a
                    angle = (angle + 90.0) % 180.0
                major_axis, minor_axis = max(axis_a, axis_b), min(axis_a, axis_b)
                radius = np.sqrt(axis_a * axis_b) / 2.0
                fill_ratio = area / (np.pi * axis_a * axis_b / 4.0)
                if (
                    radius < self.min_radius
                    or radius > self.max_radius
                    or minor_axis < self.min_radius * 1.5
                    or major_axis / max(minor_axis, 1.0) > 2.8
                    or not 0.35 <= fill_ratio <= 1.25
                ):
                    continue
                candidates.append(
                    (
                        float(x),
                        float(y),
                        float(radius),
                        float(axis_a),
                        float(axis_b),
                        float(angle),
                        float(fill_ratio),
                        True,
                    )
                )

        if not candidates:
            return None

        # Merge near-identical candidates returned by different Hough thresholds.
        unique: list[tuple[float, float, float, float, float, float, float, bool]] = []
        for candidate in candidates:
            x, y, radius = candidate[:3]
            duplicate_index = next(
                (
                    index
                    for index, other in enumerate(unique)
                    if np.hypot(x - other[0], y - other[1]) < max(8.0, radius * 0.12)
                    and abs(radius - other[2]) < max(6.0, radius * 0.12)
                ),
                None,
            )
            if duplicate_index is None:
                unique.append(candidate)
            elif candidate[7] and not unique[duplicate_index][7]:
                unique[duplicate_index] = candidate

        x0, y0 = expected_center or (width * 0.48, height * 0.60)
        expected_radius = max(self.min_radius * 1.5, min(width, height) * 0.08)

        def candidate_score(
            candidate: tuple[float, float, float, float, float, float, float, bool]
        ) -> float:
            x, y, radius, axis_a, axis_b, angle, fill_ratio, _ = candidate
            bounding_radius = max(axis_a, axis_b) / 2.0
            if (
                x - bounding_radius < 0
                or y - bounding_radius < 0
                or x + bounding_radius >= width
                or y + bounding_radius >= height
            ):
                return -1.0
            center_distance = np.hypot(x - x0, y - y0) / np.hypot(width, height)
            if center_distance > 0.32:
                return -1.0
            if abs(axis_a - axis_b) < 1.0:
                edge_support = self._edge_support(edges, x, y, radius)
            else:
                edge_support = self._ellipse_edge_support(
                    edges, x, y, axis_a, axis_b, angle
                )
            sample_count = 64
            sample_angles = np.linspace(0.0, 2.0 * np.pi, sample_count, endpoint=False)
            xs = np.rint(x + radius * np.cos(sample_angles)).astype(int)
            ys = np.rint(y + radius * np.sin(sample_angles)).astype(int)
            valid_samples = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            saturation_support = float(np.mean(saturated[ys[valid_samples], xs[valid_samples]] > 0))
            size_score = float(
                np.exp(
                    -0.5
                    * (np.log(max(radius, 1.0) / max(expected_radius, 1.0)) / 0.4) ** 2
                )
            )
            shape_score = fill_ratio if fill_ratio > 0 else 0.5
            # Prefer a large, well-supported colored ellipse when several plates are visible.
            foreground_ellipse_bonus = (
                0.25
                if (
                    expected_center is None
                    and candidate[7]
                    and radius >= expected_radius * 1.2
                    and fill_ratio >= 0.85
                    and edge_support >= 0.35
                )
                else 0.0
            )
            return (
                0.30 * edge_support
                + 0.30 * saturation_support
                + 0.30 * size_score
                + 0.10 * shape_score
                - 0.45 * center_distance
                + foreground_ellipse_bonus
            )

        best = max(unique, key=candidate_score)
        x, y, radius = best[:3]
        score = candidate_score(best)
        if radius <= 0:
            return None
        confidence = float(np.clip((score + 0.2) / 0.65, 0.0, 1.0))
        ellipse_axes = (best[3], best[4]) if best[7] else None
        return PlateDetection(x, y, radius, confidence, ellipse_axes, best[5])
