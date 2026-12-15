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
    hub_center: tuple[float, float] | None = None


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
        dilated_edges: np.ndarray,
        center_x: float,
        center_y: float,
        width: float,
        height: float,
        angle_degrees: float,
    ) -> float:
        image_height, image_width = dilated_edges.shape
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
        return float(
            np.count_nonzero(dilated_edges[ys[valid], xs[valid]]) / len(angles)
        )

    @staticmethod
    def _normalize_ellipse(
        ellipse: tuple[tuple[float, float], tuple[float, float], float],
    ) -> tuple[float, float, float, float, float]:
        (center_x, center_y), (axis_a, axis_b), angle = ellipse
        if axis_a < axis_b:
            axis_a, axis_b = axis_b, axis_a
            angle = (angle + 90.0) % 180.0
        return center_x, center_y, axis_a, axis_b, angle

    @classmethod
    def _ellipse_residuals(
        cls,
        points: np.ndarray,
        ellipse: tuple[tuple[float, float], tuple[float, float], float],
    ) -> np.ndarray:
        center_x, center_y, axis_a, axis_b, angle = cls._normalize_ellipse(ellipse)
        major_radius = axis_a / 2.0
        minor_radius = axis_b / 2.0
        theta = np.deg2rad(angle)
        offsets = points.astype(np.float64) - (center_x, center_y)
        local_x = offsets[:, 0] * np.cos(theta) + offsets[:, 1] * np.sin(theta)
        local_y = -offsets[:, 0] * np.sin(theta) + offsets[:, 1] * np.cos(theta)
        normalized_radius = np.sqrt(
            (local_x / major_radius) ** 2 + (local_y / minor_radius) ** 2
        )
        distance_from_center = np.hypot(local_x, local_y)
        direction_x = np.divide(
            local_x,
            distance_from_center,
            out=np.zeros_like(local_x),
            where=distance_from_center > 1e-8,
        )
        direction_y = np.divide(
            local_y,
            distance_from_center,
            out=np.zeros_like(local_y),
            where=distance_from_center > 1e-8,
        )
        boundary_radius = 1.0 / np.sqrt(
            direction_x**2 / major_radius**2
            + direction_y**2 / minor_radius**2
        )
        return np.abs(normalized_radius - 1.0) * boundary_radius

    def _fit_ellipse_with_outlier_rejection(
        self,
        contour: np.ndarray,
        initial_fit: tuple[tuple[float, float], tuple[float, float], float],
    ) -> tuple[tuple[float, float], tuple[float, float], float] | None:
        points = contour.reshape(-1, 2).astype(np.float32)
        inlier_threshold = max(3.0, self.min_radius * 0.05)
        if float(np.median(self._ellipse_residuals(points, initial_fit))) <= inlier_threshold * 1.5:
            return None

        sample_count = min(len(points), 256)
        sample_indices = np.linspace(0, len(points) - 1, sample_count, dtype=int)
        sample_points = points[sample_indices]
        random = np.random.default_rng(42)
        best_fit = None
        best_count = 0
        best_median_error = float("inf")

        for _ in range(120):
            sample = sample_points[
                random.choice(sample_count, size=5, replace=False)
            ].reshape(-1, 1, 2)
            try:
                fit = cv2.fitEllipse(sample)
            except cv2.error:
                continue
            _, _, axis_a, axis_b, _ = self._normalize_ellipse(fit)
            if axis_b < self.min_radius or axis_a / max(axis_b, 1.0) > 6.0:
                continue

            residuals = self._ellipse_residuals(sample_points, fit)
            inliers = residuals <= inlier_threshold
            inlier_count = int(np.count_nonzero(inliers))
            if inlier_count < 5:
                continue
            median_error = float(np.median(residuals[inliers]))
            if (
                inlier_count > best_count
                or (inlier_count == best_count and median_error < best_median_error)
            ):
                best_fit = fit
                best_count = inlier_count
                best_median_error = median_error

        if best_fit is None:
            return None

        inliers = self._ellipse_residuals(points, best_fit) <= inlier_threshold
        for _ in range(3):
            if int(np.count_nonzero(inliers)) < 5:
                return None
            try:
                best_fit = cv2.fitEllipse(
                    points[inliers].reshape(-1, 1, 2)
                )
            except cv2.error:
                return None
            inliers = self._ellipse_residuals(points, best_fit) <= inlier_threshold

        inlier_count = int(np.count_nonzero(inliers))
        inlier_fraction = inlier_count / len(points)
        if inlier_count < 20 or inlier_fraction < 0.25:
            return None
        return best_fit

    @classmethod
    def _detect_hub(
        cls,
        gray: np.ndarray,
        center_x: float,
        center_y: float,
        plate_radius: float,
    ) -> tuple[float, float] | None:
        search_radius = max(5, int(round(plate_radius * 0.42)))
        x0 = max(0, int(round(center_x)) - search_radius)
        y0 = max(0, int(round(center_y)) - search_radius)
        x1 = min(gray.shape[1], int(round(center_x)) + search_radius + 1)
        y1 = min(gray.shape[0], int(round(center_y)) + search_radius + 1)
        roi = gray[y0:y1, x0:x1]
        minimum_radius = max(3, int(round(plate_radius * 0.08)))
        maximum_radius = max(minimum_radius, int(round(plate_radius * 0.35)))
        blurred = cv2.GaussianBlur(roi, (9, 9), 2.0)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(5.0, plate_radius * 0.12),
            param1=100,
            param2=max(8, int(round(plate_radius * 0.12))),
            minRadius=minimum_radius,
            maxRadius=maximum_radius,
        )
        if circles is None:
            return None

        edges = cv2.Canny(blurred, 40, 120)
        candidates = []
        for circle_x, circle_y, radius in circles[0]:
            absolute_x = float(circle_x + x0)
            absolute_y = float(circle_y + y0)
            distance = float(np.hypot(absolute_x - center_x, absolute_y - center_y))
            if distance > plate_radius * 0.2:
                continue
            support = cls._edge_support(edges, float(circle_x), float(circle_y), float(radius))
            if support >= 0.16:
                candidates.append((support - distance / max(plate_radius, 1.0), absolute_x, absolute_y))
        if not candidates:
            return None
        _, hub_x, hub_y = max(candidates)
        return hub_x, hub_y

    def detect(
        self,
        frame: np.ndarray,
        expected_center: tuple[float, float] | None = None,
    ) -> PlateDetection | None:
        candidates = self.detect_candidates(frame, expected_center)
        if not candidates:
            return None
        return self.with_hub_center(frame, candidates[0])

    def detect_candidates(
        self,
        frame: np.ndarray,
        expected_center: tuple[float, float] | None = None,
    ) -> list[PlateDetection]:
        """Return viable plate candidates ordered from highest to lowest score."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced = cv2.bilateralFilter(enhanced, d=9, sigmaColor=50, sigmaSpace=50)
        edges = cv2.Canny(enhanced, 50, 140)
        dilated_edges = cv2.dilate(edges, np.ones((5, 5), dtype=np.uint8))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturated = cv2.inRange(
            hsv,
            np.array([0, 65, 30], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        plate_color_masks = [
            cv2.bitwise_or(
                cv2.inRange(hsv, np.array([0, 60, 30], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8)),
                cv2.inRange(hsv, np.array([168, 60, 30], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8)),
            ),
            cv2.inRange(hsv, np.array([90, 60, 30], dtype=np.uint8), np.array([135, 255, 255], dtype=np.uint8)),
            cv2.inRange(hsv, np.array([20, 60, 30], dtype=np.uint8), np.array([35, 255, 255], dtype=np.uint8)),
            cv2.inRange(hsv, np.array([36, 60, 30], dtype=np.uint8), np.array([89, 255, 255], dtype=np.uint8)),
            cv2.inRange(hsv, np.array([0, 0, 150], dtype=np.uint8), np.array([179, 59, 255], dtype=np.uint8)),
            cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8), np.array([179, 255, 60], dtype=np.uint8)),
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
        ellipse_contours: dict[
            tuple[float, float, float, float, float, float, float, bool],
            np.ndarray,
        ] = {}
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
                ellipse = cv2.fitEllipse(contour)
                x, y, axis_a, axis_b, angle = self._normalize_ellipse(ellipse)
                major_axis, minor_axis = max(axis_a, axis_b), min(axis_a, axis_b)
                radius = np.sqrt(axis_a * axis_b) / 2.0
                fill_ratio = area / (np.pi * axis_a * axis_b / 4.0)
                if (
                    radius < self.min_radius
                    or radius > self.max_radius
                    or minor_axis < self.min_radius
                    or major_axis / max(minor_axis, 1.0) > 6.0
                    or not 0.35 <= fill_ratio <= 1.25
                ):
                    continue
                candidate = (
                    float(x),
                    float(y),
                    float(radius),
                    float(axis_a),
                    float(axis_b),
                    float(angle),
                    float(fill_ratio),
                    True,
                )
                candidates.append(candidate)
                ellipse_contours[candidate] = contour

        if not candidates:
            return []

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
                    dilated_edges, x, y, axis_a, axis_b, angle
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
                + 0.10 * min(shape_score, 1.0)
                - 0.45 * center_distance
                + foreground_ellipse_bonus
            )

        robust_fit_attempts = 0
        for candidate in sorted(unique, key=candidate_score, reverse=True):
            if not candidate[7]:
                continue
            contour = ellipse_contours.get(candidate)
            if contour is None:
                continue
            robust_fit_attempts += 1
            if robust_fit_attempts > 4:
                break

            robust_fit = self._fit_ellipse_with_outlier_rejection(
                contour,
                (
                    (candidate[0], candidate[1]),
                    (candidate[3], candidate[4]),
                    candidate[5],
                ),
            )
            if robust_fit is None:
                continue
            ellipse = robust_fit
            x, y, axis_a, axis_b, angle = self._normalize_ellipse(ellipse)
            major_axis, minor_axis = max(axis_a, axis_b), min(axis_a, axis_b)
            radius = np.sqrt(axis_a * axis_b) / 2.0
            fill_ratio = cv2.contourArea(contour) / (np.pi * axis_a * axis_b / 4.0)
            if (
                radius < self.min_radius
                or radius > self.max_radius
                or minor_axis < self.min_radius
                or major_axis / max(minor_axis, 1.0) > 6.0
                or not 0.35 <= fill_ratio <= 1.75
            ):
                continue
            refined = (
                float(x),
                float(y),
                float(radius),
                float(axis_a),
                float(axis_b),
                float(angle),
                float(fill_ratio),
                True,
            )
            unique[unique.index(candidate)] = refined

        ranked = sorted(unique, key=candidate_score, reverse=True)
        detections = []
        for candidate in ranked:
            score = candidate_score(candidate)
            if score <= -1.0:
                continue
            x, y, radius, axis_a, axis_b, angle, _, is_ellipse = candidate
            if radius <= 0:
                continue
            confidence = float(np.clip((score + 0.2) / 0.65, 0.0, 1.0))
            detections.append(
                PlateDetection(
                    x,
                    y,
                    radius,
                    confidence,
                    (axis_a, axis_b) if is_ellipse else None,
                    angle,
                )
            )
        return detections

    def with_hub_center(
        self,
        frame: np.ndarray,
        detection: PlateDetection,
    ) -> PlateDetection:
        """Return a detection with its visible hub center localized when possible."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hub_center = self._detect_hub(
            gray,
            detection.x,
            detection.y,
            detection.radius,
        )
        return PlateDetection(
            detection.x,
            detection.y,
            detection.radius,
            detection.confidence,
            detection.ellipse_axes,
            detection.ellipse_angle_degrees,
            hub_center,
        )
