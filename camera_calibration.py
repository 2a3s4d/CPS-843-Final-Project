"""Pixel-to-world calibration and perspective correction."""

import cv2
import numpy as np


class CameraCalibration:
    def __init__(self, plate_diameter_m: float = 0.45) -> None:
        if plate_diameter_m <= 0:
            raise ValueError("Plate diameter must be positive.")
        self.plate_diameter_m = plate_diameter_m
        self.pixels_per_meter: float | None = None
        self.homography: np.ndarray | None = None
        self.image_rectification = np.eye(3, dtype=np.float32)
        self.rectification_ratio = 1.0
        self.calibration_method = "uncalibrated"

    def calibrate_from_plate(self, plate_radius_pixels: float) -> float:
        if plate_radius_pixels <= 0:
            raise ValueError("Plate radius must be positive.")
        plate_diameter_pixels = plate_radius_pixels * 2.0
        self.pixels_per_meter = plate_diameter_pixels / self.plate_diameter_m
        self.homography = None
        self.image_rectification = np.eye(3, dtype=np.float32)
        self.rectification_ratio = 1.0
        self.calibration_method = "uniform plate scale"
        return self.pixels_per_meter

    def calibrate_from_rectified_plate(self, plate_radius_pixels: float) -> float:
        if plate_radius_pixels <= 0:
            raise ValueError("Rectified plate radius must be positive.")
        self.pixels_per_meter = plate_radius_pixels * 2.0 / self.plate_diameter_m
        self.homography = None
        self.image_rectification = np.eye(3, dtype=np.float32)
        self.rectification_ratio = 1.0
        self.calibration_method = "vanishing-point single-view metrology"
        return self.pixels_per_meter

    def calibrate_from_ellipse(
        self,
        center_pixels: tuple[float, float],
        major_axis_pixels: float,
        minor_axis_pixels: float,
        angle_degrees: float,
    ) -> float:
        values = np.asarray(
            [*center_pixels, major_axis_pixels, minor_axis_pixels, angle_degrees],
            dtype=float,
        )
        if not np.isfinite(values).all():
            raise ValueError("Ellipse calibration values must be finite.")
        if major_axis_pixels <= 0 or minor_axis_pixels <= 0:
            raise ValueError("Ellipse axes must be positive.")
        if major_axis_pixels < minor_axis_pixels:
            raise ValueError("The major ellipse axis must be at least as large as the minor axis.")

        theta = np.deg2rad(angle_degrees)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
            dtype=float,
        )
        stretch = rotation @ np.diag(
            [1.0, major_axis_pixels / minor_axis_pixels]
        ) @ rotation.T
        center = np.asarray(center_pixels, dtype=float)
        self.image_rectification = np.eye(3, dtype=np.float32)
        self.image_rectification[:2, :2] = stretch.astype(np.float32)
        self.image_rectification[:2, 2] = (
            center - stretch @ center
        ).astype(np.float32)
        self.pixels_per_meter = major_axis_pixels / self.plate_diameter_m
        self.homography = None
        self.rectification_ratio = major_axis_pixels / minor_axis_pixels
        self.calibration_method = "ellipse-based affine rectification (approximate)"
        return self.pixels_per_meter

    def calibrate_from_reference(
        self,
        image_points: np.ndarray,
        world_points_m: np.ndarray,
    ) -> np.ndarray:
        if len(image_points) != len(world_points_m):
            raise ValueError("Image and world point counts must match.")
        if len(image_points) < 4:
            raise ValueError("At least four calibration points are required.")
        self.homography, _ = cv2.findHomography(
            np.asarray(image_points, dtype=np.float32),
            np.asarray(world_points_m, dtype=np.float32),
            method=cv2.RANSAC,
        )
        if self.homography is None:
            raise RuntimeError("Could not estimate calibration homography.")
        self.pixels_per_meter = None
        self.image_rectification = np.eye(3, dtype=np.float32)
        self.rectification_ratio = 1.0
        self.calibration_method = "reference-point homography"
        return self.homography

    def to_world(self, points_pixels: np.ndarray) -> np.ndarray:
        pixels = np.asarray(points_pixels, dtype=np.float32).reshape(-1, 1, 2)
        if self.homography is not None:
            return cv2.perspectiveTransform(pixels, self.homography).reshape(-1, 2)
        if self.pixels_per_meter is not None:
            rectified_pixels = cv2.perspectiveTransform(
                pixels, self.image_rectification
            ).reshape(-1, 2)
            world = rectified_pixels / self.pixels_per_meter
            world[:, 1] *= -1.0
            return world
        raise RuntimeError("Calibrate the camera before converting pixels to meters.")

    def to_image(self, points_world_m: np.ndarray) -> np.ndarray:
        world = np.asarray(points_world_m, dtype=np.float32).reshape(-1, 1, 2)
        if self.homography is not None:
            return cv2.perspectiveTransform(
                world, np.linalg.inv(self.homography).astype(np.float32)
            ).reshape(-1, 2)
        if self.pixels_per_meter is None:
            raise RuntimeError("Calibrate the camera before converting meters to pixels.")
        rectified_pixels = world.reshape(-1, 2) * self.pixels_per_meter
        rectified_pixels[:, 1] *= -1.0
        return cv2.perspectiveTransform(
            rectified_pixels.reshape(-1, 1, 2),
            np.linalg.inv(self.image_rectification).astype(np.float32),
        ).reshape(-1, 2)
