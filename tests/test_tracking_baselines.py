import unittest

import cv2
import numpy as np

from barbell_detector import HoughPlateDetector, PlateDetection
from camera_calibration import CameraCalibration
from camera_stabilization import CameraStabilizer
from barbell_tracker import detector_point_to_tracker_box
from plane_rectification import (
    detect_plane_candidates,
    frame_transform_with_bounds,
)
from visualization import build_rectified_frame_transforms


class PlateDetectorTests(unittest.TestCase):
    def test_detects_oblique_colored_plate_instead_of_floor_distractor(self) -> None:
        frame = np.full((832, 464, 3), 110, dtype=np.uint8)
        cv2.ellipse(frame, (98, 490), (45, 32), 15, 0, 360, (35, 210, 35), -1)
        cv2.ellipse(frame, (98, 490), (45, 32), 15, 0, 360, (10, 10, 10), 3)
        cv2.circle(frame, (122, 807), 24, (180, 180, 180), 4)

        detection = HoughPlateDetector(15, 232).detect(frame)

        self.assertIsNotNone(detection)
        self.assertLess(np.hypot(detection.x - 98, detection.y - 490), 15)
        self.assertIsNotNone(detection.ellipse_axes)
        self.assertGreater(detection.ellipse_axes[0], detection.ellipse_axes[1])

    def test_prefers_large_foreground_ellipse_over_smaller_rear_plate(self) -> None:
        frame = np.full((832, 464, 3), 110, dtype=np.uint8)
        cv2.ellipse(frame, (170, 500), (35, 25), 0, 0, 360, (255, 0, 0), -1)
        cv2.ellipse(frame, (320, 590), (65, 45), 0, 0, 360, (255, 0, 0), -1)

        detection = HoughPlateDetector(15, 232).detect(frame)

        self.assertIsNotNone(detection)
        self.assertLess(np.hypot(detection.x - 320, detection.y - 590), 15)


class PlateTrackerTests(unittest.TestCase):
    def test_tracker_box_uses_rotated_ellipse_bounds(self) -> None:
        detection = PlateDetection(
            150.0,
            150.0,
            70.0,
            1.0,
            ellipse_axes=(200.0, 100.0),
            ellipse_angle_degrees=0.0,
        )

        x, y, width, height = detector_point_to_tracker_box(
            detection, np.zeros((300, 300, 3), dtype=np.uint8)
        )

        self.assertLessEqual(x, 50)
        self.assertLessEqual(y, 93)
        self.assertGreaterEqual(width, 230)
        self.assertGreaterEqual(height, 115)
        self.assertLess(width, height * 2.1)


class CameraCalibrationTests(unittest.TestCase):
    def test_ellipse_rectification_equalizes_axes_and_round_trips_points(self) -> None:
        calibration = CameraCalibration(plate_diameter_m=0.4)
        center = np.array([100.0, 200.0])
        major_axis, minor_axis, angle = 80.0, 40.0, 30.0
        calibration.calibrate_from_ellipse(
            tuple(center), major_axis, minor_axis, angle
        )

        theta = np.deg2rad(angle)
        major_direction = np.array([np.cos(theta), np.sin(theta)])
        minor_direction = np.array([-np.sin(theta), np.cos(theta)])
        ellipse_points = np.array(
            [
                center,
                center + major_direction * major_axis / 2.0,
                center + minor_direction * minor_axis / 2.0,
            ],
            dtype=np.float32,
        )
        rectified = cv2.perspectiveTransform(
            ellipse_points.reshape(-1, 1, 2), calibration.image_rectification
        ).reshape(-1, 2)

        major_radius = np.linalg.norm(rectified[1] - rectified[0])
        minor_radius = np.linalg.norm(rectified[2] - rectified[0])
        self.assertAlmostEqual(major_radius, minor_radius, places=4)
        world = calibration.to_world(ellipse_points)
        recovered = calibration.to_image(world)
        np.testing.assert_allclose(recovered, ellipse_points, atol=1e-4)

    def test_rectified_plate_scale_uses_known_diameter(self) -> None:
        calibration = CameraCalibration(plate_diameter_m=0.4)

        scale = calibration.calibrate_from_rectified_plate(80.0)

        self.assertAlmostEqual(scale, 400.0)
        self.assertEqual(calibration.calibration_method, "vanishing-point single-view metrology")


class VanishingPointRectificationTests(unittest.TestCase):
    def test_recovers_orthogonal_vanishing_points_from_projected_plane(self) -> None:
        width, height = 640, 480
        focal = 800.0
        intrinsic = np.array(
            [
                [focal, 0.0, width / 2.0],
                [0.0, focal, height / 2.0],
                [0.0, 0.0, 1.0],
            ]
        )
        angle_x, angle_y = np.deg2rad([22.0, -32.0])
        rotation_x = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(angle_x), -np.sin(angle_x)],
                [0.0, np.sin(angle_x), np.cos(angle_x)],
            ]
        )
        rotation_y = np.array(
            [
                [np.cos(angle_y), 0.0, np.sin(angle_y)],
                [0.0, 1.0, 0.0],
                [-np.sin(angle_y), 0.0, np.cos(angle_y)],
            ]
        )
        rotation = rotation_y @ rotation_x
        translation = np.array([0.0, 0.0, 8.0])
        frame = np.full((height, width, 3), 255, dtype=np.uint8)

        def project(points: np.ndarray) -> np.ndarray:
            camera_points = (rotation @ points.T).T + translation
            image_points = (intrinsic @ camera_points.T).T
            return image_points[:, :2] / image_points[:, 2, None]

        for y in np.linspace(-2.2, 2.2, 9):
            line = project(np.array([[-3.5, y, 0.0], [3.5, y, 0.0]]))
            cv2.line(
                frame,
                tuple(np.rint(line[0]).astype(int)),
                tuple(np.rint(line[1]).astype(int)),
                (0, 0, 0),
                2,
            )
        for x in np.linspace(-3.2, 3.2, 9):
            line = project(np.array([[x, -2.5, 0.0], [x, 2.5, 0.0]]))
            cv2.line(
                frame,
                tuple(np.rint(line[0]).astype(int)),
                tuple(np.rint(line[1]).astype(int)),
                (0, 0, 0),
                2,
            )

        candidates = detect_plane_candidates(frame)

        self.assertTrue(candidates)
        candidate = candidates[0]
        self.assertAlmostEqual(candidate.focal_length_px, focal, delta=80.0)
        for vanishing_point in candidate.vanishing_points:
            rectified_direction = candidate.homography @ np.array(
                [vanishing_point[0], vanishing_point[1], 1.0]
            )
            self.assertLess(abs(float(rectified_direction[2])), 1e-6)
        transform, size = frame_transform_with_bounds(
            candidate.homography, width, height
        )
        self.assertEqual(transform.shape, (3, 3))
        self.assertLess(size[0] * size[1], width * height * 20)


class RectifiedVideoTests(unittest.TestCase):
    def test_shared_canvas_contains_frames_after_rectification(self) -> None:
        camera_transforms = [
            np.eye(3, dtype=np.float32),
            np.array(
                [[1.0, 0.0, -12.0], [0.0, 1.0, 7.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            ),
        ]
        rectification = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

        transforms, path_transform, size = build_rectified_frame_transforms(
            camera_transforms, rectification, 100, 80
        )

        corners = np.array(
            [[0, 0], [99, 0], [99, 79], [0, 79]], dtype=np.float32
        ).reshape(-1, 1, 2)
        for transform in transforms:
            warped = cv2.perspectiveTransform(corners, transform).reshape(-1, 2)
            self.assertGreaterEqual(float(warped.min()), -1e-4)
            self.assertLess(float(warped[:, 0].max()), size[0])
            self.assertLess(float(warped[:, 1].max()), size[1])
        self.assertEqual(path_transform.shape, (3, 3))
        self.assertGreater(size[1], 80)


class CameraStabilizerTests(unittest.TestCase):
    def test_recovers_translation_from_background_features(self) -> None:
        rng = np.random.default_rng(4)
        previous = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        expected = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float32)
        current = cv2.warpAffine(previous, expected, (640, 480))

        estimate = CameraStabilizer().estimate_transform(previous, current)

        self.assertIsNotNone(estimate.transform)
        self.assertGreaterEqual(estimate.inliers, 6)
        self.assertGreaterEqual(estimate.inlier_ratio, 0.2)
        self.assertAlmostEqual(float(estimate.transform[0, 2]), 5.0, delta=1.5)
        self.assertAlmostEqual(float(estimate.transform[1, 2]), -3.0, delta=1.5)


if __name__ == "__main__":
    unittest.main()
