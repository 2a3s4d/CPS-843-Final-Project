import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from barbell_detector import HoughPlateDetector, PlateDetection
from biomechanics import Biomechanics
from camera_calibration import CameraCalibration
from camera_stabilization import CameraStabilizer
from barbell_tracker import (
    KLTPlateTracker,
    detector_point_to_tracker_box,
    is_motion_consistent,
)
from config import smoothing_window_for_fps
from main import build_output_directory, choose_plate_candidate, parse_args
from visualization import build_rectified_frame_transforms


class PlateDetectorTests(unittest.TestCase):
    def test_detects_plates_in_all_supported_colors(self) -> None:
        plate_colors = (
            (0, 0, 255),  # Red
            (255, 0, 0),  # Blue
            (0, 255, 255),  # Yellow
            (0, 255, 0),  # Green
            (255, 255, 255),  # White
            (0, 0, 0),  # Black
        )

        for color in plate_colors:
            with self.subTest(color=color):
                frame = np.full((320, 320, 3), 110, dtype=np.uint8)
                cv2.ellipse(frame, (160, 160), (45, 32), 15, 0, 360, color, -1)

                candidates = HoughPlateDetector(15, 100).detect_candidates(
                    frame, expected_center=(160, 160)
                )

                self.assertTrue(
                    any(
                        np.hypot(candidate.x - 160, candidate.y - 160) < 10
                        for candidate in candidates
                    )
                )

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

    def test_detects_visible_plate_hub_for_tracking(self) -> None:
        frame = np.full((320, 320, 3), 110, dtype=np.uint8)
        cv2.circle(frame, (165, 155), 58, (255, 0, 0), -1)
        cv2.circle(frame, (165, 155), 17, (15, 15, 15), -1)
        cv2.circle(frame, (165, 155), 20, (230, 230, 230), 3)

        detection = HoughPlateDetector(15, 100).detect(frame)

        self.assertIsNotNone(detection)
        self.assertIsNotNone(detection.hub_center)
        self.assertLess(np.hypot(detection.hub_center[0] - 165, detection.hub_center[1] - 155), 5)

    def test_prefers_large_foreground_ellipse_over_smaller_rear_plate(self) -> None:
        frame = np.full((832, 464, 3), 110, dtype=np.uint8)
        cv2.ellipse(frame, (170, 500), (35, 25), 0, 0, 360, (255, 0, 0), -1)
        cv2.ellipse(frame, (320, 590), (65, 45), 0, 0, 360, (255, 0, 0), -1)

        detection = HoughPlateDetector(15, 232).detect(frame)

        self.assertIsNotNone(detection)
        self.assertLess(np.hypot(detection.x - 320, detection.y - 590), 15)

    def test_candidate_detection_returns_multiple_plates_in_score_order(self) -> None:
        frame = np.full((832, 464, 3), 110, dtype=np.uint8)
        cv2.ellipse(frame, (170, 500), (35, 25), 0, 0, 360, (255, 0, 0), -1)
        cv2.ellipse(frame, (320, 590), (65, 45), 0, 0, 360, (255, 0, 0), -1)

        candidates = HoughPlateDetector(15, 232).detect_candidates(frame)

        self.assertGreaterEqual(len(candidates), 2)
        centers = [(candidate.x, candidate.y) for candidate in candidates]
        self.assertTrue(any(np.hypot(x - 170, y - 500) < 15 for x, y in centers))
        self.assertTrue(any(np.hypot(x - 320, y - 590) < 15 for x, y in centers))
        self.assertGreaterEqual(
            candidates[0].confidence,
            candidates[1].confidence,
        )

    def test_detects_ellipse_at_a_steep_oblique_angle(self) -> None:
        frame = np.full((832, 464, 3), 110, dtype=np.uint8)
        cv2.ellipse(frame, (230, 500), (80, 20), 0, 0, 360, (255, 0, 0), -1)

        candidates = HoughPlateDetector(15, 232).detect_candidates(frame)

        matching_ellipses = [
            candidate
            for candidate in candidates
            if candidate.ellipse_axes is not None
            and np.hypot(candidate.x - 230, candidate.y - 500) < 15
        ]
        self.assertTrue(matching_ellipses)
        self.assertGreater(
            matching_ellipses[0].ellipse_axes[0]
            / matching_ellipses[0].ellipse_axes[1],
            2.8,
        )

    def test_refits_a_partially_occluded_ellipse_using_contour_inliers(self) -> None:
        frame = np.full((832, 464, 3), 110, dtype=np.uint8)
        cv2.ellipse(frame, (230, 500), (80, 28), 20, 0, 360, (255, 0, 0), -1)
        cv2.rectangle(frame, (180, 450), (270, 500), (110, 110, 110), -1)

        candidates = HoughPlateDetector(15, 232).detect_candidates(frame)

        ellipse = next(
            candidate
            for candidate in candidates
            if candidate.ellipse_axes is not None
            and np.hypot(candidate.x - 230, candidate.y - 500) < 5
        )
        self.assertAlmostEqual(ellipse.x, 230.0, delta=1.0)
        self.assertAlmostEqual(ellipse.y, 500.0, delta=1.0)
        self.assertAlmostEqual(ellipse.ellipse_axes[0], 160.0, delta=3.0)
        self.assertAlmostEqual(ellipse.ellipse_axes[1], 56.0, delta=3.0)


class PlateTrackerTests(unittest.TestCase):
    def test_smoothing_window_scales_with_frame_rate(self) -> None:
        self.assertEqual(smoothing_window_for_fps(60.0), 29)
        self.assertEqual(smoothing_window_for_fps(30.0), 17)
        self.assertEqual(Biomechanics(60.0).smoothing_window, 29)
        self.assertEqual(Biomechanics(30.0).smoothing_window, 17)

        with patch("sys.argv", ["main.py", "lift.mov"]):
            self.assertIsNone(parse_args().smoothing_window)
        with patch("sys.argv", ["main.py", "lift.mov", "--smoothing-window", "11"]):
            self.assertEqual(parse_args().smoothing_window, 11)

    def test_output_directory_includes_tracker_smoothing_and_optional_stabilization(self) -> None:
        self.assertEqual(
            build_output_directory(
                r"Videos\lift.session.mp4", "exports", "csrt", 29, True
            ),
            Path("exports") / "lift.session-csrt-s-29",
        )
        self.assertEqual(
            build_output_directory(
                r"Videos\lift.session.mp4", "exports", "klt", 15, False
            ),
            Path("exports") / "lift.session-klt-s-15-no-stabilization",
        )

    def test_cli_selects_tracker_and_defaults_to_csrt(self) -> None:
        with patch("sys.argv", ["main.py", "lift.mov"]):
            self.assertEqual(parse_args().tracker, "csrt")
        with patch("sys.argv", ["main.py", "lift.mov", "--tracker", "klt"]):
            self.assertEqual(parse_args().tracker, "klt")
        with patch("sys.argv", ["main.py", "lift.mov", "--select-candidate"]):
            self.assertTrue(parse_args().select_candidate)

    def test_klt_tracks_translation_from_features_inside_initial_box(self) -> None:
        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        transform = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0]], dtype=np.float32)
        moved_frame = cv2.warpAffine(frame, transform, (320, 240))
        tracker = KLTPlateTracker()

        tracker.initialize(frame, (100, 70, 100, 100))
        ok, center, confidence = tracker.update(moved_frame)

        self.assertTrue(ok)
        self.assertAlmostEqual(center[0], 156.0, delta=1.0)
        self.assertAlmostEqual(center[1], 116.0, delta=1.0)
        self.assertGreater(confidence, 0.0)

    def test_klt_rejects_empty_initialization_box_features(self) -> None:
        tracker = KLTPlateTracker()

        with self.assertRaisesRegex(ValueError, "too few trackable features"):
            tracker.initialize(
                np.zeros((100, 100, 3), dtype=np.uint8),
                (20, 20, 50, 50),
            )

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

    def test_candidate_picker_can_select_a_non_default_detection(self) -> None:
        candidates = [
            PlateDetection(20.0, 20.0, 8.0, 0.8),
            PlateDetection(40.0, 40.0, 12.0, 0.7),
        ]
        with (
            patch("main.cv2.namedWindow"),
            patch("main.cv2.imshow"),
            patch("main.cv2.waitKeyEx", side_effect=[ord("d"), 13]),
            patch("main.cv2.destroyWindow"),
        ):
            selected = choose_plate_candidate(
                np.zeros((80, 80, 3), dtype=np.uint8),
                candidates,
            )

        self.assertIs(selected, candidates[1])

    def test_candidate_picker_hides_confidence_below_point_seven(self) -> None:
        low_confidence = PlateDetection(20.0, 20.0, 8.0, 0.69)
        threshold_confidence = PlateDetection(40.0, 40.0, 12.0, 0.7)
        with (
            patch("main.cv2.namedWindow"),
            patch("main.cv2.imshow"),
            patch("main.cv2.waitKeyEx", return_value=13),
            patch("main.cv2.destroyWindow"),
        ):
            selected = choose_plate_candidate(
                np.zeros((80, 80, 3), dtype=np.uint8),
                [low_confidence, threshold_confidence],
            )

        self.assertIs(selected, threshold_confidence)

    def test_motion_gate_rejects_jumps_away_from_prediction(self) -> None:
        self.assertTrue(
            is_motion_consistent(
                (8.0, 0.0),
                (0.0, 0.0),
                plate_radius_px=40.0,
                pixels_per_meter=200.0,
                fps=30.0,
            )
        )
        self.assertFalse(
            is_motion_consistent(
                (25.0, 0.0),
                (0.0, 0.0),
                plate_radius_px=40.0,
                pixels_per_meter=200.0,
                fps=30.0,
            )
        )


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

    def test_uses_separate_plate_exclusion_centers_for_each_frame(self) -> None:
        class MaskRecordingOrb:
            def __init__(self) -> None:
                self.delegate = cv2.ORB_create(nfeatures=1200)
                self.masks: list[np.ndarray | None] = []

            def detectAndCompute(
                self, image: np.ndarray, mask: np.ndarray | None
            ) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
                self.masks.append(None if mask is None else mask.copy())
                return self.delegate.detectAndCompute(image, mask)

        rng = np.random.default_rng(12)
        frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        stabilizer = CameraStabilizer()
        recording_orb = MaskRecordingOrb()
        stabilizer.orb = recording_orb

        stabilizer.estimate_transform(
            frame,
            frame,
            exclude_center=(180.0, 240.0),
            exclude_radius=30.0,
            current_exclude_center=(260.0, 240.0),
        )

        self.assertEqual(len(recording_orb.masks), 2)
        previous_mask, current_mask = recording_orb.masks
        self.assertIsNotNone(previous_mask)
        self.assertIsNotNone(current_mask)
        self.assertEqual(previous_mask[240, 180], 0)
        self.assertEqual(previous_mask[240, 260], 255)
        self.assertEqual(current_mask[240, 180], 255)
        self.assertEqual(current_mask[240, 260], 0)

    def test_rejects_motion_estimate_from_spatially_clustered_features(self) -> None:
        rng = np.random.default_rng(27)
        previous = np.zeros((480, 640, 3), dtype=np.uint8)
        previous[205:275, 285:355] = rng.integers(
            0, 256, (70, 70, 3), dtype=np.uint8
        )
        current = cv2.warpAffine(
            previous,
            np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float32),
            (640, 480),
        )

        estimate = CameraStabilizer().estimate_transform(previous, current)

        self.assertIsNone(estimate.transform)
        self.assertEqual(estimate.status, "weak-spatial-coverage")

    def test_rejects_motion_estimate_with_large_inlier_reprojection_error(self) -> None:
        points = [
            (float(x), float(y))
            for y in (60, 180, 300, 420)
            for x in (80, 240, 400, 560)
        ]
        destination_points = [
            (x + (2.0 if index % 2 else -2.0), y)
            for index, (x, y) in enumerate(points)
        ]

        class FixedOrb:
            def __init__(self) -> None:
                self.calls = 0

            def detectAndCompute(
                self, image: np.ndarray, mask: np.ndarray | None
            ) -> tuple[list[cv2.KeyPoint], np.ndarray]:
                current_points = points if self.calls == 0 else destination_points
                self.calls += 1
                keypoints = [
                    cv2.KeyPoint(x, y, 1.0) for x, y in current_points
                ]
                descriptors = np.zeros((len(keypoints), 32), dtype=np.uint8)
                return keypoints, descriptors

        class FixedMatcher:
            def match(self, descriptors1: np.ndarray, descriptors2: np.ndarray):
                return [
                    cv2.DMatch(index, index, 0.0)
                    for index in range(len(points))
                ]

        stabilizer = CameraStabilizer()
        stabilizer.orb = FixedOrb()
        stabilizer.matcher = FixedMatcher()
        estimated_transform = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
        )
        inlier_mask = np.ones((len(points), 1), dtype=np.uint8)

        with patch(
            "camera_stabilization.cv2.estimateAffinePartial2D",
            return_value=(estimated_transform, inlier_mask),
        ):
            estimate = stabilizer.estimate_transform(
                np.zeros((480, 640, 3), dtype=np.uint8),
                np.zeros((480, 640, 3), dtype=np.uint8),
            )

        self.assertIsNone(estimate.transform)
        self.assertEqual(estimate.status, "high-reprojection-error")


class BiomechanicsSmoothingTests(unittest.TestCase):
    def test_two_sided_smoother_rejects_spikes_and_bridges_missing_frames(self) -> None:
        fps = 30.0
        frame = np.arange(61)
        time = frame / fps
        x = 0.3 * time
        y = 0.15 * time**2
        confidence = np.ones(len(frame))
        x[30] += 0.3
        y[30] -= 0.2
        x[45:48] = np.nan
        y[45:48] = np.nan
        confidence[45:48] = 0.0

        result = Biomechanics(fps, smoothing_window=15).analyze(x, y, confidence)

        self.assertLess(abs(result["smoothed_x_m"][30] - 0.3 * time[30]), 0.03)
        self.assertLess(abs(result["smoothed_y_m"][30] - 0.15 * time[30] ** 2), 0.03)
        for index in range(45, 48):
            self.assertLess(abs(result["smoothed_x_m"][index] - 0.3 * time[index]), 0.015)
            self.assertLess(
                abs(result["smoothed_y_m"][index] - 0.15 * time[index] ** 2),
                0.015,
            )

    def test_low_confidence_samples_have_less_influence(self) -> None:
        x = np.linspace(0.0, 0.2, 31)
        y = np.zeros_like(x)
        confidence = np.ones(len(x))
        x[15] += 0.08
        confidence[15] = 0.1

        result = Biomechanics(30.0, smoothing_window=9).analyze(x, y, confidence)

        self.assertLess(abs(result["smoothed_x_m"][15] - 0.1), 0.02)


if __name__ == "__main__":
    unittest.main()
