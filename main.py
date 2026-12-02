"""Command-line entry point for barbell tracking and analysis."""

import argparse
from pathlib import Path
import math
import cv2
import numpy as np

from barbell_detector import HoughPlateDetector, ManualPlateDetector, PlateDetection
from barbell_tracker import CSRTPlateTracker, detector_point_to_tracker_box
from biomechanics import Biomechanics
from camera_calibration import CameraCalibration
from camera_stabilization import CameraStabilizer
from config import ProcessingConfig
from data_export import AnnotatedVideoWriter, export_csv
from plane_rectification import (
    detect_plane_candidates,
    frame_transform_with_bounds,
    select_plane_candidate,
)
from trajectory import Trajectory, TrajectoryPoint
from video_processor import VideoProcessor
from visualization import (
    build_rectified_frame_transforms,
    draw_trajectory,
    save_analysis_plots,
    save_camera_stabilization_plot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Advanced barbell tracking and biomechanical analysis")
    parser.add_argument("video", help="Input video (.mp4, .avi, or .mov)")
    parser.add_argument("-o", "--output", default="output", help="Output directory")
    parser.add_argument("--mass", type=float, default=20.0, help="Total barbell mass in kg")
    parser.add_argument("--plate-diameter", type=float, default=0.45, help="Plate diameter in meters")
    parser.add_argument("--manual", action="store_true", help="Manually select the plate")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=13,
        help="Odd smoothing window in frames (default: 13)",
    )
    parser.add_argument("--no-stabilization", action="store_true")
    parser.add_argument(
        "--vanishing-point-rectification",
        action="store_true",
        help="Select a plane from detected vanishing-point candidates and rectify it",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ProcessingConfig(
        plate_diameter_m=args.plate_diameter,
        barbell_mass_kg=args.mass,
        smoothing_window=args.smoothing_window,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        stabilization_enabled=not args.no_stabilization,
    )

    video = VideoProcessor(args.video)
    properties = video.properties
    print(
        f"Video: {properties.width}x{properties.height}, "
        f"{properties.fps:.2f} FPS, {properties.frame_count} frames"
    )

    video.seek(config.start_frame)
    ok, first_frame = video.read()
    if not ok or first_frame is None:
        video.close()
        raise RuntimeError("Could not read the initial frame.")

    analysis_image_transform = np.eye(3, dtype=np.float32)
    analysis_frame_size = (properties.width, properties.height)
    selected_plane = None
    if args.vanishing_point_rectification:
        plane_candidates = detect_plane_candidates(first_frame)
        if not plane_candidates:
            video.close()
            raise RuntimeError(
                "Could not find a plausible orthogonal vanishing-point pair. "
                "Use a frame with clear parallel edges or disable "
                "--vanishing-point-rectification."
            )
        selected_plane = select_plane_candidate(first_frame, plane_candidates)
        if selected_plane is None:
            video.close()
            raise RuntimeError("Vanishing-point plane selection was cancelled.")
        analysis_image_transform, analysis_frame_size = frame_transform_with_bounds(
            selected_plane.homography,
            properties.width,
            properties.height,
        )
        print(
            "Selected plane rectification: "
            f"estimated focal length {selected_plane.focal_length_px:.0f}px"
        )

    analysis_first_frame = (
        cv2.warpPerspective(
            first_frame,
            analysis_image_transform,
            analysis_frame_size,
        )
        if args.vanishing_point_rectification
        else first_frame
    )
    analysis_width, analysis_height = analysis_frame_size
    detector = ManualPlateDetector() if args.manual else HoughPlateDetector(
        min_radius=max(10, min(analysis_width, analysis_height) // 30),
        max_radius=max(100, min(analysis_width, analysis_height) // 2),
    )
    detection = detector.detect(analysis_first_frame)
    if detection is None:
        print("Automatic detection failed; retrying with manual selection.")
        detection = ManualPlateDetector().detect(analysis_first_frame)
    if detection is None:
        video.close()
        raise RuntimeError("No plate was selected or detected.")

    x, y, confidence = detection.x, detection.y, detection.confidence
    tracker = CSRTPlateTracker()
    box = detector_point_to_tracker_box(detection, analysis_first_frame)
    tracker.initialize(analysis_first_frame, box)
    tracking_detector = HoughPlateDetector(
        min_radius=max(8, int(detection.radius * 0.7)),
        max_radius=max(12, int(detection.radius * 1.3)),
    )

    output_dir = Path(args.output + "/" + str.split(str.split(args.video, ".")[0], "\\")[-1])
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / "annotated.mp4"
    rectified_annotated_path = output_dir / "annotated_rectified.mp4"

    stabilizer = CameraStabilizer()
    calibration = CameraCalibration(config.plate_diameter_m)
    trajectory = Trajectory()
    cumulative_camera_matrix = np.eye(3, dtype=np.float32)
    previous_frame = analysis_first_frame
    cumulative_matrices: list[np.ndarray] = []

    if args.vanishing_point_rectification:
        calibration.calibrate_from_rectified_plate(detection.radius)
    elif detection.ellipse_axes is not None:
        calibration.calibrate_from_ellipse(
            (x, y),
            detection.ellipse_axes[0],
            detection.ellipse_axes[1],
            detection.ellipse_angle_degrees,
        )
    else:
        calibration.calibrate_from_plate(detection.radius)
    max_step_px = max(40.0, calibration.pixels_per_meter * 4.0 / properties.fps)
    last_center = (x, y)
    plate_radius = detection.radius

    stop = config.end_frame if config.end_frame is not None else properties.frame_count
    video.seek(config.start_frame)
    frame_index = config.start_frame
    while frame_index < stop:
        ok, source_frame = video.read()
        if not ok or source_frame is None:
            break

        frame = (
            cv2.warpPerspective(
                source_frame,
                analysis_image_transform,
                analysis_frame_size,
            )
            if args.vanishing_point_rectification
            else source_frame
        )
        motion_status = "reference" if frame_index == config.start_frame else "disabled"
        motion_dx = motion_dy = motion_rotation = float("nan")
        motion_matches = motion_inliers = 0
        motion_inlier_ratio = float("nan")
        if frame_index > config.start_frame and config.stabilization_enabled:
            motion = stabilizer.estimate_transform(
                previous_frame,
                frame,
                exclude_center=last_center,
                exclude_radius=plate_radius * 2.5,
            )
            motion_status = motion.status
            motion_matches = motion.matches
            motion_inliers = motion.inliers
            motion_inlier_ratio = motion.inlier_ratio
            if motion.transform is not None:
                cumulative_camera_matrix = (
                    cumulative_camera_matrix
                    @ stabilizer.inverse_transform(motion.transform)
                )
                motion_dx = float(motion.transform[0, 2])
                motion_dy = float(motion.transform[1, 2])
                motion_rotation = float(
                    np.degrees(
                        np.arctan2(motion.transform[1, 0], motion.transform[0, 0])
                    )
                )
        previous_frame = frame
        cumulative_matrices.append(cumulative_camera_matrix.copy())

        tracked_ok = frame_index == config.start_frame
        center = (x, y) if tracked_ok else (float("nan"), float("nan"))
        point_confidence = confidence if tracked_ok else 0.0
        if frame_index > config.start_frame:
            tracker_ok, tracker_center, _ = tracker.update(frame)
            half_search = int(
                math.ceil(
                    max(3.0 * plate_radius, min(analysis_width, analysis_height) * 0.12)
                )
            )
            roi_x0 = max(0, int(last_center[0] - half_search))
            roi_y0 = max(0, int(last_center[1] - half_search))
            roi_x1 = min(analysis_width, int(last_center[0] + half_search))
            roi_y1 = min(analysis_height, int(last_center[1] + half_search))
            crop = frame[roi_y0:roi_y1, roi_x0:roi_x1]
            local = tracking_detector.detect(
                crop,
                expected_center=(last_center[0] - roi_x0, last_center[1] - roi_y0),
            )

            candidate = None
            if local is not None:
                candidate = PlateDetection(
                    local.x + roi_x0,
                    local.y + roi_y0,
                    local.radius,
                    local.confidence,
                    local.ellipse_axes,
                    local.ellipse_angle_degrees,
                )
            if candidate is None and frame_index % 10 == 0:
                candidate = tracking_detector.detect(frame, expected_center=last_center)

            if candidate is not None:
                step = np.hypot(candidate.x - last_center[0], candidate.y - last_center[1])
                tracker_agreement = (
                    not tracker_ok
                    or np.hypot(
                        candidate.x - tracker_center[0],
                        candidate.y - tracker_center[1],
                    )
                    <= max(30.0, plate_radius * 0.4)
                )
                if (
                    candidate.confidence >= 0.1
                    and step <= max_step_px
                    and tracker_agreement
                ):
                    center = (candidate.x, candidate.y)
                    point_confidence = candidate.confidence
                    tracked_ok = True
                    plate_radius = candidate.radius
                    tracker = CSRTPlateTracker()
                    tracker.initialize(frame, detector_point_to_tracker_box(candidate, frame))

            if not tracked_ok and tracker_ok:
                tracker_step = np.hypot(
                    tracker_center[0] - last_center[0],
                    tracker_center[1] - last_center[1],
                )
                if tracker_step <= max_step_px:
                    center = tracker_center
                    point_confidence = 0.25
                    tracked_ok = True

            if tracked_ok:
                last_center = center

        raw_x, raw_y = center
        if tracked_ok and np.isfinite(raw_x) and np.isfinite(raw_y):
            source_point = (
                cv2.perspectiveTransform(
                    np.array([[[raw_x, raw_y]]], dtype=np.float32),
                    np.linalg.inv(analysis_image_transform).astype(np.float32),
                ).reshape(-1, 2)[0]
                if args.vanishing_point_rectification
                else (raw_x, raw_y)
            )
            source_x, source_y = map(float, source_point)
            camera_x = float(cumulative_camera_matrix[0, 0] * raw_x + cumulative_camera_matrix[0, 1] * raw_y + cumulative_camera_matrix[0, 2])
            camera_y = float(cumulative_camera_matrix[1, 0] * raw_x + cumulative_camera_matrix[1, 1] * raw_y + cumulative_camera_matrix[1, 2])
        else:
            source_x = source_y = float("nan")
            camera_x = camera_y = float("nan")

        world = calibration.to_world(np.array([[camera_x, camera_y]], dtype=np.float32))
        world_x = float(world[0, 0]) if np.isfinite(world).all() else float("nan")
        world_y = float(world[0, 1]) if np.isfinite(world).all() else float("nan")
        image_center = np.array(
            [analysis_width / 2.0, analysis_height / 2.0, 1.0],
            dtype=np.float32,
        )
        stabilized_image_center = cumulative_camera_matrix @ image_center
        correction_dx = float(stabilized_image_center[0] - image_center[0])
        correction_dy = float(stabilized_image_center[1] - image_center[1])

        trajectory.append(
            TrajectoryPoint(
                frame=frame_index,
                timestamp=frame_index / properties.fps,
                raw_x=source_x,
                raw_y=source_y,
                camera_x=camera_x,
                camera_y=camera_y,
                world_x=world_x,
                world_y=world_y,
                confidence=point_confidence,
                camera_motion_dx_px=motion_dx,
                camera_motion_dy_px=motion_dy,
                camera_motion_rotation_deg=motion_rotation,
                camera_motion_matches=motion_matches,
                camera_motion_inliers=motion_inliers,
                camera_motion_inlier_ratio=motion_inlier_ratio,
                camera_correction_dx_px=correction_dx,
                camera_correction_dy_px=correction_dy,
                camera_stabilization_status=motion_status,
            )
        )

        frame_index += 1

    timestamps = trajectory.array("timestamp")
    biomechanics = Biomechanics(
        properties.fps,
        config.barbell_mass_kg,
        config.smoothing_window,
    )
    analysis = biomechanics.analyze(
        trajectory.array("world_x"),
        trajectory.array("world_y"),
    )
    x = analysis["smoothed_x_m"]
    y = analysis["smoothed_y_m"]

    csv_path = export_csv(trajectory, analysis, output_dir / "trajectory_analysis.csv")
    if args.vanishing_point_rectification:
        path_title = "Vanishing-point rectified bar path"
    elif calibration.calibration_method.startswith("ellipse-based"):
        path_title = "Approximate side-view bar path"
    else:
        path_title = "Bar Path"
    save_analysis_plots(output_dir, timestamps, x, y, analysis, path_title=path_title)
    pixels_per_meter = calibration.pixels_per_meter
    if pixels_per_meter is None:
        raise RuntimeError("The plate-based camera scale was not initialized.")
    save_camera_stabilization_plot(
        output_dir,
        trajectory.array("raw_x"),
        trajectory.array("raw_y"),
        trajectory.array("camera_x"),
        trajectory.array("camera_y"),
        pixels_per_meter,
        config.stabilization_enabled,
        raw_image_transform=(
            calibration.image_rectification @ analysis_image_transform
        ),
        corrected_image_transform=calibration.image_rectification,
    )
    summary = biomechanics.summary(analysis)
    summary_path = output_dir / "summary.txt"
    motion_attempts = sum(
        point.camera_stabilization_status not in ("reference", "disabled")
        for point in trajectory.points
    )
    motion_applied = sum(
        point.camera_stabilization_status == "applied"
        for point in trajectory.points
    )
    motion_unavailable = motion_attempts - motion_applied
    accepted_ratios = [
        point.camera_motion_inlier_ratio
        for point in trajectory.points
        if point.camera_stabilization_status == "applied"
    ]
    stabilization_summary = [
        f"Camera stabilization enabled: {config.stabilization_enabled}",
        f"Camera transform applied: {motion_applied}/{motion_attempts} frame pairs",
        f"Camera transform unavailable: {motion_unavailable}/{motion_attempts} frame pairs",
    ]
    if accepted_ratios:
        stabilization_summary.append(
            "Mean camera-motion inlier ratio: "
            f"{float(np.mean(accepted_ratios)):.3f}"
        )
    if selected_plane is not None:
        stabilization_summary.extend(
            [
                f"Path calibration: {calibration.calibration_method}",
                f"Estimated focal length (px): {selected_plane.focal_length_px:.2f}",
                "Selected vanishing point 1 (px): "
                f"{selected_plane.vanishing_points[0, 0]:.2f}, "
                f"{selected_plane.vanishing_points[0, 1]:.2f}",
                "Selected vanishing point 2 (px): "
                f"{selected_plane.vanishing_points[1, 0]:.2f}, "
                f"{selected_plane.vanishing_points[1, 1]:.2f}",
            ]
        )
    else:
        stabilization_summary.extend(
            [
                f"Path calibration: {calibration.calibration_method}",
                f"Ellipse rectification axis ratio: {calibration.rectification_ratio:.3f}",
            ]
        )
    summary_path.write_text(
        "\n".join(
            [
                *(f"{key}: {value:.6f}" for key, value in sorted(summary.items())),
                "",
                *stabilization_summary,
            ]
        ),
        encoding="utf-8",
    )

    annotated = AnnotatedVideoWriter(
        annotated_path,
        properties.fps,
        properties.width,
        properties.height,
    )
    smoothed_reference_path = calibration.to_image(
        np.column_stack((x, y))
    ).astype(np.float32)
    source_to_analysis = analysis_image_transform
    rectified_frame_transforms, rectified_path_transform, rectified_size = (
        build_rectified_frame_transforms(
            [matrix @ source_to_analysis for matrix in cumulative_matrices],
            calibration.image_rectification,
            properties.width,
            properties.height,
        )
    )
    rectified_reference_path = cv2.perspectiveTransform(
        smoothed_reference_path.reshape(-1, 1, 2),
        rectified_path_transform,
    ).reshape(-1, 2)
    video.seek(config.start_frame)
    rectified_annotated = AnnotatedVideoWriter(
        rectified_annotated_path,
        properties.fps,
        rectified_size[0],
        rectified_size[1],
    )
    for index, point in enumerate(trajectory.points):
        ok, frame = video.read()
        if not ok or frame is None:
            annotated.close()
            rectified_annotated.close()
            video.close()
            raise RuntimeError(f"Could not reread frame {point.frame} for annotation.")
        reference_to_frame = np.linalg.inv(cumulative_matrices[index]).astype(np.float32)
        frame_path = cv2.perspectiveTransform(
            smoothed_reference_path[: index + 1].reshape(-1, 1, 2),
            reference_to_frame,
        ).reshape(-1, 2)
        if args.vanishing_point_rectification:
            frame_path = cv2.perspectiveTransform(
                frame_path.reshape(-1, 1, 2),
                np.linalg.inv(analysis_image_transform).astype(np.float32),
            ).reshape(-1, 2)
        center = tuple(frame_path[-1])
        annotated_frame = draw_trajectory(frame, frame_path, center)
        cv2.putText(
            annotated_frame,
            f"Frame {point.frame}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        stabilization_label = (
            "Camera stabilization: OFF"
            if not config.stabilization_enabled
            else (
                "Camera stabilization: ON"
                if point.camera_stabilization_status in ("reference", "applied")
                else "Camera stabilization: no reliable estimate"
            )
        )
        cv2.putText(
            annotated_frame,
            stabilization_label,
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        annotated.write(annotated_frame)
        rectified_frame = cv2.warpPerspective(
            frame,
            rectified_frame_transforms[index],
            rectified_size,
        )
        rectified_path = rectified_reference_path[: index + 1]
        rectified_frame = draw_trajectory(
            rectified_frame,
            rectified_path,
            tuple(rectified_path[-1]),
        )
        rectified_label = (
            "Vanishing-point plane-rectified view"
            if args.vanishing_point_rectification
            else (
                "Approximate ellipse-rectified view"
                if calibration.calibration_method.startswith("ellipse-based")
                else "Camera-stabilized view; no ellipse correction"
            )
        )
        cv2.putText(
            rectified_frame,
            rectified_label,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        rectified_annotated.write(rectified_frame)
    video.close()
    annotated.close()
    rectified_annotated.close()

    print(f"Exported CSV: {csv_path}")
    print(f"Exported annotated video: {annotated_path}")
    print(f"Exported rectified annotated video: {rectified_annotated_path}")
    print(f"Exported plots and summary: {output_dir}")
    if config.stabilization_enabled:
        print(
            f"Camera stabilization applied to {motion_applied}/{motion_attempts} "
            f"frame pairs; {motion_unavailable} had no reliable estimate."
        )
    else:
        print("Camera stabilization is disabled; the path is not camera-corrected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
