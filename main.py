"""Command-line entry point for barbell tracking and analysis."""

import argparse
from pathlib import Path
import math
import cv2
import numpy as np

from barbell_detector import HoughPlateDetector, ManualPlateDetector, PlateDetection
from barbell_tracker import (
    CSRTPlateTracker,
    KLTPlateTracker,
    detector_point_to_tracker_box,
    is_motion_consistent,
)
from biomechanics import Biomechanics
from camera_calibration import CameraCalibration
from camera_stabilization import CameraStabilizer
from config import ProcessingConfig, smoothing_window_for_fps
from data_export import AnnotatedVideoWriter, export_csv
from trajectory import Trajectory, TrajectoryPoint
from video_processor import VideoProcessor
from visualization import (
    build_rectified_frame_transforms,
    draw_trajectory,
    save_analysis_plots,
    save_camera_stabilization_plot,
)

MIN_CANDIDATE_CONFIDENCE = 0.7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Advanced barbell tracking and biomechanical analysis")
    parser.add_argument("video", help="Input video (.mp4, .avi, or .mov)")
    parser.add_argument("-o", "--output", default="output", help="Output directory")
    parser.add_argument("--mass", type=float, default=20.0, help="Total barbell mass in kg")
    parser.add_argument("--plate-diameter", type=float, default=0.45, help="Plate diameter in meters")
    parser.add_argument("--manual", action="store_true", help="Manually select the plate")
    parser.add_argument(
        "--no-select-candidate",
        action="store_true",
        help="Choose a detected circle or ellipse before tracking",
    )
    parser.add_argument(
        "--tracker",
        choices=("csrt", "klt"),
        default="csrt",
        help="Plate tracker to use (default: csrt)",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument(
        "--smoothing-window",
        type=int,
        help="Odd smoothing window in frames (default: about 0.5 seconds, minimum 17)",
    )
    parser.add_argument("--no-stabilization", action="store_true")
    return parser.parse_args()


def build_output_directory(
    video_path: str | Path,
    output_root: str | Path,
    tracker: str,
    smoothing_window: int,
    stabilization_enabled: bool,
) -> Path:
    directory_name = f"{Path(video_path).stem}-{tracker}-s-{smoothing_window}"
    if not stabilization_enabled:
        directory_name += "-no-stabilization"
    return Path(output_root) / directory_name


def choose_plate_candidate(
    frame: np.ndarray,
    candidates: list[PlateDetection],
) -> PlateDetection | None:
    """Show ranked plate candidates and let the user choose one for initialization."""
    candidates = [
        candidate
        for candidate in candidates
        if candidate.confidence >= MIN_CANDIDATE_CONFIDENCE
    ]
    if not candidates:
        return None

    window = "Choose plate candidate"
    height, width = frame.shape[:2]
    scale = min(1.0, 1100.0 / width, 800.0 / height)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    selected_index = 0
    try:
        while True:
            preview = frame.copy()
            for index, detection in enumerate(candidates):
                if index == selected_index:
                    color = (0, 255, 0)
                    center = (int(round(detection.x)), int(round(detection.y)))
                    if detection.ellipse_axes is None:
                        cv2.circle(
                            preview,
                            center,
                            max(1, int(round(detection.radius))),
                            color,
                            2,
                        )
                    else:
                        axes = tuple(
                            max(1, int(round(axis / 2.0)))
                            for axis in detection.ellipse_axes
                        )
                        cv2.ellipse(
                            preview,
                            center,
                            axes,
                            detection.ellipse_angle_degrees,
                            0,
                            360,
                            color,
                            2,
                        )
                    cv2.circle(preview, center, 4, color, -1)
                    cv2.putText(
                        preview,
                        str(index + 1),
                        (center[0] + 8, center[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            current = candidates[selected_index]
            instructions = (
                f"Candidate {selected_index + 1}/{len(candidates)} "
                f"(confidence {current.confidence:.2f})  "
                "A/D or arrows: change  Enter: select  Esc: cancel"
            )
            cv2.putText(
                preview,
                instructions,
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )

            display = (
                cv2.resize(
                    preview,
                    (int(round(width * scale)), int(round(height * scale))),
                )
                if scale < 1.0
                else preview
            )
            cv2.imshow(window, display)
            key = cv2.waitKeyEx(0)
            if key in (13, 10):
                return candidates[selected_index]
            if key == 27:
                return None
            if key in (ord("a"), ord("A"), 2424832):
                selected_index = (selected_index - 1) % len(candidates)
            elif key in (ord("d"), ord("D"), 2555904):
                selected_index = (selected_index + 1) % len(candidates)
    finally:
        cv2.destroyWindow(window)


def main() -> int:
    args = parse_args()
    tracker_class = {
        "csrt": CSRTPlateTracker,
        "klt": KLTPlateTracker,
    }[args.tracker]
    video = VideoProcessor(args.video)
    properties = video.properties
    smoothing_window = (
        args.smoothing_window
        if args.smoothing_window is not None
        else smoothing_window_for_fps(properties.fps)
    )
    config = ProcessingConfig(
        plate_diameter_m=args.plate_diameter,
        barbell_mass_kg=args.mass,
        smoothing_window=smoothing_window,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        stabilization_enabled=not args.no_stabilization,
    )

    print(
        f"Video: {properties.width}x{properties.height}, "
        f"{properties.fps:.2f} FPS, {properties.frame_count} frames"
    )

    video.seek(config.start_frame)
    ok, first_frame = video.read()
    if not ok or first_frame is None:
        video.close()
        raise RuntimeError("Could not read the initial frame.")

    detector = ManualPlateDetector() if args.manual else HoughPlateDetector(
        min_radius=max(10, min(properties.width, properties.height) // 30),
        max_radius=max(100, min(properties.width, properties.height) // 2),
    )
    if not args.no_select_candidate and not args.manual:
        candidates = detector.detect_candidates(first_frame)
        if any(
            candidate.confidence >= MIN_CANDIDATE_CONFIDENCE
            for candidate in candidates
        ):
            detection = choose_plate_candidate(first_frame, candidates)
            if detection is None:
                video.close()
                raise RuntimeError("Initial plate candidate selection was cancelled.")
            detection = detector.with_hub_center(first_frame, detection)
        else:
            detection = None
    else:
        detection = detector.detect(first_frame)
    if detection is None:
        print("Automatic detection failed; retrying with manual selection.")
        detection = ManualPlateDetector().detect(first_frame)
    if detection is None:
        video.close()
        raise RuntimeError("No plate was selected or detected.")

    x, y = detection.hub_center or (detection.x, detection.y)
    confidence = detection.confidence
    tracker = tracker_class()
    box = detector_point_to_tracker_box(detection, first_frame)
    tracker.initialize(first_frame, box)
    tracking_detector = HoughPlateDetector(
        min_radius=max(8, int(detection.radius * 0.7)),
        max_radius=max(12, int(detection.radius * 1.3)),
    )

    output_dir = build_output_directory(
        args.video,
        args.output,
        args.tracker,
        smoothing_window,
        config.stabilization_enabled,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / "annotated.mp4"
    rectified_annotated_path = output_dir / "annotated_rectified.mp4"

    stabilizer = CameraStabilizer()
    calibration = CameraCalibration(config.plate_diameter_m)
    trajectory = Trajectory()
    cumulative_camera_matrix = np.eye(3, dtype=np.float32)
    previous_frame = first_frame
    cumulative_matrices: list[np.ndarray] = []

    if detection.ellipse_axes is not None:
        calibration.calibrate_from_ellipse(
            (detection.x, detection.y),
            detection.ellipse_axes[0],
            detection.ellipse_axes[1],
            detection.ellipse_angle_degrees,
        )
    else:
        calibration.calibrate_from_plate(detection.radius)
    if calibration.pixels_per_meter is None:
        raise RuntimeError("The plate-based camera scale was not initialized.")
    pixels_per_meter = calibration.pixels_per_meter
    max_step_px = max(40.0, pixels_per_meter * 4.0 / properties.fps)
    last_center = (x, y)
    previous_center: tuple[float, float] | None = None
    previous_center_frame: int | None = None
    last_motion_center = (x, y)
    last_motion_frame = config.start_frame
    previous_frame_plate_center = (x, y)
    tracker_center_offset = (
        x - detection.x,
        y - detection.y,
    )
    plate_radius = detection.radius

    stop = config.end_frame if config.end_frame is not None else properties.frame_count
    video.seek(config.start_frame)
    frame_index = config.start_frame
    while frame_index < stop:
        ok, frame = video.read()
        if not ok or frame is None:
            break

        motion_status = "reference" if frame_index == config.start_frame else "disabled"
        motion_dx = motion_dy = motion_rotation = float("nan")
        motion_matches = motion_inliers = 0
        motion_inlier_ratio = float("nan")

        tracked_ok = frame_index == config.start_frame
        center = (x, y) if tracked_ok else (float("nan"), float("nan"))
        point_confidence = confidence if tracked_ok else 0.0
        current_exclusion_center = (x, y)
        if frame_index > config.start_frame:
            tracker_ok, tracker_center, _ = tracker.update(frame)
            predicted_center = last_center
            motion_gap = frame_index - last_motion_frame
            if motion_gap <= 3:
                predicted_center = last_motion_center
                if previous_center is not None and previous_center_frame is not None:
                    history_interval = last_motion_frame - previous_center_frame
                    if history_interval > 0:
                        velocity_x = (
                            last_motion_center[0] - previous_center[0]
                        ) / history_interval
                        velocity_y = (
                            last_motion_center[1] - previous_center[1]
                        ) / history_interval
                        velocity = float(np.hypot(velocity_x, velocity_y))
                        if velocity <= max_step_px:
                            predicted_center = (
                                last_motion_center[0] + velocity_x * motion_gap,
                                last_motion_center[1] + velocity_y * motion_gap,
                            )
            predicted_center = (
                float(np.clip(predicted_center[0], 0, properties.width - 1)),
                float(np.clip(predicted_center[1], 0, properties.height - 1)),
            )
            half_search = int(
                math.ceil(
                    max(3.0 * plate_radius, min(properties.width, properties.height) * 0.12)
                )
            )
            roi_x0 = max(0, int(predicted_center[0] - half_search))
            roi_y0 = max(0, int(predicted_center[1] - half_search))
            roi_x1 = min(properties.width, int(predicted_center[0] + half_search))
            roi_y1 = min(properties.height, int(predicted_center[1] + half_search))
            crop = frame[roi_y0:roi_y1, roi_x0:roi_x1]
            local = tracking_detector.detect(
                crop,
                expected_center=(
                    predicted_center[0] - roi_x0,
                    predicted_center[1] - roi_y0,
                ),
            )

            candidate = None
            if local is not None:
                hub_center = (
                    (
                        local.hub_center[0] + roi_x0,
                        local.hub_center[1] + roi_y0,
                    )
                    if local.hub_center is not None
                    else None
                )
                candidate = PlateDetection(
                    local.x + roi_x0,
                    local.y + roi_y0,
                    local.radius,
                    local.confidence,
                    local.ellipse_axes,
                    local.ellipse_angle_degrees,
                    hub_center,
                )
            if candidate is None and frame_index % 10 == 0:
                candidate = tracking_detector.detect(
                    frame,
                    expected_center=predicted_center,
                )

            if candidate is not None:
                candidate_center = candidate.hub_center or (candidate.x, candidate.y)
                step = np.hypot(
                    candidate_center[0] - last_center[0],
                    candidate_center[1] - last_center[1],
                )
                adjusted_tracker_center = (
                    tracker_center[0] + tracker_center_offset[0],
                    tracker_center[1] + tracker_center_offset[1],
                )
                tracker_agreement = (
                    not tracker_ok
                    or np.hypot(
                        candidate_center[0] - adjusted_tracker_center[0],
                        candidate_center[1] - adjusted_tracker_center[1],
                    )
                    <= max(30.0, plate_radius * 0.4)
                )
                candidate_motion_consistent = is_motion_consistent(
                    candidate_center,
                    predicted_center,
                    plate_radius,
                    pixels_per_meter,
                    properties.fps,
                    min(max(1, motion_gap), 3),
                )
                if (
                    candidate.confidence >= 0.2
                    and step
                    <= max_step_px * (0.35 + 0.65 * candidate.confidence)
                    and tracker_agreement
                    and candidate_motion_consistent
                ):
                    center = candidate_center
                    point_confidence = candidate.confidence
                    tracked_ok = True
                    plate_radius = candidate.radius
                    tracker_center_offset = (
                        center[0] - candidate.x,
                        center[1] - candidate.y,
                    )
                    tracker = tracker_class()
                    tracker.initialize(frame, detector_point_to_tracker_box(candidate, frame))

            if not tracked_ok and tracker_ok:
                adjusted_tracker_center = (
                    tracker_center[0] + tracker_center_offset[0],
                    tracker_center[1] + tracker_center_offset[1],
                )
                tracker_step = np.hypot(
                    adjusted_tracker_center[0] - last_center[0],
                    adjusted_tracker_center[1] - last_center[1],
                )
                if tracker_step <= max_step_px:
                    center = adjusted_tracker_center
                    point_confidence = 0.25
                    tracked_ok = True

            current_exclusion_center = (
                center if tracked_ok else predicted_center
            )
            if tracked_ok:
                previous_center = last_motion_center
                previous_center_frame = last_motion_frame
                last_motion_center = center
                last_motion_frame = frame_index
                last_center = center

        if frame_index > config.start_frame and config.stabilization_enabled:
            motion = stabilizer.estimate_transform(
                previous_frame,
                frame,
                exclude_center=previous_frame_plate_center,
                exclude_radius=plate_radius * 2.5,
                current_exclude_center=current_exclusion_center,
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
        previous_frame_plate_center = current_exclusion_center
        cumulative_matrices.append(cumulative_camera_matrix.copy())

        raw_x, raw_y = center
        if tracked_ok and np.isfinite(raw_x) and np.isfinite(raw_y):
            camera_x = float(cumulative_camera_matrix[0, 0] * raw_x + cumulative_camera_matrix[0, 1] * raw_y + cumulative_camera_matrix[0, 2])
            camera_y = float(cumulative_camera_matrix[1, 0] * raw_x + cumulative_camera_matrix[1, 1] * raw_y + cumulative_camera_matrix[1, 2])
        else:
            camera_x = camera_y = float("nan")

        world = calibration.to_world(np.array([[camera_x, camera_y]], dtype=np.float32))
        world_x = float(world[0, 0]) if np.isfinite(world).all() else float("nan")
        world_y = float(world[0, 1]) if np.isfinite(world).all() else float("nan")
        image_center = np.array(
            [properties.width / 2.0, properties.height / 2.0, 1.0],
            dtype=np.float32,
        )
        stabilized_image_center = cumulative_camera_matrix @ image_center
        correction_dx = float(stabilized_image_center[0] - image_center[0])
        correction_dy = float(stabilized_image_center[1] - image_center[1])

        trajectory.append(
            TrajectoryPoint(
                frame=frame_index,
                timestamp=frame_index / properties.fps,
                raw_x=raw_x,
                raw_y=raw_y,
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
        smoothing_window,
    )
    analysis = biomechanics.analyze(
        trajectory.array("world_x"),
        trajectory.array("world_y"),
        trajectory.array("confidence"),
    )
    x = analysis["smoothed_x_m"]
    y = analysis["smoothed_y_m"]

    csv_path = export_csv(trajectory, analysis, output_dir / "trajectory_analysis.csv")
    path_title = (
        "Approximate side-view bar path"
        if calibration.calibration_method.startswith("ellipse-based")
        else "Bar Path"
    )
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
    summary_path.write_text(
        "\n".join(
            [
                *(f"{key}: {value:.6f}" for key, value in sorted(summary.items())),
                "",
                f"Path calibration: {calibration.calibration_method}",
                f"Ellipse rectification axis ratio: {calibration.rectification_ratio:.3f}",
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
    rectified_frame_transforms, rectified_path_transform, rectified_size = (
        build_rectified_frame_transforms(
            cumulative_matrices,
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
            "Approximate ellipse-rectified view"
            if calibration.calibration_method.startswith("ellipse-based")
            else "Camera-stabilized view; no ellipse correction"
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
