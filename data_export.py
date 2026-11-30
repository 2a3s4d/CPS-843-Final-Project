"""CSV and annotated-video export."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from trajectory import Trajectory


def export_csv(
    trajectory: Trajectory,
    analysis: dict[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    rows = []
    for index, point in enumerate(trajectory.points):
        row = {
            "frame": point.frame,
            "timestamp_s": point.timestamp,
            "raw_x_px": point.raw_x,
            "raw_y_px": point.raw_y,
            "camera_corrected_x_px": point.camera_x,
            "camera_corrected_y_px": point.camera_y,
            "world_x_m": point.world_x,
            "world_y_m": point.world_y,
            "detection_confidence": point.confidence,
            "camera_motion_dx_px": point.camera_motion_dx_px,
            "camera_motion_dy_px": point.camera_motion_dy_px,
            "camera_motion_rotation_deg": point.camera_motion_rotation_deg,
            "camera_motion_matches": point.camera_motion_matches,
            "camera_motion_inliers": point.camera_motion_inliers,
            "camera_motion_inlier_ratio": point.camera_motion_inlier_ratio,
            "camera_correction_dx_px": point.camera_correction_dx_px,
            "camera_correction_dy_px": point.camera_correction_dy_px,
            "camera_stabilization_status": point.camera_stabilization_status,
        }
        for name, values in analysis.items():
            row[name] = float(values[index]) if index < len(values) else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


class AnnotatedVideoWriter:
    def __init__(self, output_path: str | Path, fps: float, width: int, height: int) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open output video: {output_path}")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()
