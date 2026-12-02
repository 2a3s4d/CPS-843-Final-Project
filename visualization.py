"""Video and graph visualization helpers."""

from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np


def bar_path_displacements(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the bar path relative to its starting point in meters."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x and y must be one-dimensional arrays of equal length.")
    if len(x) == 0:
        return np.empty((0, 2), dtype=float)
    return np.column_stack((x - x[0], y - y[0]))


def build_rectified_frame_transforms(
    camera_transforms: list[np.ndarray],
    rectification: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> tuple[list[np.ndarray], np.ndarray, tuple[int, int]]:
    """Build frame and path transforms with a shared canvas that avoids cropping."""
    if not camera_transforms:
        raise ValueError("At least one camera transform is required.")
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    rectification = np.asarray(rectification, dtype=np.float64)
    if rectification.shape != (3, 3) or not np.isfinite(rectification).all():
        raise ValueError("Rectification must be a finite 3x3 transform.")

    corners = np.array(
        [[0.0, 0.0], [frame_width - 1.0, 0.0],
         [frame_width - 1.0, frame_height - 1.0], [0.0, frame_height - 1.0]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    base_corners = []
    frame_matrices = []
    for camera_transform in camera_transforms:
        camera_transform = np.asarray(camera_transform, dtype=np.float64)
        if camera_transform.shape != (3, 3) or not np.isfinite(camera_transform).all():
            raise ValueError("Each camera transform must be a finite 3x3 matrix.")
        frame_transform = rectification @ camera_transform
        transformed = cv2.perspectiveTransform(
            corners, frame_transform.astype(np.float32)
        ).reshape(-1, 2)
        if not np.isfinite(transformed).all():
            raise RuntimeError("Could not calculate finite rectified frame bounds.")
        base_corners.append(transformed)
        frame_matrices.append(frame_transform)

    all_corners = np.concatenate(base_corners, axis=0)
    minimum = np.min(all_corners, axis=0)
    maximum = np.max(all_corners, axis=0)
    translation = np.eye(3, dtype=np.float64)
    translation[:2, 2] = -minimum
    output_width = max(2, int(np.ceil(maximum[0] - minimum[0])) + 1)
    output_height = max(2, int(np.ceil(maximum[1] - minimum[1])) + 1)
    if output_width % 2:
        output_width += 1
    if output_height % 2:
        output_height += 1

    output_transforms = [
        (translation @ transform).astype(np.float32)
        for transform in frame_matrices
    ]
    path_transform = (translation @ rectification).astype(np.float32)
    return output_transforms, path_transform, (output_width, output_height)


def draw_trajectory(frame: np.ndarray, points: np.ndarray, center: tuple[float, float], color=(0, 255, 0)) -> np.ndarray:
    output = frame.copy()
    for index in range(1, len(points)):
        if np.isfinite(points[index - 1]).all() and np.isfinite(points[index]).all():
            cv2.line(output, tuple(points[index - 1].astype(int)), tuple(points[index].astype(int)), color, 2)
    if np.isfinite(center).all():
        cv2.circle(output, tuple(np.asarray(center, dtype=int)), 6, (0, 0, 255), -1)
    return output


def save_camera_stabilization_plot(
    output_dir: str | Path,
    raw_x_px: np.ndarray,
    raw_y_px: np.ndarray,
    corrected_x_px: np.ndarray,
    corrected_y_px: np.ndarray,
    pixels_per_meter: float,
    enabled: bool,
    raw_image_transform: np.ndarray | None = None,
    corrected_image_transform: np.ndarray | None = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = [
        np.asarray(values, dtype=float)
        for values in (raw_x_px, raw_y_px, corrected_x_px, corrected_y_px)
    ]
    if len({len(values) for values in arrays}) != 1 or not arrays[0].size:
        raise ValueError("Camera path arrays must have matching nonzero lengths.")
    if pixels_per_meter <= 0:
        raise ValueError("pixels_per_meter must be positive.")

    indices = np.arange(len(arrays[0]))

    def interpolate(values: np.ndarray) -> np.ndarray:
        valid = np.isfinite(values)
        if not valid.any():
            return np.zeros_like(values)
        return np.interp(indices, indices[valid], values[valid])

    raw_x, raw_y, corrected_x, corrected_y = (
        interpolate(values) for values in arrays
    )

    def transform_path(
        x: np.ndarray,
        y: np.ndarray,
        transform: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        points = np.column_stack((x, y)).astype(np.float32)
        if transform is not None:
            points = cv2.perspectiveTransform(
                points.reshape(-1, 1, 2),
                np.asarray(transform, dtype=np.float32),
            ).reshape(-1, 2)
        return points[:, 0], points[:, 1]

    raw_x, raw_y = transform_path(raw_x, raw_y, raw_image_transform)
    corrected_x, corrected_y = transform_path(
        corrected_x, corrected_y, corrected_image_transform
    )
    raw_path = bar_path_displacements(
        raw_x / pixels_per_meter,
        -raw_y / pixels_per_meter,
    )
    corrected_path = bar_path_displacements(
        corrected_x / pixels_per_meter,
        -corrected_y / pixels_per_meter,
    )

    fig, ax = plt.subplots(figsize=(6, 8))
    ax.plot(raw_path[:, 0], raw_path[:, 1], linestyle="--", label="Raw path")
    ax.plot(corrected_path[:, 0], corrected_path[:, 1], label="Camera-corrected path")
    ax.set_title(
        "Camera stabilization: raw vs corrected"
        if enabled
        else "Camera stabilization is disabled"
    )
    ax.set_xlabel("Horizontal displacement from start (m)")
    ax.set_ylabel("Vertical displacement from start (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.subplots_adjust(left=0.24, right=0.66, bottom=0.1, top=0.95)
    path = output_dir / "camera_stabilization.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_analysis_plots(
    output_dir: str | Path,
    timestamps: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    analysis: dict[str, np.ndarray],
    path_title: str = "Bar Path",
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    def plot(
        names: list[str],
        title: str,
        filename: str,
        reference_lines: tuple[float, ...] = (),
    ) -> Path:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name in names:
            ax.plot(timestamps[:len(analysis[name])], analysis[name], label=name)
        for value in reference_lines:
            ax.axhline(
                value,
                color="gray",
                linestyle="--",
                label=f"Free-fall reference ({value:g} m/s²)",
            )
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = output_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    created.append(
        plot(
            ["displacement_x_m", "displacement_y_m", "displacement_m"],
            "Displacement (m)",
            "displacement.png",
        )
    )
    created.append(
        plot(
            ["velocity_x_m_s", "velocity_y_m_s", "velocity_m_s"],
            "Velocity (m/s)",
            "velocity.png",
        )
    )
    created.append(
        plot(
            ["acceleration_x_m_s2", "acceleration_y_m_s2", "acceleration_m_s2"],
            "Acceleration (m/s²)",
            "acceleration.png",
            reference_lines=(-9.81,),
        )
    )
    created.append(
        plot(
            [
                "gravitational_power_kW",
                "net_vertical_power_kW",
            ],
            "Estimated vertical power (kW)",
            "power.png",
        )
    )
    created.append(
        plot(
            ["gravitational_energy_kWh", "net_vertical_energy_kWh"],
            "Cumulative vertical energy (kWh)",
            "energy.png",
        )
    )

    path_displacements = bar_path_displacements(x, y)
    fig, ax = plt.subplots(figsize=(6, 10))
    ax.plot(path_displacements[:, 0], path_displacements[:, 1], label="Bar path")
    ax.scatter(path_displacements[0, 0], path_displacements[0, 1], color="green", label="Start")
    ax.scatter(path_displacements[-1, 0], path_displacements[-1, 1], color="red", label="End")
    ax.set_title(path_title)
    ax.set_xlabel("Horizontal displacement from start (m)")
    ax.set_ylabel("Vertical displacement from start (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.linspace(*ax.get_xlim(), 3))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.subplots_adjust(left=0.24, right=0.66, bottom=0.1, top=0.95)
    path = output_dir / "bar_path.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    created.append(path)
    return created
