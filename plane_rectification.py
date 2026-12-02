"""Vanishing-point estimation and interactive plane rectification."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class PlaneRectificationCandidate:
    vanishing_points: np.ndarray
    focal_length_px: float
    homography: np.ndarray
    first_family: np.ndarray
    second_family: np.ndarray
    score: float


def _line_equation(segment: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = np.asarray(segment, dtype=float)
    line = np.cross([x1, y1, 1.0], [x2, y2, 1.0])
    norm = np.hypot(line[0], line[1])
    if norm <= 1e-9:
        raise ValueError("Degenerate line segment.")
    return line / norm


def _estimate_vanishing_point(
    segments: np.ndarray,
    image_diagonal: float,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    lines = np.asarray([_line_equation(segment) for segment in segments])
    threshold = max(3.0, image_diagonal * 0.008)
    best_inliers = np.zeros(len(lines), dtype=bool)
    best_count = 0

    for first in range(len(lines)):
        for second in range(first + 1, len(lines)):
            intersection = np.cross(lines[first], lines[second])
            if abs(intersection[2]) < 1e-8:
                continue
            point = intersection[:2] / intersection[2]
            if not np.isfinite(point).all() or np.max(np.abs(point)) > image_diagonal * 100:
                continue
            inliers = np.abs(lines[:, :2] @ point + lines[:, 2]) <= threshold
            count = int(np.count_nonzero(inliers))
            if count > best_count:
                best_count = count
                best_inliers = inliers

    if best_count < 3:
        return None

    inlier_lines = lines[best_inliers]
    point, _, rank, _ = np.linalg.lstsq(
        inlier_lines[:, :2], -inlier_lines[:, 2], rcond=None
    )
    if rank < 2 or not np.isfinite(point).all():
        return None
    residuals = np.abs(inlier_lines[:, :2] @ point + inlier_lines[:, 2])
    return point, best_inliers, float(np.mean(residuals))


def _orientation_families(
    segments: np.ndarray,
    minimum_length: float,
) -> list[np.ndarray]:
    vectors = segments[:, 2:4] - segments[:, 0:2]
    lengths = np.linalg.norm(vectors, axis=1)
    angles = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), np.pi)
    bin_width = np.deg2rad(10.0)
    bin_count = int(np.ceil(np.pi / bin_width))
    bins = np.minimum((angles / bin_width).astype(int), bin_count - 1)
    bin_weights = np.bincount(bins, weights=lengths, minlength=bin_count)

    families: list[np.ndarray] = []
    consumed = np.zeros(len(segments), dtype=bool)
    for bin_index in np.argsort(bin_weights)[::-1]:
        center = (bin_index + 0.5) * bin_width
        difference = np.abs(angles - center)
        difference = np.minimum(difference, np.pi - difference)
        indexes = np.flatnonzero((difference <= np.deg2rad(7.5)) & ~consumed)
        if len(indexes) < 3 or float(np.sum(lengths[indexes])) < minimum_length:
            continue
        families.append(segments[indexes])
        consumed[indexes] = True
        if len(families) >= 10:
            break
    return families


def _rectification_from_vanishing_points(
    vanishing_points: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[float, np.ndarray] | None:
    width, height = image_size
    principal = np.array([width / 2.0, height / 2.0], dtype=float)
    first, second = np.asarray(vanishing_points, dtype=float)
    centered_first = first - principal
    centered_second = second - principal
    focal_squared = -float(np.dot(centered_first, centered_second))
    if not np.isfinite(focal_squared) or focal_squared <= 0:
        return None
    focal = math.sqrt(focal_squared)
    maximum_dimension = max(width, height)
    if not 0.25 * maximum_dimension <= focal <= 10.0 * maximum_dimension:
        return None

    intrinsic = np.array(
        [[focal, 0.0, principal[0]], [0.0, focal, principal[1]], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    inverse_intrinsic = np.linalg.inv(intrinsic)
    first_direction = inverse_intrinsic @ np.array([first[0], first[1], 1.0])
    second_direction = inverse_intrinsic @ np.array([second[0], second[1], 1.0])
    first_direction /= np.linalg.norm(first_direction)
    second_direction /= np.linalg.norm(second_direction)
    normal = np.cross(first_direction, second_direction)
    normal /= np.linalg.norm(normal)
    rotation_basis = np.column_stack((first_direction, second_direction, normal))
    left, _, right = np.linalg.svd(rotation_basis)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1.0
        rotation = left @ right

    homography = intrinsic @ rotation.T @ inverse_intrinsic
    homography /= np.max(np.abs(homography))
    return focal, homography.astype(np.float32)


def detect_plane_candidates(
    frame: np.ndarray,
    maximum_candidates: int = 8,
) -> list[PlaneRectificationCandidate]:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR frame.")
    if maximum_candidates <= 0:
        raise ValueError("maximum_candidates must be positive.")

    height, width = frame.shape[:2]
    diagonal = float(np.hypot(width, height))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(enhanced, 50, 150)
    detected = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 720.0,
        threshold=max(30, int(min(width, height) * 0.035)),
        minLineLength=max(30, int(min(width, height) * 0.06)),
        maxLineGap=max(8, int(min(width, height) * 0.015)),
    )
    if detected is None:
        return []

    segments = detected.reshape(-1, 4).astype(float)
    families = _orientation_families(
        segments,
        minimum_length=diagonal * 0.15,
    )
    estimates = []
    for family in families:
        estimate = _estimate_vanishing_point(family, diagonal)
        if estimate is not None:
            point, inliers, residual = estimate
            estimates.append(
                (point, family[inliers], residual, float(np.sum(
                    np.linalg.norm(family[inliers, 2:4] - family[inliers, :2], axis=1)
                )))
            )

    candidates: list[PlaneRectificationCandidate] = []
    for first_index in range(len(estimates)):
        for second_index in range(first_index + 1, len(estimates)):
            first = estimates[first_index]
            second = estimates[second_index]
            points = np.array([first[0], second[0]], dtype=float)
            result = _rectification_from_vanishing_points(
                points, (width, height)
            )
            if result is None:
                continue
            focal, homography = result
            score = (
                math.sqrt(first[3] * second[3])
                / (1.0 + (first[2] + second[2]) / diagonal * 100.0)
            )
            candidates.append(
                PlaneRectificationCandidate(
                    points.astype(np.float32),
                    focal,
                    homography,
                    first[1],
                    second[1],
                    score,
                )
            )

    candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    return candidates[:maximum_candidates]


def _line_boundary_intersections(
    point: np.ndarray,
    direction: np.ndarray,
    width: int,
    height: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return None
    direction = direction / norm
    line = np.cross(
        [point[0], point[1], 1.0],
        [point[0] + direction[0], point[1] + direction[1], 1.0],
    )
    a, b, c = line
    intersections: list[tuple[float, float]] = []
    if abs(b) > 1e-9:
        for x in (0.0, width - 1.0):
            y = -(a * x + c) / b
            if 0.0 <= y <= height - 1.0:
                intersections.append((x, y))
    if abs(a) > 1e-9:
        for y in (0.0, height - 1.0):
            x = -(b * y + c) / a
            if 0.0 <= x <= width - 1.0:
                intersections.append((x, y))
    if len(intersections) < 2:
        return None
    first = tuple(int(value) for value in np.rint(intersections[0]))
    second = tuple(int(value) for value in np.rint(intersections[1]))
    return first, second


def _draw_family(
    image: np.ndarray,
    segments: np.ndarray,
    vanishing_point: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    height, width = image.shape[:2]
    diagonal = float(np.hypot(width, height))
    for x1, y1, x2, y2 in segments:
        midpoint = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
        cv2.line(image, (round(x1), round(y1)), (round(x2), round(y2)), color, 2)
        clipped = _line_boundary_intersections(
            midpoint,
            vanishing_point - midpoint,
            width,
            height,
        )
        if clipped is not None:
            cv2.line(image, clipped[0], clipped[1], color, 1, cv2.LINE_AA)
        if np.linalg.norm(vanishing_point - midpoint) < diagonal * 0.15:
            cv2.circle(image, tuple(np.rint(vanishing_point).astype(int)), 8, color, -1)


def select_plane_candidate(
    frame: np.ndarray,
    candidates: list[PlaneRectificationCandidate],
) -> PlaneRectificationCandidate | None:
    if not candidates:
        return None
    window = "Select plane for perspective rectification"
    height, width = frame.shape[:2]
    scale = min(1.0, 1100.0 / width, 800.0 / height)
    display_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    selected = 0

    try:
        while True:
            display = cv2.resize(frame, display_size)
            candidate = candidates[selected]
            _draw_family(
                display,
                candidate.first_family * scale,
                candidate.vanishing_points[0] * scale,
                (255, 80, 40),
            )
            _draw_family(
                display,
                candidate.second_family * scale,
                candidate.vanishing_points[1] * scale,
                (40, 220, 255),
            )
            cv2.putText(
                display,
                f"Plane {selected + 1}/{len(candidates)} | estimated f={candidate.focal_length_px:.0f}px",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                display,
                "N/P: next/previous   Enter: select   Q/Esc: cancel",
                (12, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            cv2.imshow(window, display)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("n"), ord("]")):
                selected = (selected + 1) % len(candidates)
            elif key in (ord("p"), ord("[")):
                selected = (selected - 1) % len(candidates)
            elif key in (10, 13, 32):
                return candidate
            elif key in (ord("q"), 27):
                return None
    except cv2.error as error:
        raise RuntimeError(
            "Vanishing-point selection requires an OpenCV GUI display."
        ) from error
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass


def frame_transform_with_bounds(
    homography: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Translate a projective warp to a positive canvas, rejecting extreme bounds."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    homography = np.asarray(homography, dtype=np.float64)
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError("Frame homography must be a finite 3x3 matrix.")
    corners = np.array(
        [
            [0.0, 0.0, 1.0],
            [frame_width - 1.0, 0.0, 1.0],
            [frame_width - 1.0, frame_height - 1.0, 1.0],
            [0.0, frame_height - 1.0, 1.0],
        ],
        dtype=float,
    )
    projected = (homography @ corners.T).T
    if np.any(np.abs(projected[:, 2]) < 1e-5):
        raise RuntimeError("The selected plane sends a frame corner to infinity.")
    projected = projected[:, :2] / projected[:, 2, None]
    if not np.isfinite(projected).all():
        raise RuntimeError("The selected plane produces invalid frame bounds.")
    minimum = np.min(projected, axis=0)
    maximum = np.max(projected, axis=0)
    output_size = np.ceil(maximum - minimum + 1)
    original_area = frame_width * frame_height
    if (
        not np.isfinite(output_size).all()
        or np.any(output_size <= 0)
        or output_size[0] > frame_width * 6
        or output_size[1] > frame_height * 6
        or output_size[0] * output_size[1] > original_area * 20
    ):
        raise RuntimeError(
            "The selected plane would create an excessively large rectified frame."
        )
    output_width, output_height = output_size.astype(int)
    translation = np.eye(3, dtype=np.float64)
    translation[:2, 2] = -minimum
    return (
        (translation @ homography).astype(np.float32),
        (int(output_width), int(output_height)),
    )
