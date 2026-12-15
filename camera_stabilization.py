"""Camera-motion compensation using sparse feature matching."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraMotionEstimate:
    transform: np.ndarray | None
    matches: int
    inliers: int
    status: str

    @property
    def inlier_ratio(self) -> float:
        return self.inliers / self.matches if self.matches else 0.0


class CameraStabilizer:
    def __init__(self, max_features: int = 1200) -> None:
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    @staticmethod
    def _feature_mask(
        frame: np.ndarray,
        exclude_center: tuple[float, float] | None,
        exclude_radius: float | None,
    ) -> np.ndarray | None:
        if exclude_center is None or exclude_radius is None or exclude_radius <= 0:
            return None
        mask = np.full(frame.shape[:2], 255, dtype=np.uint8)
        cv2.circle(
            mask,
            (round(exclude_center[0]), round(exclude_center[1])),
            round(exclude_radius),
            0,
            thickness=-1,
        )
        return mask

    def estimate_transform(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        exclude_center: tuple[float, float] | None = None,
        exclude_radius: float | None = None,
        current_exclude_center: tuple[float, float] | None = None,
    ) -> CameraMotionEstimate:
        previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        previous_mask = self._feature_mask(previous, exclude_center, exclude_radius)
        current_mask = self._feature_mask(
            current,
            current_exclude_center if current_exclude_center is not None else exclude_center,
            exclude_radius,
        )
        kp1, des1 = self.orb.detectAndCompute(previous_gray, previous_mask)
        kp2, des2 = self.orb.detectAndCompute(current_gray, current_mask)
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            return CameraMotionEstimate(None, 0, 0, "insufficient-features")

        matches = self.matcher.match(des1, des2)
        if len(matches) < 8:
            return CameraMotionEstimate(None, len(matches), 0, "insufficient-matches")
        matches = sorted(matches, key=lambda match: match.distance)
        matches = matches[: min(300, len(matches))]
        src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        transform, inlier_mask = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
        inliers = int(np.count_nonzero(inlier_mask)) if inlier_mask is not None else 0
        inlier_ratio = inliers / len(matches)
        if transform is None:
            return CameraMotionEstimate(None, len(matches), inliers, "transform-failed")
        if inliers < 6 or inlier_ratio < 0.2:
            return CameraMotionEstimate(None, len(matches), inliers, "weak-consensus")

        inlier_indices = inlier_mask.reshape(-1).astype(bool)
        source_inliers = src.reshape(-1, 2)[inlier_indices]
        destination_inliers = dst.reshape(-1, 2)[inlier_indices]
        if min(
            self._spatial_coverage(source_inliers, previous.shape[:2]),
            self._spatial_coverage(destination_inliers, current.shape[:2]),
        ) < 0.02:
            return CameraMotionEstimate(
                None, len(matches), inliers, "weak-spatial-coverage"
            )

        projected = cv2.transform(
            source_inliers.reshape(-1, 1, 2), transform
        ).reshape(-1, 2)
        reprojection_errors = np.linalg.norm(
            projected - destination_inliers, axis=1
        )
        if (
            float(np.median(reprojection_errors)) > 1.5
            or float(np.percentile(reprojection_errors, 90)) > 2.5
        ):
            return CameraMotionEstimate(
                None, len(matches), inliers, "high-reprojection-error"
            )
        return CameraMotionEstimate(transform, len(matches), inliers, "applied")

    @staticmethod
    def _spatial_coverage(points: np.ndarray, frame_shape: tuple[int, ...]) -> float:
        hull = cv2.convexHull(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2))
        frame_area = frame_shape[0] * frame_shape[1]
        return float(cv2.contourArea(hull)) / frame_area if frame_area else 0.0

    def cumulative_transform(self, transform: np.ndarray | None) -> np.ndarray:
        if transform is None:
            return np.eye(3, dtype=np.float32)
        matrix = np.eye(3, dtype=np.float32)
        matrix[:2, :] = transform.astype(np.float32)
        return matrix

    def inverse_transform(self, transform: np.ndarray | None) -> np.ndarray:
        if transform is None:
            return np.eye(3, dtype=np.float32)
        matrix = self.cumulative_transform(transform)
        return np.linalg.inv(matrix).astype(np.float32)
