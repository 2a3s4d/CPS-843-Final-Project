"""SI-unit displacement, velocity, acceleration, power, and energy calculations."""

import numpy as np
from scipy.ndimage import median_filter

from config import smoothing_window_for_fps


class Biomechanics:
    def __init__(
        self,
        fps: float,
        mass_kg: float = 20.0,
        smoothing_window: int | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError("Frame rate must be positive.")
        if mass_kg <= 0:
            raise ValueError("Barbell mass must be positive.")
        if smoothing_window is None:
            smoothing_window = smoothing_window_for_fps(fps)
        if smoothing_window < 3:
            raise ValueError("Smoothing window must be at least 3 frames.")
        self.dt = 1.0 / fps
        self.mass_kg = mass_kg
        self.smoothing_window = smoothing_window

    def analyze(
        self,
        x: np.ndarray,
        y: np.ndarray,
        confidence: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("x and y must be one-dimensional arrays of equal length.")
        if confidence is None:
            confidence = np.ones(len(x), dtype=float)
        else:
            confidence = np.asarray(confidence, dtype=float)
            if confidence.ndim != 1 or len(confidence) != len(x):
                raise ValueError("confidence must be a one-dimensional array matching x and y.")
            confidence = np.clip(
                np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0),
                0.0,
                1.0,
            )

        if len(x) == 0:
            empty = np.array([], dtype=float)
            return {
                name: empty.copy()
                for name in (
                    "smoothed_x_m", "smoothed_y_m",
                    "displacement_x_m", "displacement_y_m", "displacement_m",
                    "velocity_x_m_s", "velocity_y_m_s", "velocity_m_s",
                    "acceleration_x_m_s2", "acceleration_y_m_s2", "acceleration_m_s2",
                    "gravitational_power_kW", "net_vertical_power_kW",
                    "gravitational_energy_kWh", "net_vertical_energy_kWh",
                )
            }

        valid = np.isfinite(x) & np.isfinite(y)
        if not valid.any():
            raise ValueError("At least one valid calibrated position is required.")

        if len(x) >= 3:
            smooth_x, smooth_y, vx, vy, ax, ay = self._smooth_offline(
                x,
                y,
                confidence,
                self.smoothing_window,
                self.dt,
            )
        else:
            indices = np.arange(len(x))
            x = np.interp(indices, indices[valid], x[valid])
            y = np.interp(indices, indices[valid], y[valid])
            smooth_x, smooth_y = x.copy(), y.copy()
            if len(x) == 1:
                vx = vy = ax = ay = np.zeros(1, dtype=float)
            else:
                vx = np.gradient(x, self.dt, edge_order=1)
                vy = np.gradient(y, self.dt, edge_order=1)
                ax = np.gradient(vx, self.dt, edge_order=1)
                ay = np.gradient(vy, self.dt, edge_order=1)

        dx = smooth_x - smooth_x[0]
        dy = smooth_y - smooth_y[0]
        displacement = np.hypot(dx, dy)

        velocity = np.hypot(vx, vy)
        acceleration = np.hypot(ax, ay)
        gravitational_power_w = self.mass_kg * 9.81 * vy
        net_vertical_power_w = self.mass_kg * (ay + 9.81) * vy

        def cumulative_energy_kwh(power_w: np.ndarray, positive_only: bool = False) -> np.ndarray:
            if positive_only:
                power_w = np.maximum(power_w, 0.0)
            energy_j = np.zeros(len(power_w), dtype=float)
            if len(power_w) > 1:
                energy_j[1:] = np.cumsum(
                    (power_w[:-1] + power_w[1:]) * 0.5 * self.dt
                )
            return energy_j / 3_600_000.0

        return {
            "smoothed_x_m": smooth_x,
            "smoothed_y_m": smooth_y,
            "displacement_x_m": dx,
            "displacement_y_m": dy,
            "displacement_m": displacement,
            "velocity_x_m_s": vx,
            "velocity_y_m_s": vy,
            "velocity_m_s": velocity,
            "acceleration_x_m_s2": ax,
            "acceleration_y_m_s2": ay,
            "acceleration_m_s2": acceleration,
            "gravitational_power_kW": gravitational_power_w / 1000.0,
            "net_vertical_power_kW": net_vertical_power_w / 1000.0,
            "gravitational_energy_kWh": cumulative_energy_kwh(
                gravitational_power_w, positive_only=True
            ),
            "net_vertical_energy_kWh": cumulative_energy_kwh(net_vertical_power_w),
        }

    @staticmethod
    def _smooth_offline(
        x: np.ndarray,
        y: np.ndarray,
        confidence: np.ndarray,
        window: int,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = np.arange(len(x))
        valid = np.isfinite(x) & np.isfinite(y)
        filled_x = np.interp(indices, indices[valid], x[valid])
        filled_y = np.interp(indices, indices[valid], y[valid])

        # Reject isolated localization jumps before fitting each two-sided window.
        residual_x = filled_x - median_filter(filled_x, size=5, mode="nearest")
        residual_y = filled_y - median_filter(filled_y, size=5, mode="nearest")
        residual_magnitude = np.hypot(residual_x, residual_y)
        valid_residuals = residual_magnitude[valid]
        residual_center = float(np.median(valid_residuals))
        residual_scale = 1.4826 * float(
            np.median(np.abs(valid_residuals - residual_center))
        )
        outlier_limit = max(0.05, residual_center + 6.0 * residual_scale)
        outliers = valid & (residual_magnitude > outlier_limit)

        measurement_weights = np.where(
            valid & ~outliers,
            np.maximum(confidence, 0.05) ** 2,
            0.0,
        )
        # Interpolated samples bridge short gaps but are deliberately weak evidence.
        measurement_weights[~valid] = 0.01

        window = max(3, min(window, len(x)))
        if window % 2 == 0:
            window -= 1
        half_window = window // 2
        smoothed_x = np.empty_like(filled_x)
        smoothed_y = np.empty_like(filled_y)
        vx = np.empty_like(filled_x)
        vy = np.empty_like(filled_y)
        ax = np.empty_like(filled_x)
        ay = np.empty_like(filled_y)

        for index in range(len(x)):
            start = max(0, index - half_window)
            stop = min(len(x), index + half_window + 1)
            local_indices = np.arange(start, stop)
            time_offsets = (local_indices - index) * dt
            time_scale = max(float(np.max(np.abs(time_offsets))), dt)
            normalized_time = time_offsets / time_scale
            degree = min(2, len(local_indices) - 1)
            design = np.column_stack(
                [normalized_time**order for order in range(degree + 1)]
            )
            weights = measurement_weights[start:stop].copy()
            robust_weights = np.ones_like(weights)
            local_x = filled_x[start:stop]
            local_y = filled_y[start:stop]

            coefficients_x = coefficients_y = None
            for _ in range(3):
                combined_weights = weights * robust_weights
                root_weights = np.sqrt(combined_weights)
                coefficients_x = np.linalg.lstsq(
                    design * root_weights[:, None],
                    local_x * root_weights,
                    rcond=None,
                )[0]
                coefficients_y = np.linalg.lstsq(
                    design * root_weights[:, None],
                    local_y * root_weights,
                    rcond=None,
                )[0]
                residuals = np.hypot(
                    design @ coefficients_x - local_x,
                    design @ coefficients_y - local_y,
                )
                observed = weights > 0.02
                if not observed.any():
                    break
                center_residual = float(np.median(residuals[observed]))
                scale = 1.4826 * float(
                    np.median(np.abs(residuals[observed] - center_residual))
                )
                cutoff = max(0.004, center_residual + 1.5 * scale)
                robust_weights = np.minimum(
                    1.0,
                    cutoff / np.maximum(residuals, 1e-12),
                )

            smoothed_x[index] = coefficients_x[0]
            smoothed_y[index] = coefficients_y[0]
            vx[index] = coefficients_x[1] / time_scale if degree >= 1 else 0.0
            vy[index] = coefficients_y[1] / time_scale if degree >= 1 else 0.0
            ax[index] = (
                2.0 * coefficients_x[2] / time_scale**2 if degree >= 2 else 0.0
            )
            ay[index] = (
                2.0 * coefficients_y[2] / time_scale**2 if degree >= 2 else 0.0
            )

        return smoothed_x, smoothed_y, vx, vy, ax, ay

    @staticmethod
    def summary(results: dict[str, np.ndarray]) -> dict[str, float]:
        summary: dict[str, float] = {}
        for name, values in results.items():
            if len(values) and not name.startswith("smoothed_"):
                summary[f"peak_{name}"] = float(np.nanmax(values))
                summary[f"mean_{name}"] = float(np.nanmean(values))
        return summary
