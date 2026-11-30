"""SI-unit displacement, velocity, acceleration, power, and energy calculations."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter


class Biomechanics:
    def __init__(
        self,
        fps: float,
        mass_kg: float = 20.0,
        smoothing_window: int = 13,
    ) -> None:
        if fps <= 0:
            raise ValueError("Frame rate must be positive.")
        if mass_kg <= 0:
            raise ValueError("Barbell mass must be positive.")
        if smoothing_window < 3:
            raise ValueError("Smoothing window must be at least 3 frames.")
        self.dt = 1.0 / fps
        self.mass_kg = mass_kg
        self.smoothing_window = smoothing_window

    def analyze(self, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("x and y must be one-dimensional arrays of equal length.")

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

        def interpolate_missing(values: np.ndarray) -> np.ndarray:
            valid = np.isfinite(values)
            if not valid.any():
                raise ValueError("At least one valid calibrated position is required.")
            indices = np.arange(len(values))
            return np.interp(indices, indices[valid], values[valid])

        x = interpolate_missing(x)
        y = interpolate_missing(y)

        if len(x) >= 5:
            window = min(self.smoothing_window, len(x) if len(x) % 2 else len(x) - 1)
            if window % 2 == 0:
                window -= 1
            polyorder = min(3, window - 1)
            filtered_x = median_filter(x, size=3, mode="nearest")
            filtered_y = median_filter(y, size=3, mode="nearest")
            smooth_x = savgol_filter(filtered_x, window, polyorder)
            smooth_y = savgol_filter(filtered_y, window, polyorder)
            vx = savgol_filter(filtered_x, window, polyorder, deriv=1, delta=self.dt)
            vy = savgol_filter(filtered_y, window, polyorder, deriv=1, delta=self.dt)
            ax = savgol_filter(filtered_x, window, polyorder, deriv=2, delta=self.dt)
            ay = savgol_filter(filtered_y, window, polyorder, deriv=2, delta=self.dt)
        else:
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
    def summary(results: dict[str, np.ndarray]) -> dict[str, float]:
        summary: dict[str, float] = {}
        for name, values in results.items():
            if len(values) and not name.startswith("smoothed_"):
                summary[f"peak_{name}"] = float(np.nanmax(values))
                summary[f"mean_{name}"] = float(np.nanmean(values))
        return summary
