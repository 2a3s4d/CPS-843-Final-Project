"""Shared configuration for the barbell tracking application."""

import math
from dataclasses import dataclass


def smoothing_window_for_fps(fps: float) -> int:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Frame rate must be positive and finite.")

    window = int(fps * 0.5)
    if window % 2 == 0:
        window -= 1
    return max(17, window)


@dataclass
class ProcessingConfig:
    plate_diameter_m: float = 0.45
    barbell_mass_kg: float = 20.0
    smoothing_window: int | None = None
    smoothing_method: str = "savitzky-golay"
    stabilization_enabled: bool = True
    start_frame: int = 0
    end_frame: int | None = None
