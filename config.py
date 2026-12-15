"""Shared configuration for the barbell tracking application."""

from dataclasses import dataclass


@dataclass
class ProcessingConfig:
    plate_diameter_m: float = 0.45
    barbell_mass_kg: float = 20.0
    smoothing_window: int = 29
    smoothing_method: str = "savitzky-golay"
    stabilization_enabled: bool = True
    start_frame: int = 0
    end_frame: int | None = None
