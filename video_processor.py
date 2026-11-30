"""Video loading and frame iteration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoProperties:
    fps: float
    frame_count: int
    width: int
    height: int
    duration_s: float


class VideoProcessor:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.capture = cv2.VideoCapture(self.path)
        if not self.capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {path}")

        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 30.0)
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def properties(self) -> VideoProperties:
        duration = self.frame_count / self.fps if self.fps > 0 else 0.0
        return VideoProperties(self.fps, self.frame_count, self.width, self.height, duration)

    def seek(self, frame_number: int) -> bool:
        return bool(self.capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number)))

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.capture.read()

    def frames(self, start: int = 0, end: int | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
        self.seek(start)
        stop = end if end is not None else self.frame_count
        for frame_number in range(start, stop):
            ok, frame = self.capture.read()
            if not ok:
                break
            timestamp = frame_number / self.fps
            yield frame_number, timestamp, frame

    def close(self) -> None:
        self.capture.release()

