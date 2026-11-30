# Advanced Barbell Tracking and Biomechanical Analysis

Python/OpenCV application for detecting, tracking, and analyzing barbell plate movement in a weightlifting video.

## Features

- MP4, AVI, and MOV video processing
- CLAHE/bilateral preprocessing, multi-threshold Hough circles, and color-contour ellipse fitting for angled plates
- Frame-by-frame local plate re-detection with radius and movement constraints
- CSRT plate tracking with confidence
- Camera-motion compensation using background ORB features and RANSAC
- Approximate plate-diameter calibration or camera calibration hooks
- Savitzky-Golay trajectory smoothing
- Displacement (m), velocity (m/s), acceleration (m/s²), estimated power (kW), and cumulative energy (kWh)
- Annotated MP4, CSV, plots, and summary export

## Setup

```powershell
py -m pip install -r requirements.txt
```

## Run

```powershell
py main.py "path\to\lift.mp4" --manual --mass 100
```

Use `--no-stabilization` to disable camera compensation. Use `--start-frame` and `--end-frame` to select a range. The default 13-frame median/Savitzky-Golay smoothing can be adjusted with `--smoothing-window` (use an odd number).

Run the focused detector and stabilization tests with `py -m unittest discover -s tests`.

## Detection and analysis pipeline

1. **Load the video:** OpenCV reads the input video and starts at `--start-frame`. Processing stops at `--end-frame` when provided, or at the end of the video.
2. **Find the plate:** The first frame is processed by the automatic detector, which enhances grayscale contrast and checks for circles with Hough detection and colored plate contours with ellipse fitting. If automatic detection fails, the program asks for a manual selection; pass `--manual` to select the plate manually from the start.
3. **Initialize tracking and calibration:** The detected plate initializes a CSRT tracker. Its radius provides an approximate pixel-to-meter scale; when an ellipse is fitted, the major axis sets the scale and an approximate affine correction compensates for the plate's apparent tilt.
4. **Track through the video:** For each frame, the program searches near the previous plate position for a fresh detection and checks its movement and agreement with the CSRT tracker. If a valid detection is unavailable, the tracker can provide a lower-confidence position. Camera motion is estimated independently from background ORB features with RANSAC, excluding the plate area; unreliable estimates do not add a new correction.
5. **Convert and analyze the path:** Camera-corrected plate positions are converted to meters, and missing positions are interpolated for analysis. The trajectory is smoothed before displacement, velocity, acceleration, power, and energy are calculated using the video frame rate and supplied barbell mass.
6. **Export results:** The `output/<video-name>/` folder contains the per-frame `trajectory_analysis.csv`, biomechanical plots, `camera_stabilization.png`, `summary.txt`, and two annotated videos. `annotated.mp4` retains the camera view; `annotated_rectified.mp4` shows the stabilized view with any ellipse-based correction.

## Calibration

Automatic initialization combines circle detection with ellipse fitting on saturated red, green, and blue plate contours to better handle angled plates. When multiple plates are visible, initialization can prefer a substantially larger, well-supported colored ellipse as the foreground plate. Tracking uses the fitted ellipse to size its CSRT region and rejects local detections that disagree strongly with the tracker. For other colors or if initialization is incorrect, use `--manual`.

When automatic initialization fits a colored plate ellipse, the path calculation applies a fixed ellipse-derived affine correction before converting the path to meters. It stretches the ellipse's minor axis to match its major axis and uses the major diameter for scale. This is an approximate side-view correction under weak-perspective assumptions, not a full perspective calibration; a single ellipse cannot uniquely determine a metric homography. The correction assumes the plate keeps its orientation and the bar path stays in the plate's plane. Manual selection or circle-only detection falls back to uniform plate-radius scaling. Accurate measurements require reference calibration; `CameraCalibration.calibrate_from_reference()` accepts at least four known image/world point pairs. The CSV's world coordinates and derived biomechanical values use the selected calibration method.

Instantaneous vertical power estimates are reported in kW; accumulated positive gravitational work and signed net vertical work are reported in kWh. The annotated video and bar-path plot use the same smoothed track, and the bar-path graph uses an equal meter-per-unit scale on both axes. `annotated.mp4` remains in the original camera perspective; `annotated_rectified.mp4` applies the path's affine rectification to each frame and draws the path in the rectified view. The graph and CSV use the calibrated/rectified path. Camera stabilization status is overlaid on the original-perspective annotation and exported per frame in the CSV, along with feature-match counts and estimated correction offsets. `camera_stabilization.png` compares raw and camera-corrected paths; the summary reports how many frame-to-frame transforms were successfully applied. If a transform cannot be estimated reliably, that frame pair uses no new correction. Acceleration is smoothed with a Savitzky-Golay derivative; the plot marks -9.81 m/s² as the free-fall reference, but does not clamp measured acceleration to it. Bar acceleration can fall below -g if an external downward force is applied, and tracking/calibration uncertainty can also cause deviations. A 2D video cannot determine all 3D forces or work.
