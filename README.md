# Advanced Barbell Tracking and Biomechanical Analysis

Python/OpenCV application for detecting, tracking, and analyzing barbell plate movement in a weightlifting video.

## Features

- MP4, AVI, and MOV video processing
- CLAHE/bilateral preprocessing, multi-threshold Hough circles, and robust color-contour ellipse fitting for angled plates
- Frame-by-frame local plate re-detection with radius and movement constraints
- Selectable CSRT or KLT plate tracking
- Camera-motion compensation using background ORB features and RANSAC
- Approximate plate-diameter calibration or camera calibration hooks
- Confidence-weighted, two-sided trajectory smoothing with isolated-jump rejection
- Displacement (m), velocity (m/s), acceleration (m/s²), estimated power (kW), and cumulative energy (kWh)
- Annotated MP4, CSV, plots, and summary export

## Setup

```powershell
py -m pip install -r requirements.txt
```

## Run

```powershell
py main.py "path\to\lift.mp4" --manual --mass 100 --tracker csrt
```

To run both CSRT and KLT on every MP4, MOV, or AVI in `Videos\`, using the first numeric value in each filename as the mass, run:

```powershell
.\run_all_videos.ps1
```

Each run completes (including manual plate selection) before the next starts. Videos without a numeric value in their filename are skipped.

Choose `--tracker csrt` or `--tracker klt`; CSRT is the default. Add `--select-candidate` to inspect the initial circle/ellipse detections and choose which plate to track with A/D or the arrow keys, then press Enter. Candidates below 0.70 confidence are hidden; if none meet the threshold, the app falls back to manual selection. Escape cancels. KLT follows corner features inside the initial plate region and may follow a rim or nearby detail instead of the hub in oblique or visually cluttered shots. Compare the annotated video with the desired plate center; for clips such as `IMG_1718.mov`, prefer CSRT if KLT drifts. Use `--no-stabilization` to disable camera compensation. Use `--start-frame` and `--end-frame` to select a range. The smoothing window defaults to an odd window of about half a second based on the video's frame rate (29 frames at 60 FPS and 17 at 30 FPS) and can be adjusted with `--smoothing-window`.

Run the focused detector and stabilization tests with `py -m unittest discover -s tests`.

## Detection and analysis pipeline

1. **Load the video:** OpenCV reads the input video and starts at `--start-frame`. Processing stops at `--end-frame` when provided, or at the end of the video.
2. **Find the plate:** The first frame is processed by the automatic detector, which enhances grayscale contrast and checks for circles with Hough detection and colored plate contours with ellipse fitting and contour-outlier rejection. By default, the user chooses a candidate from those with over a 70% confidence; pass `--no-select-candidate` to automatically select the candidate with the highest confidence. If automatic detection fails, the program asks for a manual selection; pass `--manual` to select the plate manually from the start.
3. **Initialize tracking and calibration:** The detected plate initializes the selected CSRT or KLT tracker. Its radius provides an approximate pixel-to-meter scale; when an ellipse is fitted, the major axis sets the scale and an approximate affine correction compensates for the plate's apparent tilt.
4. **Track through the video:** For each frame, the program searches near a short-horizon motion prediction for a fresh detection and checks its displacement against both the tracker and a calibrated acceleration tolerance. If a valid detection is unavailable, the tracker can provide a lower-confidence position. Camera motion is estimated independently from background ORB features with RANSAC, excluding the plate area; unreliable estimates do not add a new correction.
5. **Convert and analyze the path:** Camera-corrected plate/hub positions are converted to meters. Low-confidence samples have less influence, isolated localization jumps are rejected, and short gaps are bridged with weakly weighted interpolation. A two-sided local quadratic fit uses both earlier and later frames before displacement, velocity, acceleration, power, and energy are calculated using the video frame rate and supplied barbell mass. Adjust `--smoothing-window` to control the fit window.
6. **Export results:** The `output/<video-name>-<tracker>-s-<smoothing-window>[-no-stabilization]/` folder contains the per-frame `trajectory_analysis.csv`, biomechanical plots, `camera_stabilization.png`, `summary.txt`, and two annotated videos. The `no-stabilization` suffix is included only when camera stabilization is disabled. `annotated.mp4` retains the camera view; `annotated_rectified.mp4` shows the stabilized view with any ellipse-based correction.

## Calibration

Automatic initialization combines circle detection with ellipse fitting on red, blue, yellow, green, white, and black plate contours to better handle angled plates, including ellipses with a major-to-minor axis ratio up to 6:1. When multiple plates are visible, initialization can prefer a substantially larger, well-supported colored ellipse as the foreground plate. The fitted ellipse sizes the tracker's initialization region, and local detections that disagree strongly with the tracker are rejected. If initialization is incorrect, use `--manual`.

When automatic initialization fits a colored plate ellipse, the path calculation applies a fixed ellipse-derived affine correction before converting the path to meters. It stretches the ellipse's minor axis to match its major axis and uses the major diameter for scale. This is an approximate side-view correction under weak-perspective assumptions, not a full perspective calibration; a single ellipse cannot uniquely determine a metric homography. The correction assumes the plate keeps its orientation and the bar path stays in the plate's plane. Manual selection or circle-only detection falls back to uniform plate-radius scaling. Accurate measurements require reference calibration; `CameraCalibration.calibrate_from_reference()` accepts at least four known image/world point pairs. The CSV's world coordinates and derived biomechanical values use the selected calibration method.

Instantaneous vertical power estimates are reported in kW; accumulated positive gravitational work and signed net vertical work are reported in kWh. The annotated video and bar-path plot use the same smoothed track, and the bar-path graph uses an equal meter-per-unit scale on both axes. `annotated.mp4` remains in the original camera perspective; `annotated_rectified.mp4` applies the path's affine rectification to each frame and draws the path in the rectified view. The graph and CSV use the calibrated/rectified path. Camera stabilization status is overlaid on the original-perspective annotation and exported per frame in the CSV, along with feature-match counts and estimated correction offsets. `camera_stabilization.png` compares raw and camera-corrected paths; the summary reports how many frame-to-frame transforms were successfully applied. If a transform cannot be estimated reliably, that frame pair uses no new correction. Velocity and acceleration are derived from the same two-sided local quadratic fit used for the smoothed path. The plot marks -9.81 m/s² as the free-fall reference but does not clamp measured acceleration to it. Bar acceleration can fall below -g if an external downward force is applied, and tracking/calibration uncertainty can also cause deviations. A 2D video cannot determine all 3D forces or work.
