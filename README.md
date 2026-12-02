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

Use `--vanishing-point-rectification` to choose a detected plane and rectify the view before plate detection and tracking:

```powershell
py main.py "path\to\lift.mp4" --vanishing-point-rectification --mass 100
```

The option opens a preview of detected orthogonal line-family pairs with their vanishing lines. Press **N/P** to browse candidates, **Enter** to select, or **Q/Esc** to cancel. This interactive option needs an OpenCV GUI session. Use `--no-stabilization` to disable camera compensation. Use `--start-frame` and `--end-frame` to select a range. The default 13-frame median/Savitzky-Golay smoothing can be adjusted with `--smoothing-window` (use an odd number).

Run the focused detector and stabilization tests with `py -m unittest discover -s tests`.

## Detection and analysis pipeline

1. **Load a reference frame:** OpenCV reads the input video and starts at `--start-frame`. Processing stops at `--end-frame` when provided, or at the end of the video.
2. **Optionally estimate and rectify a plane:** With `--vanishing-point-rectification`, Canny edges and probabilistic Hough line segments are grouped into candidate parallel-line families. RANSAC-style intersection voting estimates a vanishing point for each family. Candidate pairs are treated as orthogonal directions in one plane; assuming a centered principal point, square pixels, and zero camera skew, their geometry estimates focal length and the plane orientation. A rotation-induced projective homography then makes the selected plane front-facing. A preview overlays each candidate's line families and vanishing lines so the user can choose the plane. The selected warp is applied before plate detection and tracking. Without this option, frames are processed in the original view.
3. **Find the plate:** The automatic detector enhances grayscale contrast with CLAHE and bilateral filtering, then proposes circular candidates with the Hough circle transform. It also thresholds saturated red, green, and blue pixels in HSV, closes small gaps, finds contours, and fits ellipses for oblique plates. Candidates are filtered and scored using edge support, color, size, contour fill, and location. If automatic detection fails, the program asks for manual selection; pass `--manual` to select the plate manually from the start.
4. **Initialize tracking and scale:** The chosen plate initializes a CSRT tracker. Its detected radius provides an approximate pixel-to-meter scale. In the default view, a fitted ellipse can additionally provide the existing approximate affine correction. With the optional plane warp enabled, the detected radius in the rectified frame is used with the supplied plate diameter.
5. **Track through the video:** For each frame, the program searches near the previous plate position for a fresh detection and checks its movement and agreement with the CSRT tracker. If a valid detection is unavailable, the tracker can provide a lower-confidence position. Camera motion is estimated independently from background ORB features with RANSAC, excluding the plate area; unreliable estimates do not add a new correction.
6. **Convert and analyze the path:** Camera-corrected plate positions are converted to meters, and missing positions are interpolated for analysis. The trajectory is smoothed before displacement, velocity, acceleration, power, and energy are calculated using the video frame rate and supplied barbell mass.
7. **Export results:** The `output/<video-name>/` folder contains the per-frame `trajectory_analysis.csv`, biomechanical plots, `camera_stabilization.png`, `summary.txt`, and two annotated videos. `annotated.mp4` retains the original camera view; `annotated_rectified.mp4` shows the stabilized view with the selected plane rectification when enabled (or the default ellipse-based correction otherwise).

## Calibration

Automatic initialization combines circle detection with ellipse fitting on saturated red, green, and blue plate contours to better handle angled plates. When multiple plates are visible, initialization can prefer a substantially larger, well-supported colored ellipse as the foreground plate. Tracking uses the fitted ellipse to size its CSRT region and rejects local detections that disagree strongly with the tracker. For other colors or if initialization is incorrect, use `--manual`.

By default, when automatic initialization fits a colored plate ellipse, the path calculation applies a fixed ellipse-derived affine correction before converting the path to meters. It stretches the ellipse's minor axis to match its major axis and uses the major diameter for scale. This is an approximate side-view correction under weak-perspective assumptions.

The optional `--vanishing-point-rectification` mode uses single-view metrology. It estimates focal length from an orthogonal vanishing-point pair and assumes the principal point is at the image center, with square pixels and zero skew. The user must select a candidate whose two line families are truly parallel and perpendicular directions in the plane of the bar path/plate faces. It then rotates the camera view to make that plane front-facing and uses the known plate diameter for scale. A wrong plane selection, lens distortion, weak line geometry, or bar motion out of the selected plane can produce a misleading path; the program reports an error rather than silently reverting when no candidate is available or the selection is cancelled. Warping the full image also distorts objects outside the selected plane.

Neither ellipse rectification nor vanishing-point rectification replaces a full camera calibration. For measurements that need stronger metric accuracy, `CameraCalibration.calibrate_from_reference()` accepts at least four known image/world point pairs. The CSV's world coordinates and derived biomechanical values use the selected calibration method.

Instantaneous vertical power estimates are reported in kW; accumulated positive gravitational work and signed net vertical work are reported in kWh. The annotated video and bar-path plot use the same smoothed track, and the bar-path graph uses an equal meter-per-unit scale on both axes. `annotated.mp4` remains in the original camera perspective; `annotated_rectified.mp4` applies the selected plane's projective rectification when enabled, or the default ellipse-based correction otherwise, and draws the path in that view. The graph and CSV use the calibrated/rectified path. Camera stabilization status is overlaid on the original-perspective annotation and exported per frame in the CSV, along with feature-match counts and estimated correction offsets. `camera_stabilization.png` compares raw and camera-corrected paths; the summary reports how many frame-to-frame transforms were successfully applied. If a transform cannot be estimated reliably, that frame pair uses no new correction. Acceleration is smoothed with a Savitzky-Golay derivative; the plot marks -9.81 m/s² as the free-fall reference, but does not clamp measured acceleration to it. Bar acceleration can fall below -g if an external downward force is applied, and tracking/calibration uncertainty can also cause deviations. A 2D video cannot determine all 3D forces or work.
