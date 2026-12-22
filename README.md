# Football Tactical Analysis Pipeline (YOLO + Dynamic Homography)

An end-to-end computer vision and spatial analytics pipeline that transforms raw broadcast football footage into structured tactical data (`CSV`), a 2D equal-scale top-down pitch radar video, and time-series defensive shape visualizations.

## Demo & Visual Outputs



https://github.com/user-attachments/assets/6d89f552-ccad-4c42-87a0-5d6c53c14dac



![Defensive Shape Over Time — Polish v2](outputs/tactical_summary_final.png)

## Problem Statement

Broadcast sports clips contain rich tactical information, but raw pixels cannot directly answer quantitative coaching questions such as:
- How compact is the defensive back-line width over time?
- How deep is the defensive line relative to the goal?
- When do gaps between defenders exceed an `8 m` danger threshold?

This project converts unstructured broadcast video (`848×478`, `~25 FPS`, `250 frames` / `10 s`) into structured frame-level metrics.

## Pipeline Architecture

1. **Detection & Multi-Object Tracking:** `YOLOv8m` (`classes=[0, 32]` for players and ball) paired with `ByteTrack` for persistent player IDs across frames.
2. **Camera Calibration (Static Homography):** 6-point least-squares homography (`cv2.findHomography`) calibrated on FIFA 6-yard and 18-yard penalty box corners, independently validated against the `7.32 m` goal width.
3. **Dynamic Pitch Tracking (Camera Pan Compensation):** Masked Lucas-Kanade Optical Flow (`cv2.calcOpticalFlowPyrLK`) + `RANSAC` homography updates restricted to turf and white pitch lines (masking out crowd, ad boards, and jerseys).
4. **Team & Goalkeeper Classification:** Unsupervised `KMeans` (`k=2`) clustering in CIE `Lab` color space on non-grass torso crops (`235` samples) to separate yellow vs. blue kits, plus a persistent ID-voting lock for the goalkeeper near the goal mouth.
5. **Tactical Metric Extraction & Smoothing (v2 Polish):**
   - Projects player footpoints to pitch meters `(x, y)` to compute back-line height, back-line width, inter-defender gaps, and player speeds.
   - Applies a **7-frame rolling median buffer** to suppress single-frame back-line jumps and an **8-frame window + EMA smoothing (`0.2/0.8`) with a `32 km/h` cap** to curb velocity spikes.

## Validation & v1 → v2 Iteration Highlights

### Calibration Check
- **6-Point Homography Fit Errors (`calib_check_v2.png`):** `P1: 0.74 m`, `P2: 0.67 m`, `P3: 0.63 m`, `P4: 0.36 m`, `P5: 0.40 m`, `P6: 0.16 m`.
- **Independent Goal-Width Check:** Measured **`6.74 m`** vs. FIFA standard **`7.32 m`** (`0.58 m` error).
- **Dynamic Tracking vs. Static Baseline:** Static Frame-0 homography drifted off the pitch during the pan at Frame 75 (`3.0 s`), whereas dynamic optical-flow tracking stayed locked around the goal/penalty box with `34–95` RANSAC inliers across inspected frames.

### Snapshot Metrics (Polish v2)

| Frame (Time) | Def. Line Height | Back-Line Width | Avg / Max Gap | Max Speed | Inliers |
|---|---:|---:|---:|---:|---:|
| Frame 042 (`1.7 s`) | `14.8 m` | `48.6 m` | `16.4 / 20.3 m` | `29.1 km/h` | `34` |
| Frame 075 (`3.0 s`) | `8.4 m` | `42.6 m` | `14.9 / 20.8 m` | `28.9 km/h` | `45` |
| Frame 163 (`6.5 s`) | `4.0 m` | `31.9 m` | `12.3 / 20.9 m` | `28.5 km/h` | `75` |

### Key Engineering Improvements (v1 → v2)
- Suppressed rapid single-frame width oscillation seen in v1 (e.g., `27.95 m → 49.56 m → 29.17 m → 50.44 m` over `0.04 s` steps) using rolling median smoothing.
- Reduced perspective/drift-induced speed outliers from `34.0 km/h` (v1) into a smoother `~20–31 km/h` envelope.
- Upgraded 2D radar contrast (white-bordered blue attacker markers, pill-backed `WIDTH:` label) and resolved chart legend/title overlap.

## Tactical Takeaway (First 10 Seconds)

As the attacking phase progresses toward the penalty area, the defending yellow unit drops from a **`~20–23 m`** line height to **`~3–5 m`** while compacting its back-line width from a **`~50–56 m`** peak down toward **`~24–28 m`**. However, the widest gap between tracked defenders remains above the **`8 m`** alert line throughout the sequence.

## Repository Structure

```text
├── notebooks/football_tracking_analysis.ipynb   # Full Colab pipeline (calibration, tracking, v2 polish)
├── outputs/
│   ├── football_radar_v2.mp4                    # Side-by-side broadcast + 2D radar output video
│   ├── tactical_metrics_v2.csv                  # Frame-by-frame structured tactical dataset
│   └── tactical_summary_final.png               # Cleaned time-series tactical summary chart
└── assets/                                      # Calibration & camera-drift diagnostic figures
```

## Tech Stack

- **Python** | **OpenCV** | **YOLOv8 (`ultralytics`)** | **ByteTrack (`lap`)** | **Scikit-learn (`KMeans`)** | **NumPy** | **Pandas** | **Matplotlib** | **FFmpeg**

## Known Limitations & Honest Notes

- **Accumulated Camera Drift:** Frame-to-frame optical flow gradually drifts over long camera pans (`~15–25 px` / `~1–2 m` on later frames), so processing is scoped to the verified first `10 s` (`250` frames).
- **Calibration Margin:** Manual pixel corner selection from a low-resolution `848×478` broadcast frame yielded a `0.58 m` goal-width error, which slightly affects meter and speed precision.
- **Occasional GK Flicker:** Despite persistent ID voting, the goalkeeper briefly reverted to an outfield blue label around Frame 075 (`3.0 s`) during heavy pan drift / ID reassignment.
- **Approximated Speeds:** Reported peak speeds (`~20–31 km/h`) are influenced by homography drift and should be treated as directional estimates rather than broadcast-grade optical tracking speeds.

## Future Improvements

- Replace frame-to-frame optical flow with learned **pitch-keypoint detection** to handle full-match panning and zooms without cumulative drift.
- Add an **interactive Power BI / Streamlit dashboard** over `tactical_metrics_v2.csv` for gap-alert filtering and frame lookup.
