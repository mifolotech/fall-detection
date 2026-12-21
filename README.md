# Fall Detection System — Privacy-Preserving Edge AI

A real-time fall detection prototype for elderly people in smart homes, running entirely on-device (CPU-only) with no cloud dependency and no external data transmission.

### 👉 [Try the live demo](https://huggingface.co/spaces/mifolotech/fall-detection) — runs 100% in your browser, your video never leaves your device

![Demo: a person walks, falls, and the V2 detector raises FALL DETECTED](assets/demo.gif)

_Demo video: [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) (Kwolek & Kepski, 2014), CC BY-NC-SA 4.0. The annotated GIF is shared under the same license; the code is MIT._

Built as a proof-of-concept for research on **privacy-preserving edge inference** using lightweight pose estimation.

---

## Problem

Falls are the leading cause of injury-related death among people aged 65 and older. Existing automated detection systems often rely on cloud-based processing, raising serious privacy concerns when cameras are deployed in private living spaces.

This project explores a local, on-device alternative: detecting falls in real time using skeletal pose estimation, with zero sensitive visual data leaving the device.

---

## Method

- **Pose Estimation:** MediaPipe Pose Landmarker (Lite model) detects 33 body keypoints per frame
- **Torso Angle:** Computes the angle between the shoulder midpoint and hip midpoint relative to the vertical axis. A standing person has an angle near 0°; a fallen person exceeds 60°
- **Body Shape (V2):** Width/height ratio of the skeleton's bounding box. A lying body is wider than tall, even when the torso looks vertical because the body lies along the camera axis
- **Fall Speed (V2):** A lying posture only counts if it follows a sudden motion (fast hip drop or fast torso tilt within 1 s), so slowly bending or lying down is ignored
- **Lost Person (V2):** If the person leaves the frame right after a sudden motion or during a fall in progress, the missing frames still count toward confirmation
- **Multi-frame Confirmation:** A fall is confirmed only after 15 consecutive frames in a lying posture (~0.5 seconds)
- **Fall Logging:** Every confirmed fall is automatically recorded in `fall_log.csv` with a timestamp
- **Inference:** Runs on CPU via TensorFlow Lite (embedded in MediaPipe) — no GPU required
- **Privacy:** All processing is local. No frames or keypoints are transmitted externally

---

## Architecture

Webcam Input
│
▼
MediaPipe Pose Landmarker (TFLite, CPU)
│
▼
Keypoint Extraction (33 keypoints)
│
▼
Fall Detection Logic — fall_logic.py
  V1: torso angle > 60° for 15 consecutive frames
  V2: (torso angle > 60° or body W/H > 1.0) after a sudden motion, for 15 frames
│
▼
Real-time Display (OpenCV) + Status Overlay

---

## Installation

**Requirements:** Python 3.10+

```bash
git clone https://github.com/mifolotech/fall-detection.git
cd fall-detection
python -m venv venv
venv\Scripts\activate        # Windows
pip install mediapipe opencv-python
```

---

## Usage

**Live webcam:**

```bash
python fall_detection.py
```

**Recorded video** (the annotated result is saved to `outputs/<name>_result.mp4`):

```bash
python fall_detection.py --video videos/fall-05-cam0.mp4
```

Useful options: `--version {v1,v2}` (default `v2`), `--output file.mp4`, `--no-display` (process without a window), `--credit "text"` (caption at the bottom), `--crop {auto,none,left,right}`.

- **Green — Standing:** person is upright
- **Orange — Possible fall:** lying posture detected, confirmation in progress
- **Red — FALL DETECTED:** lying posture for 15 consecutive frames
- Press **Q** to quit

---

## Live Demo (Hugging Face Space)

[huggingface.co/spaces/mifolotech/fall-detection](https://huggingface.co/spaces/mifolotech/fall-detection): pick an example, upload a video, or use your webcam, and compare V1 and V2.

Everything runs **in the visitor's browser** with MediaPipe Tasks Vision (WebAssembly, CPU): no server-side processing, no upload. The rules are a JavaScript port of `fall_logic.py` (`space_static/fall_logic.js`), checked to give identical decisions on the 70 test videos.

```bash
python space_static/publish.py --serve    # test locally at http://localhost:8000
python space_static/publish.py --upload   # publish (after `hf auth login`)
```

When the rules in `fall_logic.py` change, apply the same change to `space_static/fall_logic.js`.

---

## Evaluation on the UR Fall Detection Dataset

The detector was tested on videos from the [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) (front camera `cam0`). These videos place the depth map and the RGB image side by side; `--crop auto` keeps only the RGB half.

The full dataset was used: **30 falls** and **40 activities of daily living** (walking, sitting, bending, picking up objects, lying on a bed…).

```bash
# download the 70 cam0 videos into videos/ (fall-01..30, adl-01..40), then:
python evaluate.py   # V1 and V2 on every video -> outputs/evaluation.csv
python tune.py       # honest score of V2 (cross-validation)
```

### Results (blind test)

V2 parameters were tuned on the same dataset, so a score computed on all 70 videos would be optimistic. The honest score comes from **2-fold cross-validation**: tune on odd-numbered videos and test on even ones, then the reverse. Every video is tested once, with parameters chosen without it.

| | V1 (angle only) | V2 (angle + shape + speed) |
|---|---|---|
| Falls detected (recall) | 18/30 — 60.0% | **21/30 — 70.0%** |
| False alarms | 15/40 | 16/40 |
| Precision | 54.5% | 56.8% |
| F1-score | 57.1% | **62.7%** |
| CPU inference | ~25–35 ms/frame (~30 FPS), laptop CPU, no GPU | |

**What V2 fixed:** falls where the person leaves the frame while falling (e.g. `fall-01`), and some falls where the torso looks vertical but the body lies on the floor.

**What is still wrong — the next challenge:**
- **False alarms stay high (~40%).** Bending deeply, crouching, crawling or lying down on a bed look like a fall to a single 2D camera, and some of these movements are fast.
- **Falls along the camera axis** (e.g. `fall-03`): in a flat 2D image, the torso can still look upright.
- **Small dataset:** with 35 videos per fold, results vary a lot from one split to the other. The numbers are indicative, not definitive.

Dataset: B. Kwolek, M. Kepski, _Human fall detection on embedded platform using depth maps and wireless accelerometer_, Computer Methods and Programs in Biomedicine, 117(3), 2014 — CC BY-NC-SA 4.0, non-commercial academic use.

---

## Current Limitations & Future Work

- Single 2D camera: no depth information, sensitive to camera angle and distance; works best with a front or side view, not a ceiling camera
- Hand-tuned rules: false alarms on bending, crouching and lying down remain the main weakness
- Next steps: a small learned classifier on keypoint sequences, adaptive calibration per user, multi-person detection, alert system (notification to a relative)
- Long-term goal: deploy on Raspberry Pi 4 for real smart home scenarios with always-on monitoring

---

## References

1. Lugaresi, C. et al. (2019). _MediaPipe: A Framework for Building Perception Pipelines_. arXiv:1906.08172
2. Rougier, C. et al. (2011). _Robust Video Surveillance for Fall Detection Based on Human Shape Deformation_. IEEE TCSVT, 21(5), 611–622
3. Chen, W. et al. (2020). _Fall Detection Based on Key Points of Human-Skeleton Using OpenPose_. Symmetry, 12(5), 744

---

## Author

**Mifolo YEO** — B.Sc. Computer Systems and Software, Jesuit University of Abidjan, Côte d'Ivoire

Research interest: Privacy-preserving real-time AI for elderly monitoring on resource-constrained edge devices

_Proof-of-concept prototype — June 2026_
