"""Extraction et mise en cache des points du squelette (MediaPipe) pour chaque vidéo.

L'estimation de pose est l'étape lente (~35 ms/image). On la fait une seule fois
par vidéo et on enregistre le résultat dans outputs/cache/<video>.npz ; les
règles de détection peuvent ensuite être évaluées en quelques secondes.
"""
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "pose_landmarker_lite.task"
WIDTH = 960                 # même redimensionnement que fall_detection.py
CACHE_DIR = os.path.join("outputs", "cache")


def prepare_frame(frame, src_w, crop):
    """Découpe (moitié RGB des vidéos UR Fall) puis redimensionne comme fall_detection.py."""
    if crop == "right":
        frame = frame[:, src_w // 2:]
    elif crop == "left":
        frame = frame[:, :src_w // 2]
    h, w = frame.shape[:2]
    return cv2.resize(frame, (WIDTH, int(round(h * WIDTH / w))), interpolation=cv2.INTER_CUBIC)


def auto_crop(src_w, src_h):
    # Les vidéos UR Fall font 640x240 : profondeur (gauche) | couleur (droite)
    return "right" if src_h and src_w / src_h >= 2.5 else "none"


def extract(path):
    """Retourne (landmarks [n,33,3] avec NaN si personne absente, fps, ratio largeur/hauteur, ms/image)."""
    detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO))
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    crop = auto_crop(src_w, src_h)

    frames, n, infer_s, aspect = [], 0, 0.0, 4 / 3
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = prepare_frame(frame, src_w, crop)
        aspect = frame.shape[1] / frame.shape[0]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()
        result = detector.detect_for_video(image, int(n * 1000 / fps))
        infer_s += time.perf_counter() - t0
        if result.pose_landmarks:
            frames.append([[lm.x, lm.y, lm.visibility] for lm in result.pose_landmarks[0]])
        else:
            frames.append(np.full((33, 3), np.nan).tolist())
        n += 1
    cap.release()
    detector.close()
    return np.array(frames, dtype=np.float32), fps, aspect, (infer_s / n * 1000 if n else 0.0)


def load(path):
    """Charge les points depuis le cache, en les calculant au besoin."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, os.path.splitext(os.path.basename(path))[0] + ".npz")
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        d = np.load(cache)
        return d["landmarks"], float(d["fps"]), float(d["aspect"]), float(d["infer_ms"])
    landmarks, fps, aspect, infer_ms = extract(path)
    np.savez_compressed(cache, landmarks=landmarks, fps=fps, aspect=aspect, infer_ms=infer_ms)
    return landmarks, fps, aspect, infer_ms
