import argparse
import csv
import os
import time
import urllib.request
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ─── Arguments ──────────────────────────────────────────────────────────────
# Sans argument : webcam en direct (comportement d'origine).
# Avec --video : analyse d'un fichier vidéo (ex. UR Fall Detection Dataset).
parser = argparse.ArgumentParser(description="Détection de chute en temps réel (webcam ou vidéo).")
parser.add_argument("--video", help="Chemin d'un fichier vidéo à analyser (par défaut : webcam).")
parser.add_argument("--camera", type=int, default=0, help="Index de la webcam (défaut : 0).")
parser.add_argument("--output", help="Enregistre la vidéo annotée dans ce fichier .mp4. "
                                     "Par défaut, avec --video : outputs/<nom>_result.mp4")
parser.add_argument("--crop", choices=["auto", "none", "left", "right"], default="auto",
                    help="Garde une moitié de l'image. 'auto' garde la moitié droite (RGB) "
                         "des vidéos UR Fall, qui juxtaposent profondeur | couleur.")
parser.add_argument("--width", type=int, default=960,
                    help="Largeur de l'affichage et de la vidéo de sortie (défaut : 960).")
parser.add_argument("--credit", help="Texte de crédit affiché en bas de la vidéo.")
parser.add_argument("--no-display", action="store_true", help="N'ouvre pas de fenêtre (traitement seul).")
args = parser.parse_args()

# ─── Téléchargement du modèle ───────────────────────────────────────────────
MODEL_PATH = "pose_landmarker_lite.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

if not os.path.exists(MODEL_PATH):
    print("Téléchargement du modèle MediaPipe...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Modèle téléchargé.")

# ─── Initialisation du détecteur ────────────────────────────────────────────
# Mode VIDEO : MediaPipe suit la personne d'une image à l'autre (plus stable
# que le mode IMAGE, qui traite chaque image indépendamment).
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO
)
detector = vision.PoseLandmarker.create_from_options(options)

# ─── Initialisation du log CSV ──────────────────────────────────────────────
LOG_FILE = "fall_log.csv"
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "event"])

def log_fall(source):
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), f"FALL DETECTED ({source})"])

# ─── Calcul de l'angle du torse ─────────────────────────────────────────────
def compute_torso_angle(landmarks):
    # Milieu des épaules
    shoulder_x = (landmarks[11].x + landmarks[12].x) / 2
    shoulder_y = (landmarks[11].y + landmarks[12].y) / 2
    # Milieu des hanches
    hip_x = (landmarks[23].x + landmarks[24].x) / 2
    hip_y = (landmarks[23].y + landmarks[24].y) / 2

    # Vecteur torse
    dx = hip_x - shoulder_x
    dy = hip_y - shoulder_y

    # Angle par rapport à la verticale (en degrés)
    angle = abs(np.degrees(np.arctan2(dx, dy)))
    return angle

# ─── Dessin ─────────────────────────────────────────────────────────────────
POSE_CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]

def draw_skeleton(frame, landmarks, color):
    h, w, _ = frame.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in POSE_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, (255, 255, 0), -1, cv2.LINE_AA)
    # Axe du torse (épaules -> hanches), celui qui sert au calcul de l'angle
    s = ((pts[11][0] + pts[12][0]) // 2, (pts[11][1] + pts[12][1]) // 2)
    hp = ((pts[23][0] + pts[24][0]) // 2, (pts[23][1] + pts[24][1]) // 2)
    cv2.line(frame, s, hp, (0, 255, 255), 4, cv2.LINE_AA)

def draw_panel(frame, status, color, angle, counter, t_seconds, credit):
    h, w, _ = frame.shape
    # Fond semi-transparent pour la lisibilité
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 150), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, status, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)

    angle_txt = f"{angle:.1f} deg" if angle is not None else "--"
    cv2.putText(frame, f"Torso angle: {angle_txt}  (threshold {FALL_THRESHOLD_ANGLE} deg)",
                (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Fall frames: {counter}/{CONFIRMATION_FRAMES}",
                (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # Barre de confirmation (se remplit avant de déclencher l'alerte)
    x0, y0, bw, bh = 280, 110, 250, 20
    ratio = min(counter / CONFIRMATION_FRAMES, 1.0)
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), (255, 255, 255), 1)
    cv2.rectangle(frame, (x0, y0), (x0 + int(bw * ratio), y0 + bh), color, -1)

    if t_seconds is not None:
        cv2.putText(frame, f"t = {t_seconds:5.2f} s", (w - 170, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "CPU-only | on-device", (w - 260, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    # Cadre rouge autour de l'image quand une chute est confirmée
    if status.startswith("FALL"):
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 10)

    if credit:
        cv2.putText(frame, credit, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

# ─── Variables de détection ─────────────────────────────────────────────────
FALL_THRESHOLD_ANGLE = 60      # degrés — au-delà = chute possible
CONFIRMATION_FRAMES  = 15      # frames consécutives pour confirmer
fall_counter         = 0
fall_logged          = False

# ─── Source vidéo ───────────────────────────────────────────────────────────
if args.video:
    if not os.path.exists(args.video):
        raise SystemExit(f"Vidéo introuvable : {args.video}")
    cap = cv2.VideoCapture(args.video)
    source_name = os.path.basename(args.video)
else:
    cap = cv2.VideoCapture(args.camera)
    source_name = f"webcam {args.camera}"

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

crop = args.crop
if crop == "auto":
    # Les vidéos UR Fall font 640x240 : profondeur (gauche) | couleur (droite)
    crop = "right" if args.video and src_h and src_w / src_h >= 2.5 else "none"

out_w = args.width
crop_w = src_w // 2 if crop in ("left", "right") else src_w
out_h = int(round(src_h * out_w / crop_w)) if crop_w else 480

output_path = args.output
if output_path is None and args.video:
    os.makedirs("outputs", exist_ok=True)
    output_path = os.path.join("outputs", os.path.splitext(source_name)[0] + "_result.mp4")

writer = None
if output_path:
    # H.264 (avc1) : lisible partout et accepté par LinkedIn ; repli sur mp4v sinon
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*codec), fps, (out_w, out_h))
        if writer.isOpened():
            break
    else:
        raise SystemExit(f"Impossible de créer la vidéo de sortie : {output_path}")

print(f"Source : {source_name} ({src_w}x{src_h} @ {fps:.0f} fps, crop={crop})")
print("Démarrage... Appuie sur Q pour quitter.")

frame_index = 0
start_time = time.monotonic()
last_ts_ms = -1

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if crop == "right":
        frame = frame[:, src_w // 2:]
    elif crop == "left":
        frame = frame[:, :src_w // 2]
    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    # Horodatage : temps de la vidéo pour un fichier, temps réel pour la webcam
    if args.video:
        ts_ms = int(frame_index * 1000 / fps)
        t_seconds = frame_index / fps
    else:
        ts_ms = int((time.monotonic() - start_time) * 1000)
        t_seconds = None
    ts_ms = max(ts_ms, last_ts_ms + 1)   # MediaPipe exige des horodatages croissants
    last_ts_ms = ts_ms
    frame_index += 1

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result    = detector.detect_for_video(mp_image, ts_ms)

    angle = None

    if result.pose_landmarks:
        landmarks = result.pose_landmarks[0]

        # Calcul de l'angle du torse
        angle = compute_torso_angle(landmarks)

        if angle > FALL_THRESHOLD_ANGLE:
            fall_counter += 1
        else:
            fall_counter = 0
            fall_logged  = False

        # Confirmation après N frames consécutives
        if fall_counter >= CONFIRMATION_FRAMES:
            status = "FALL DETECTED"
            color  = (0, 0, 255)
            if not fall_logged:
                where = f"{source_name} @ {t_seconds:.2f}s" if t_seconds is not None else source_name
                log_fall(where)
                print(f"Chute détectée : {where}")
                fall_logged = True
        elif fall_counter > 0:
            status = "Possible fall..."
            color  = (0, 165, 255)
        else:
            status = "Standing"
            color  = (0, 255, 0)

        draw_skeleton(frame, landmarks, color)
    elif fall_logged:
        # Personne au sol partiellement hors champ : on garde l'alerte active
        status = "FALL DETECTED"
        color  = (0, 0, 255)
    else:
        status = "No person detected"
        color  = (128, 128, 128)

    # ─── Affichage ──────────────────────────────────────────────────────────
    draw_panel(frame, status, color, angle, fall_counter, t_seconds, args.credit)

    if writer is not None:
        writer.write(frame)

    if not args.no_display:
        cv2.imshow("Fall Detection - Mifolo YEO", frame)
        # Pour un fichier, on respecte à peu près la vitesse réelle de la vidéo
        delay = max(1, int(1000 / fps)) if args.video else 1
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

cap.release()
if writer is not None:
    writer.release()
    print(f"Vidéo annotée enregistrée : {output_path}")
cv2.destroyAllWindows()
print(f"Session terminée. Log sauvegardé dans {LOG_FILE}")
