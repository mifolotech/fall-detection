"""Règles de détection de chute, partagées par fall_detection.py et evaluate.py.

V1 (baseline) : angle du torse > 60° pendant 15 images consécutives.

V2 ajoute trois idées :
  1. Vitesse : une chute est un mouvement BRUSQUE. La position couchée n'est
     comptée que si elle suit de près une descente rapide des hanches ou une
     bascule rapide du torse. Se pencher ou s'allonger lentement ne déclenche rien.
  2. Forme du corps : en plus de l'angle du torse, on regarde le rectangle qui
     entoure le squelette. Couché, il est plus large que haut, même quand le
     torse paraît vertical (corps allongé dans l'axe de la caméra).
  3. Personne perdue : si une chute est en cours et que la personne disparaît
     de l'image (souvent par le bas), les images manquantes comptent quand même.
"""
from collections import deque

import numpy as np

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24

V1_PARAMS = dict(angle_threshold=60.0, confirm_frames=15, recovery_frames=15)

# Valeurs choisies par tune.py sur les 70 vidéos du UR Fall Detection Dataset.
# Score honnête (validation croisée, vidéos testées à l'aveugle) : voir README.
V2_PARAMS = dict(
    angle_threshold=60.0,   # torse au-delà = position couchée
    angle_max=181.0,        # au-delà : tête sous les hanches (se baisser fort), pas couché
    aspect_threshold=1.0,   # largeur / hauteur du squelette au-delà = couché
    confirm_frames=15,      # images couchées consécutives pour confirmer (~0.5 s)
    window_s=1.0,           # fenêtre d'observation de la vitesse
    drop_threshold=0.5,     # descente des hanches, en hauteur de corps, dans la fenêtre
    rise_threshold=60.0,    # bascule du torse, en degrés, dans la fenêtre
    memory_s=1.5,           # délai max entre le mouvement brusque et la position couchée
    lost_max_frames=30,     # images sans personne comptées pendant une chute en cours
    lost_after_motion=True,   # disparition juste après un mouvement brusque = chute en cours
    recovery_frames=15,     # une alerte confirmée reste active jusqu'à 15 images debout de suite
)


def torso_angle(lm):
    """Angle du torse (épaules -> hanches) par rapport à la verticale, en degrés."""
    sx, sy = (lm[L_SHOULDER][0] + lm[R_SHOULDER][0]) / 2, (lm[L_SHOULDER][1] + lm[R_SHOULDER][1]) / 2
    hx, hy = (lm[L_HIP][0] + lm[R_HIP][0]) / 2, (lm[L_HIP][1] + lm[R_HIP][1]) / 2
    return abs(np.degrees(np.arctan2(hx - sx, hy - sy)))


def body_box(lm, frame_aspect, min_visibility=0.5):
    """(rapport largeur/hauteur, hauteur) du rectangle autour des points visibles, en unités d'image."""
    pts = [(p[0], p[1]) for p in lm if p[2] >= min_visibility]
    if len(pts) < 6:
        pts = [(p[0], p[1]) for p in lm]
    xs, ys = np.array(pts).T
    w = (xs.max() - xs.min()) * frame_aspect      # x et y ramenés à la même échelle
    h = ys.max() - ys.min()
    return (w / h if h > 1e-6 else 10.0), h


class FallDetector:
    """Détecteur image par image. update() renvoie l'état courant (dict)."""

    def __init__(self, version="v2", fps=30.0, frame_aspect=4 / 3, **overrides):
        self.version = version
        self.p = dict(V1_PARAMS if version == "v1" else V2_PARAMS)
        self.p.update(overrides)
        self.fps = fps
        self.frame_aspect = frame_aspect
        self.history = deque()          # (t, angle, hip_y, body_h)
        self.counter = 0
        self.lost = 0
        self.upright = 0                # images consécutives hors position couchée
        self.last_motion_t = -1e9
        self.fall_confirmed = False
        self.t = 0.0

    def update(self, lm, t=None):
        """lm : 33 points (x, y, visibility) normalisés, ou None si personne détectée."""
        self.t = t if t is not None else self.t + 1 / self.fps
        if self.version == "v1":
            return self._update_v1(lm)
        return self._update_v2(lm)

    # ─── V1 : angle seul ────────────────────────────────────────────────────
    def _update_v1(self, lm):
        angle = None
        if lm is not None:
            angle = torso_angle(lm)
            if angle > self.p["angle_threshold"]:
                self.counter += 1
                self.upright = 0
            else:
                self.counter = 0
                self._recover()
            if self.counter >= self.p["confirm_frames"]:
                self.fall_confirmed = True
        return self._state(lm, angle=angle)

    # ─── V2 : angle + forme + vitesse + personne perdue ─────────────────────
    def _update_v2(self, lm):
        p = self.p
        if lm is None:
            # Chute en cours et personne disparue : on continue à compter
            in_progress = self.counter > 0 or (
                p["lost_after_motion"] and self.t - self.last_motion_t <= p["memory_s"])
            if in_progress and self.lost < p["lost_max_frames"]:
                self.lost += 1
                self.counter += 1
                if self.counter >= p["confirm_frames"]:
                    self.fall_confirmed = True
            return self._state(None)

        self.lost = 0
        angle = torso_angle(lm)
        aspect, body_h = body_box(lm, self.frame_aspect)
        hip_y = (lm[L_HIP][1] + lm[R_HIP][1]) / 2

        # Vitesse : comparaison avec les images de la dernière fenêtre
        while self.history and self.t - self.history[0][0] > p["window_s"]:
            self.history.popleft()
        drop = rise = 0.0
        for _, a0, y0, h0 in self.history:
            if h0 > 1e-6:
                drop = max(drop, (hip_y - y0) / h0)   # y augmente vers le bas de l'image
            rise = max(rise, angle - a0)
        self.history.append((self.t, angle, hip_y, body_h))

        fast = drop >= p["drop_threshold"] or rise >= p["rise_threshold"]
        if fast:
            self.last_motion_t = self.t

        lying = (p["angle_threshold"] < angle < p["angle_max"]) or aspect > p["aspect_threshold"]
        recent_motion = self.t - self.last_motion_t <= p["memory_s"]

        if lying:
            self.upright = 0
            if self.counter > 0 or recent_motion:
                self.counter += 1
        else:
            self.counter = 0
            self._recover()
        if self.counter >= p["confirm_frames"]:
            self.fall_confirmed = True
        return self._state(lm, angle=angle, aspect=aspect, drop=drop, rise=rise, fast=fast, lying=lying)

    def _recover(self):
        """Une image hors position couchée : l'alerte s'éteint seulement après
        recovery_frames images de suite (évite qu'une image mal détectée l'annule)."""
        self.upright += 1
        if self.upright >= self.p["recovery_frames"]:
            self.fall_confirmed = False

    def _state(self, lm, **extra):
        if self.fall_confirmed:
            status = "FALL DETECTED"
        elif lm is None:
            status = "Possible fall..." if self.counter > 0 else "No person detected"
        elif self.counter > 0:
            status = "Possible fall..."
        else:
            status = "Standing"
        state = dict(status=status, counter=self.counter, confirm_frames=self.p["confirm_frames"],
                     fall=self.fall_confirmed, angle=None, aspect=None, drop=0.0, rise=0.0,
                     fast=False, lying=False)
        state.update(extra)
        return state


def run_on_landmarks(landmarks, fps, frame_aspect, version="v2", **overrides):
    """Applique le détecteur à une séquence en cache. Renvoie l'instant de la 1re alerte (s) ou None."""
    det = FallDetector(version, fps, frame_aspect, **overrides)
    for i, lm in enumerate(landmarks):
        st = det.update(None if np.isnan(lm[0, 0]) else lm, i / fps)
        if st["fall"]:
            return i / fps
    return None
