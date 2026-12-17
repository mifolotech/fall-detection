"""Évaluation V1 / V2 sur le UR Fall Detection Dataset (caméra cam0).

Utilise exactement la logique de fall_logic.py (la même que fall_detection.py).
Les points du squelette sont mis en cache (outputs/cache/) : le premier
lancement est lent (~10 min pour 70 vidéos), les suivants prennent quelques secondes.

    python evaluate.py                 # toutes les vidéos de videos/
    python evaluate.py --videos dossier

Attention : les paramètres V2 ont été réglés sur ces mêmes vidéos, donc le
score V2 affiché ici est optimiste. Le score honnête (vidéos testées à
l'aveugle) est donné par la validation croisée : python tune.py

Résultats détaillés : outputs/evaluation.csv
"""
import argparse
import csv
import glob
import os

import fall_logic
import pose_cache


def summary(rows, key):
    tp = sum(r["fall"] and r[key] is not None for r in rows)
    fn = sum(r["fall"] and r[key] is None for r in rows)
    fp = sum((not r["fall"]) and r[key] is not None for r in rows)
    tn = sum((not r["fall"]) and r[key] is None for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return (f"F1 {f1:.1%} | recall {recall:.1%} | precision {precision:.1%} | "
            f"specificity {specificity:.1%}  (TP={tp} FN={fn} FP={fp} TN={tn})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", default="videos", help="Dossier des vidéos UR Fall (défaut : videos)")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.videos, "fall-*.mp4")) +
                   glob.glob(os.path.join(args.videos, "adl-*.mp4")))
    if not paths:
        raise SystemExit(f"Aucune vidéo fall-*.mp4 / adl-*.mp4 dans {args.videos}")

    rows, total_ms, total_frames = [], 0.0, 0
    for p in paths:
        name = os.path.basename(p)
        landmarks, fps, aspect, infer_ms = pose_cache.load(p)
        total_ms += infer_ms * len(landmarks)
        total_frames += len(landmarks)
        r = dict(video=name, fall=name.startswith("fall"),
                 v1=fall_logic.run_on_landmarks(landmarks, fps, aspect, "v1"),
                 v2=fall_logic.run_on_landmarks(landmarks, fps, aspect, "v2"))
        rows.append(r)
        fmt = lambda t: f"{t:5.2f}s" if t is not None else "  -   "
        print(f"{name:18s} {'fall' if r['fall'] else 'adl ':4s}   V1 {fmt(r['v1'])}   V2 {fmt(r['v2'])}")

    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "evaluation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "v1_detected_at_s", "v2_detected_at_s"])
        for r in rows:
            w.writerow([r["video"], "fall" if r["fall"] else "adl",
                        "" if r["v1"] is None else f"{r['v1']:.2f}",
                        "" if r["v2"] is None else f"{r['v2']:.2f}"])

    n_fall = sum(r["fall"] for r in rows)
    print(f"\nVideos : {len(rows)} ({n_fall} falls, {len(rows) - n_fall} normal activities)")
    print("V1 :", summary(rows, "v1"))
    print("V2 :", summary(rows, "v2"), " <- optimiste (réglé sur ces vidéos), voir tune.py")
    if total_frames:
        avg = total_ms / total_frames
        print(f"CPU inference : {avg:.1f} ms/frame (~{1000 / avg:.0f} FPS)")
    print("Details : outputs/evaluation.csv")


if __name__ == "__main__":
    main()
