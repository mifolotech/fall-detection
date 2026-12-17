"""Réglage des paramètres V2 sans tricher : validation croisée à 2 plis.

  - Pli A : réglage sur les vidéos de numéro IMPAIR, test sur les PAIRES
  - Pli B : réglage sur les PAIRES, test sur les IMPAIRES

Chaque vidéo est donc testée une fois, avec des paramètres choisis sans elle.
Le score annoncé est la somme des deux tests.

    python tune.py
"""
import glob
import itertools
import os

import fall_logic
import pose_cache

GRID = dict(
    angle_max=[120.0, 150.0, 181.0],            # 181 = pas de limite haute
    aspect_threshold=[1.0, 1.2, 1.5, 99.0],     # 99 = critère de forme désactivé
    drop_threshold=[0.2, 0.3, 0.4, 0.5],
    rise_threshold=[30.0, 45.0, 60.0, 999.0],   # 999 = bascule du torse ignorée
    lost_after_motion=[False, True],
)


def video_number(path):
    return int(os.path.basename(path).split("-")[1])


def load_all(folder="videos"):
    data = []
    for p in sorted(glob.glob(os.path.join(folder, "fall-*.mp4")) + glob.glob(os.path.join(folder, "adl-*.mp4"))):
        lm, fps, aspect, _ = pose_cache.load(p)
        data.append((os.path.basename(p), os.path.basename(p).startswith("fall"), lm, fps, aspect))
    return data


def score(data, version, params):
    tp = fn = fp = tn = 0
    for _, is_fall, lm, fps, aspect in data:
        detected = fall_logic.run_on_landmarks(lm, fps, aspect, version, **params) is not None
        tp += is_fall and detected
        fn += is_fall and not detected
        fp += (not is_fall) and detected
        tn += (not is_fall) and not detected
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, precision=precision, recall=recall, specificity=spec, f1=f1)


def fmt(s):
    return (f"F1 {s['f1']:.1%} | recall {s['recall']:.1%} | precision {s['precision']:.1%} | "
            f"specificity {s['specificity']:.1%}  (TP={s['tp']} FN={s['fn']} FP={s['fp']} TN={s['tn']})")


def best_params(train):
    keys = list(GRID)
    results = []
    for values in itertools.product(*(GRID[k] for k in keys)):
        params = dict(zip(keys, values))
        s = score(train, "v2", params)
        results.append((s["f1"], s["specificity"], params))
    results.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return results[0][2]


def add(total, s):
    for k in ("tp", "fn", "fp", "tn"):
        total[k] = total.get(k, 0) + s[k]


def metrics(c):
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    return dict(c, precision=p, recall=r, specificity=c["tn"] / (c["tn"] + c["fp"]),
                f1=2 * p * r / (p + r) if p + r else 0.0)


def main():
    data = load_all()
    odd = [d for d in data if video_number(d[0]) % 2 == 1]
    even = [d for d in data if video_number(d[0]) % 2 == 0]

    # Validation croisée à 2 plis : chaque vidéo est testée exactement une fois,
    # avec des paramètres réglés sans elle.
    v1_total, v2_total = {}, {}
    for name, train, test in (("A", odd, even), ("B", even, odd)):
        params = best_params(train)
        s1, s2 = score(test, "v1", {}), score(test, "v2", params)
        add(v1_total, s1); add(v2_total, s2)
        print(f"Pli {name} : réglage sur {len(train)} vidéos, test sur {len(test)}")
        print(f"  paramètres : {params}")
        print(f"  V1 : {fmt(s1)}")
        print(f"  V2 : {fmt(s2)}\n")

    print("──────── Résultat de la validation croisée (70 vidéos, toutes testées à l'aveugle) ────────")
    print("V1 :", fmt(metrics(v1_total)))
    print("V2 :", fmt(metrics(v2_total)))

    final = best_params(data)
    print("\nParamètres finaux (réglés sur les 70 vidéos, pour le programme) :", final)


if __name__ == "__main__":
    main()
