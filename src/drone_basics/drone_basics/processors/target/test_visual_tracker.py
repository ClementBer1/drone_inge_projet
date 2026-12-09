"""Test hors simulation : un "ballon" orange qui roule sur un sol texturé, caché 1 s
derrière un poteau, puis qui réapparaît.  Lancer :  python3 test_visual_tracker.py
"""
import numpy as np
import cv2

from visual_tracker import LOST, TRACKING, ClickTracker, default_box

rng = np.random.default_rng(0)
W, H = 1280, 720
fond = rng.integers(60, 120, (H, W, 3), dtype=np.uint8)            # sol texturé (herbe)
fond = cv2.GaussianBlur(fond, (7, 7), 0)
for _ in range(300):                                               # cailloux
    cv2.circle(fond, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(2, 6)),
               tuple(int(c) for c in rng.integers(40, 200, 3)), -1)


def image(t):
    img = fond.copy()
    x, y = int(150 + 9 * t), int(400 + 80 * np.sin(t / 15))        # trajectoire du ballon
    cv2.circle(img, (x, y), 28, (0, 120, 255), -1)                  # ballon orange
    cv2.circle(img, (x - 8, y - 8), 8, (120, 200, 255), -1)          # reflet
    cv2.rectangle(img, (640, 0), (700, H), (90, 90, 90), -1)         # poteau devant
    return img, (x, y)


trk = ClickTracker()
img, (x0, y0) = image(0)
trk.select(img, default_box(x0, y0, 70))                            # le "clic" sur le ballon
erreurs, etats = [], []
for t in range(1, 120):
    img, (x, y) = image(t)
    etat, box = trk.update(img)
    etats.append(etat)
    if box is not None:
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        erreurs.append(np.hypot(cx - x, cy - y))
cache = [i + 1 for i, e in enumerate(etats) if e == LOST]
print(f'Images suivies : {etats.count(TRACKING)} / {len(etats)}')
print(f'Erreur moyenne du cadre : {np.mean(erreurs):.1f} px, max {np.max(erreurs):.1f} px')
print(f'Perdu (derrière le poteau) des images {cache[0] if cache else "-"} à '
      f'{cache[-1] if cache else "-"}, puis retrouvé : {etats[-1] == TRACKING}')
