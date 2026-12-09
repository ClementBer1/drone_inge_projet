"""Test sans ROS : mémoire 3D de la cible et recherche ciblée quand elle est perdue.

    cd ~/drone_inge_projet/src/drone_basics
    python3 drone_basics/processors/target/test_cible_memoire.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
from drone_basics.processors.target.target_memory import (  # noqa: E402
    TargetMemory, project, search_window)
from drone_basics.processors.target.visual_tracker import (  # noqa: E402
    LOST, SKIP, TRACKING, ClickTracker)

INTR = (900.0, 900.0, 640.0, 360.0)
ok_total = True


def check(cond, text):
    global ok_total
    print(('  OK   ' if cond else '  ÉCHEC ') + text)
    ok_total &= bool(cond)


print('1. Mémoire 3D (médiane, valeurs aberrantes, cible qui bouge)')
m = TargetMemory(window=10, outlier=3.0, persist=5)
for i in range(6):
    m.add((10.0 + 0.05 * i, 5.0, 0.0), i)
check(abs(m.position()[0] - 10.12) < 0.1, f'position médiane {m.position()}')
check(not m.add((25.0, 5.0, 0.0), 7), 'mesure isolée à 15 m de la médiane ignorée')
check(abs(m.position()[0] - 10.12) < 0.1, 'position inchangée après la mesure aberrante')
for i in range(5):
    m.add((20.0, 8.0, 0.0), 8 + i)
check(abs(m.position()[0] - 20.0) < 0.01, f'écart persistant = la cible a bougé -> {m.position()}')

print('2. Projection et fenêtre de recherche')
u, v, d = project((10.0, 0.0, 0.0), INTR)
check(abs(u - 640) < 1e-6 and abs(v - 360) < 1e-6 and d == 10.0, 'point droit devant = centre')
u, v, _ = project((10.0, 1.0, 0.0), INTR)
check(u < 640, 'point à gauche (y > 0) -> u plus petit')
check(project((-5.0, 0.0, 0.0), INTR) is None, 'point derrière la caméra -> None')
check(search_window((-5.0, 0, 0), INTR, 1280, 720, 80, 10.0, 0) == SKIP, 'derrière -> pas de recherche')
check(search_window((5.0, 20.0, 0), INTR, 1280, 720, 80, 10.0, 0) == SKIP, 'hors champ -> pas de recherche')
s = search_window((20.0, 0, 0), INTR, 1280, 720, 80, 10.0, 0)
check(s != SKIP and abs(s[3] - 0.5) < 1e-6, f'deux fois plus loin -> modèle à l\'échelle 0,5 ({s})')
s2 = search_window((20.0, 0, 0), INTR, 1280, 720, 80, 10.0, 3.0)
check(s2[2] > s[2], 'le rayon grandit avec la durée de perte')

print('3. Suivi visuel : la cible perdue est retrouvée près de sa position, pas ailleurs')
rng = np.random.default_rng(0)
bg = rng.integers(60, 100, (720, 1280, 3), dtype=np.uint8)
patch = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
def scene(*positions):
    img = bg.copy()
    for x, y in positions:
        img[y:y + 80, x:x + 80] = patch
    return img
t = ClickTracker(scale=0.5, redetect_threshold=0.65, redetect_every=1)
t.select(scene((300, 300)), (300, 300, 80, 80))
check(t.state == TRACKING, 'cible désignée')
t.state = LOST                              # simule une perte (cible cachée)
st, box = t.update(scene((1000, 300)), search=(340, 340, 120, 1.0))
check(st == LOST, 'objet identique loin de la position attendue : ignoré')
check(t.search_box is not None and t.search_box[0] < 600, f'fenêtre de recherche {t.search_box}')
st, box = t.update(scene((330, 310)), search=SKIP)
check(st == LOST and box is None, 'hors champ : aucune recherche')
st, box = t.update(scene((1000, 300), (330, 310)), search=(340, 340, 120, 1.0))
check(st == TRACKING and abs(box[0] - 330) <= 4 and abs(box[1] - 310) <= 4,
      f'retrouvée au bon endroit malgré le sosie : {box}')
t.state = LOST
st, box = t.update(scene((1000, 300)), search=None)
check(st == TRACKING and abs(box[0] - 1000) <= 4, 'sans position 3D : recherche dans toute l\'image (ancien comportement)')
t2 = ClickTracker(scale=0.5, redetect_threshold=0.6, redetect_every=1)
t2.select(scene((300, 300)), (300, 300, 80, 80))
t2.state = LOST
small_patch = cv2.resize(patch, (40, 40), interpolation=cv2.INTER_AREA)
img = bg.copy()
img[400:440, 600:640] = small_patch
st, box = t2.update(img, search=(620, 420, 120, 0.5))
check(st == TRACKING and abs(box[0] - 600) <= 6, f'cible deux fois plus loin retrouvée (modèle réduit) : {box}')

print('\nTOUS LES TESTS RÉUSSIS' if ok_total else '\nDES TESTS ONT ÉCHOUÉ')
sys.exit(0 if ok_total else 1)
