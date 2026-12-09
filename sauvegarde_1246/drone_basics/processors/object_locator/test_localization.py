"""Test hors simulation : une personne à 10 m devant un mur, vue par les deux caméras.
Lancer depuis ce dossier :  python3 test_localization.py
"""
import math

import numpy as np

from localization import (ObjectMemory, box_to_slopes, estimate_position,
                          intrinsics_from_hfov, points_in_box, transform_point)

rng = np.random.default_rng(0)
# Scène en repère caméra (caméra à 2,7 m du sol) : sol, personne en (10, 2), mur à 18 m
sol = np.c_[rng.uniform(1, 19, 20000), rng.uniform(-12, 12, 20000), np.full(20000, -2.7)]
angle, haut = rng.uniform(0, 2 * math.pi, 3000), rng.uniform(-2.7, -1.0, 3000)
personne = np.c_[10 + 0.2 * np.cos(angle), 2 + 0.2 * np.sin(angle), haut]
personne = personne[personne[:, 0] < 10]                # seule la face avant est visible
mur = np.c_[np.full(20000, 18), rng.uniform(-12, 12, 20000), rng.uniform(-2.7, 3, 20000)]
nuage = np.vstack([sol, personne, mur])

# Le cadre que YOLO donnerait dans l'image couleur (1920 x 1080, hfov 1.204 rad)
intr = intrinsics_from_hfov(1920, 1080, 1.204)
fx, fy, cx, cy = intr
u = cx + fx * (-personne[:, 1] / personne[:, 0])
v = cy + fy * (-personne[:, 2] / personne[:, 0])
cadre = ((u.min() + u.max()) / 2, (v.min() + v.max()) / 2, u.max() - u.min(), v.max() - v.min())
print(f'Cadre YOLO simulé : centre ({cadre[0]:.0f}, {cadre[1]:.0f}) px, '
      f'taille {cadre[2]:.0f} x {cadre[3]:.0f} px')

pts = points_in_box(nuage, box_to_slopes(*cadre, intr))
p_cam = estimate_position(pts)
print(f'{len(pts)} points dans le cadre -> position caméra {np.round(p_cam, 2)}  '
      f'(attendu ≈ [9.85  2.  -1.85])')

# Caméra en (5, 3, 2.7) dans odom, tournée de 90° vers la gauche
q = (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4))
p_map = transform_point(p_cam, (5, 3, 2.7), q)
print(f'Position dans odom : {np.round(p_map, 2)}  (attendu ≈ [3.  12.85  0.85])')

memoire = ObjectMemory(merge_distance=1.5, min_sightings=3)
for k in range(4):
    obj, nouveau = memoire.update('person', p_map + rng.normal(0, 0.2, 3))
    print(f'Vue {k + 1} : confirmée={nouveau}, numéro={obj["id"]}, position={np.round(obj["pos"], 2)}')
print(f'Objets confirmés : {len(memoire.confirmed())} (attendu : 1)')
