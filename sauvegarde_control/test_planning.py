"""Test hors simulation : un mur entre le drone et son waypoint.
Lancer depuis ce dossier :  python3 test_planning.py
"""
import time

import numpy as np

from planning import ObstacleGrid

rng = np.random.default_rng(1)
grid = ObstacleGrid(center=(0.0, 0.0), size=80.0, resolution=0.5, min_hits=3, inflation=1.5)

# Un mur de 10 m de long en x = 10 (de y = -5 à y = 5), vu 5 fois par la caméra
mur = np.c_[np.full(400, 10.0) + rng.normal(0, 0.05, 400), rng.uniform(-5, 5, 400)]
for _ in range(5):
    grid.add_points(mur + rng.normal(0, 0.05, mur.shape))
# Du bruit isolé (une seule fois) : ne doit PAS devenir un obstacle
grid.add_points(rng.uniform(-30, 30, (30, 2)))

print(f'Cases occupées : {int(grid.occupied().sum())}, cases interdites (gonflées) : '
      f'{int(grid.blocked.sum())}')
depart, but = (0.0, 0.0), (20.0, 0.0)
print('Ligne droite libre ?', grid.segment_free(depart, but), '(attendu : False)')

t = time.time()
chemin = grid.astar(depart, but)
duree = (time.time() - t) * 1000
court = grid.simplify(chemin)
longueur = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(court, court[1:]))
print(f'A* : {len(chemin)} cases en {duree:.0f} ms -> simplifié en {len(court)} points :')
print('   ', [(round(x, 1), round(y, 1)) for x, y in court])
print(f'Longueur du détour : {longueur:.1f} m (ligne droite : 20 m)')
assert all(grid.segment_free(a, b) for a, b in zip(court, court[1:])), 'chemin en collision !'
print('Chaque segment du détour évite le mur : OK')
iy, ix = np.nonzero(grid.occupied())
x_cases = grid.origin[0] + (ix + 0.5) * grid.res
print('Obstacles hors du mur (bruit) :', int(np.sum(np.abs(x_cases - 10) > 1)), '(attendu : 0)')
