"""Test hors simulation de l'évitement 2,5D (contourner ou survoler ?).
Lancer depuis ce dossier :  python3 test_25d.py
"""
import numpy as np

from planning import ObstacleGrid

rng = np.random.default_rng(0)


def mur(grid, x, y0, y1, hauteur, sommet_vu=True):
    """Un mur vertical en x, de y0 à y1, vu par la caméra (sommet compris ou non)."""
    ys = rng.uniform(y0, y1, 600)
    zs = rng.uniform(0.6, hauteur, 600)
    vu = np.full(600, hauteur + 3.0 if sommet_vu else hauteur)  # jusqu'où la caméra voyait
    for _ in range(3):
        grid.add_points(np.c_[np.full(600, x), ys], zs, vu)


def essai(titre, construire, depart=(0.0, 0.0), but=(20.0, 0.0)):
    g = ObstacleGrid(center=(10.0, 0.0), size=80.0, resolution=0.5, min_hits=3, inflation=1.5)
    g.configure_altitude(cruise=4.0, max_alt=10.0, clearance=1.5, climb_weight=3.0)
    construire(g)
    chemin = g.astar(depart, but)
    if chemin is None:
        print(f'{titre:46s} -> aucun chemin')
        return
    court = g.simplify(chemin)
    longueur = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(court, court[1:]))
    alt = g.max_required_along(sum((g.segment_points(a, b) for a, b in zip(court, court[1:])), []))
    choix = 'SURVOL' if alt > 4.05 else 'contournement'
    print(f'{titre:46s} -> {choix:13s} longueur {longueur:5.1f} m, altitude max {alt:.1f} m')


essai('Haie de 3 m, longue de 40 m', lambda g: mur(g, 10, -20, 20, 3.0))
essai('Mur de 6 m, long de 40 m', lambda g: mur(g, 10, -20, 20, 6.0))
essai('Mur de 6 m, court (4 m de large)', lambda g: mur(g, 10, -2, 2, 6.0))
essai('Immeuble de 15 m, long de 40 m', lambda g: mur(g, 10, -20, 20, 15.0))
essai('Mur de 6 m, long, SOMMET PAS VU', lambda g: mur(g, 10, -20, 20, 6.0, sommet_vu=False))
essai('Mur de 6 m, court, SOMMET PAS VU', lambda g: mur(g, 10, -2, 2, 6.0, sommet_vu=False))
