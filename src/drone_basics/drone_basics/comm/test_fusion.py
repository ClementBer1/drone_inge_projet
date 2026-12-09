"""Tests de la fusion des cartes :  python3 test_fusion.py"""

import numpy as np

from drone_basics.comm.fusion import FusedGrid, OriginEstimator, offset_in_world
from drone_basics.comm.link_model import xy_to_gps

REF = (37.41, -121.99)


def test_origine():
    # Drone dont le repère local commence 4 m au nord de la référence
    lat0, lon0 = xy_to_gps(0.0, 4.0, *REF)
    est = OriginEstimator()
    for local in [(0, 0), (0.2, 0.1), (5, 3)]:
        lat, lon = xy_to_gps(local[0], local[1], lat0, lon0)
        est.add(lat, lon, local, speed=0.1)
    est.add(*xy_to_gps(9, 9, *REF), (0, 0), speed=5.0)   # en mouvement : ignoré
    ox, oy = offset_in_world(est.origin(), REF)
    assert abs(ox) < 0.01 and abs(oy - 4.0) < 0.01


def test_fusion():
    g = FusedGrid(size_m=20, resolution=0.5)              # de -10 à +10 m
    a = np.zeros((4, 4), dtype=np.int16)
    a[0, 0] = 100                                         # obstacle au coin de la grille A
    assert g.paste_max(a, (0.0, 0.0), 0.5, (0.0, 0.0))
    b = np.full((4, 4), 50, dtype=np.int16)
    assert g.paste_max(b, (0.0, 0.0), 0.5, (1.0, 0.0))     # même carte, drone 1 m plus à l'est
    ix, iy = 20, 20                                       # case du point (0, 0)
    assert g.data[iy, ix] == 100                          # l'obstacle gagne
    assert g.data[iy, ix + 2] == 50                       # recouvrement : le maximum
    assert g.data[iy, ix + 5] == 50                       # seulement B
    assert g.data[iy, ix - 1] == -1                       # personne : inconnu
    assert not g.paste_max(a, (100.0, 0.0), 0.5, (0, 0))  # hors de la grille


def test_resolution():
    g = FusedGrid(size_m=10, resolution=0.5)
    e = np.zeros((2, 2), dtype=np.int16)                  # cases de 1 m
    g.paste_max(e, (0.0, 0.0), 1.0, (0, 0))
    assert (g.data[10:14, 10:14] == 0).all() and g.data[9, 10] == -1


def test_morceau():
    g = FusedGrid(size_m=20, resolution=0.5)
    g.data[20, 24] = 7                                    # case du point (2.25, 0.25)
    part, origin = g.crop((2.0, 0.0), 4.0)
    assert part.shape == (8, 8) and origin == (0.0, -2.0)
    assert part[4, 4] == 7
    part, origin = g.crop((9.5, 9.5), 4.0)                # au bord : coupé
    assert part.shape == (5, 5) and origin == (7.5, 7.5)
    assert g.crop((50.0, 0.0), 4.0) is None


if __name__ == '__main__':
    test_origine()
    test_fusion()
    test_resolution()
    test_morceau()
    print('Fusion des cartes : tous les tests passent')
