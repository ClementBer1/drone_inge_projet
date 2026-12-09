"""Tests du partage de cartes à bord :  python3 test_partage.py"""

import numpy as np

from drone_basics.control.exploration import ExplorationMap
from drone_basics.control.planning import ObstacleGrid


def test_obstacles_recus_2d():
    g = ObstacleGrid(center=(0, 0), size=20, resolution=0.5, inflation=1.0)
    tops = np.full((4, 4), -np.inf)
    tops[1, 1] = 3.0                                   # case (5.75, 5.75) en repère du drone
    assert g.set_external((5.0, 5.0), 0.5, tops)
    assert g.occupied().sum() == 1 and g.own_occupied().sum() == 0
    assert g.is_blocked(5.75, 5.75) and g.is_blocked(6.5, 5.75)   # + marge de 1 m
    assert not g.is_blocked(0.0, 0.0)
    assert not g.set_external((5.0, 5.0), 0.5, tops)   # rien de nouveau
    g.set_external((0, 0), 0.5, np.full((2, 2), -np.inf))
    assert g.ext_top is None and not g.is_blocked(5.75, 5.75)


def test_obstacles_recus_25d():
    g = ObstacleGrid(center=(0, 0), size=20, resolution=0.5, inflation=0.5)
    g.configure_altitude(cruise=4.0, max_alt=10.0, clearance=1.0)
    tops = np.full((2, 12), -np.inf)
    tops[0, 0], tops[0, 10] = 3.5, np.inf              # survolable / hauteur inconnue (5 m plus loin)
    g.set_external((0.0, 0.0), 0.5, tops)
    assert g.required_altitude(0.25, 0.25) == 4.5      # sommet 3,5 m + 1 m de marge
    assert not g.is_blocked(0.25, 0.25)                 # on passe au-dessus
    assert g.is_blocked(5.25, 0.25)                     # hauteur inconnue : infranchissable


def test_brouillard_recu():
    e = ExplorationMap((-10, -10), 40, 0.5, (-10, 10, -10, 10))
    seen = np.zeros((3, 3), dtype=bool)
    seen[0, 0] = True                                   # case de 1 m en (0, 0)-(1, 1)
    assert e.merge_seen(seen, (0.0, 0.0), 1.0) == 4    # = 4 cases de 0,5 m
    assert e.seen[20, 20] and e.seen[21, 21] and not e.seen[22, 22]
    assert e.merge_seen(seen, (0.0, 0.0), 1.0) == 0


if __name__ == '__main__':
    test_obstacles_recus_2d()
    test_obstacles_recus_25d()
    test_brouillard_recu()
    print('Partage des cartes à bord : tous les tests passent')
