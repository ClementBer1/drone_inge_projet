"""Test de l'exploration SANS ROS : un drone virtuel explore une zone avec 4 bâtiments.

    cd ~/drone_inge_projet/src/drone_basics/drone_basics/control
    python3 test_exploration.py

Le drone virtuel « voit » avec un champ de 70° et 10 m de portée, va de frontière en
frontière (A* autour des obstacles), fait un tour d'horizon à chaque arrêt.
Résultat attendu : couverture > 90 %, et une image test_exploration.png.
"""

import math
import os

import numpy as np

try:
    from drone_basics.control.exploration import ExplorationMap
    from drone_basics.control.planning import ObstacleGrid
except ImportError:                       # lancé depuis le dossier control/
    from exploration import ExplorationMap
    from planning import ObstacleGrid

WORLD = [(5, 7, -10, 10), (-15, -5, 5, 15), (12, 22, -18, -12), (-20, -18, -15, 0)]


def solid(x, y):
    return any(a <= x <= b and c <= y <= d for a, b, c, d in WORLD)


def sense(grid, x, y, yaw, hfov=math.radians(70), rng=12.0):
    """Capteur de profondeur simulé : le premier point de mur sur chaque rayon."""
    pts = []
    for a in np.linspace(yaw - hfov / 2, yaw + hfov / 2, 40):
        for r in np.arange(0.5, rng, 0.25):
            px, py = x + r * math.cos(a), y + r * math.sin(a)
            if solid(px, py):
                pts.append((px, py))
                break
    if pts:
        grid.add_points(np.array(pts))


def main():
    grid = ObstacleGrid(center=(0, 0), size=80, resolution=0.5, min_hits=1, inflation=1.5)
    emap = ExplorationMap(grid.origin, grid.n, grid.res, (-25, 25, -20, 20))
    pos, yaw, dist, track = (0.0, 0.0), 0.0, 0.0, [(0.0, 0.0)]
    for step in range(60):
        for k in range(8):                                  # tour d'horizon
            a = yaw + k * math.pi / 4
            sense(grid, *pos, a)
            emap.mark_view(*pos, a, grid.occupied())
        best = emap.best_goal(pos, grid.blocked)
        if best is None:
            break
        goal = best[:2]
        if grid.is_blocked(*pos):                           # mur découvert tout près :
            pos = grid.nearest_free(*pos) or pos            # on s'en écarte d'abord
        path = grid.astar(pos, goal)
        if path is None:
            emap.blacklist.append(goal)
            continue
        for a, b in zip(path, path[1:]):                    # en vol : regarde devant
            yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            sense(grid, *b, yaw)
            emap.mark_view(*b, yaw, grid.occupied())
            dist += math.dist(a, b)
            track.append(b)
            if grid.is_blocked(*b) and solid(*b):
                print('ERREUR : collision en', b)
        pos = goal
        print(f'Frontière {step + 1:2d} : ({goal[0]:5.1f}, {goal[1]:5.1f})  '
              f'{best[2]:4.0f} m² à voir  -> zone vue à {100 * emap.coverage():3.0f} %')
    print(f'\nCouverture finale : {100 * emap.coverage():.0f} % (attendu : > 90 %), '
          f'{dist:.0f} m parcourus')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 7))
    ext = (grid.origin[0], grid.origin[0] + grid.n * grid.res,
           grid.origin[1], grid.origin[1] + grid.n * grid.res)
    ax.imshow(np.where(emap.zone, np.where(emap.seen, 1.0, 0.3), 0.0), origin='lower',
              extent=ext, cmap='Greens', vmin=0, vmax=1.5)
    occ = grid.occupied()
    ax.imshow(np.ma.masked_where(~occ, occ), origin='lower', extent=ext, cmap='gray_r')
    for a, b, c, d in WORLD:
        ax.add_patch(plt.Rectangle((a, c), b - a, d - c, fill=False, ec='red'))
    t = np.array(track)
    ax.plot(t[:, 0], t[:, 1], '-', color='orange', label='trajet du drone')
    ax.set_title('Exploration : vert foncé = vu, rouge = bâtiments réels')
    ax.legend(loc='upper right')
    name = os.path.abspath('test_exploration.png')
    fig.savefig(name, dpi=90)
    print(f'Image : {name}')


if __name__ == '__main__':
    main()
