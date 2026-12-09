"""Test hors simulation : trajet rapide sur la carte de la scène de test (poteaux + mur).
Lancer depuis ce dossier :  python3 test_fast_path.py   -> affiche les temps et crée trajet_rapide.png
"""
import numpy as np

from fast_path import Trajectory, plan_route
from planning import ObstacleGrid

rng = np.random.default_rng(0)
grid = ObstacleGrid(center=(0.0, 0.0), size=100.0, resolution=0.5, min_hits=1, inflation=1.5)
for cx, cy in [(10, -8), (12, 8)]:                                  # deux poteaux
    a = rng.uniform(0, 2 * np.pi, 80)
    grid.add_points(np.c_[cx + 0.3 * np.cos(a), cy + 0.3 * np.sin(a)])
grid.add_points(np.c_[np.full(200, 21.0), rng.uniform(-3, 3, 200)])  # le mur

goals = [(28, -8), (28, 8), (0, 8), (0, 0)]                         # un tour du terrain
route = plan_route(grid, (0.0, 0.0), goals)
traj = Trajectory(route, grid, v_max=8.0, a_max=4.0, a_lat=4.0, gates=goals, gate_tolerance=1.0)

pts = traj.p
collision = not all(grid.segment_free(tuple(a), tuple(b)) for a, b in zip(pts, pts[1:]))
# Comparaison : la mission "waypoints" actuelle (s'arrête à chaque point, ~3 m/s en croisière)
legs = np.linalg.norm(np.diff(np.array(route), axis=0), axis=1)
t_naif = sum(l / 3.0 + 2 * 3.0 / 4.0 for l in legs)      # croisière + accélération/freinage
print(f'Trajet : {traj.length:.0f} m, {len(route)} points de passage après A*')
print(f'Temps du trajet rapide : {traj.duration:.1f} s '
      f'(vitesse moyenne {traj.length / traj.duration:.1f} m/s, max {traj.speed.max():.1f} m/s)')
print(f'Temps en s\'arrêtant à chaque point à 3 m/s : environ {t_naif:.0f} s')
print('Collision avec un obstacle :', collision, '(attendu : False)')
ecarts = [np.min(np.linalg.norm(pts - np.array(g), axis=1)) for g in goals]
print('Écart à chaque étape :', [f'{e:.2f} m' for e in ecarts], '(attendu : 1 m au plus, environ)')
p, v, a = traj.sample(traj.duration / 2)
print(f'À mi-parcours : position {np.round(p, 1)}, vitesse {np.linalg.norm(v):.1f} m/s')

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    occ = grid.occupied()
    blocked = grid.blocked & ~occ
    ext = (grid.origin[0], grid.origin[0] + grid.n * grid.res, grid.origin[1], grid.origin[1] + grid.n * grid.res)
    ax.imshow(np.where(occ, 2, np.where(blocked, 1, 0)), origin='lower', extent=ext,
              cmap=matplotlib.colors.ListedColormap([(1, 1, 1, 0), (.6, .6, .6, .45), (.1, .1, .1, 1)]))
    r = np.array(route)
    ax.plot(r[:, 0], r[:, 1], ':', color='gray', label='chemin A* simplifié')
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=traj.speed, cmap='turbo', s=6, label='trajectoire')
    fig.colorbar(sc, ax=ax, label='vitesse (m/s)')
    ax.plot(*np.array(goals).T, 'k*', ms=14, label='étapes')
    ax.set_aspect('equal'); ax.set_xlim(-6, 34); ax.set_ylim(-14, 14); ax.legend(loc='lower left')
    ax.set_title(f'Trajet rapide : {traj.length:.0f} m en {traj.duration:.1f} s')
    fig.savefig('trajet_rapide.png', dpi=110, bbox_inches='tight')
    print('Image : trajet_rapide.png')
except ImportError:
    pass
