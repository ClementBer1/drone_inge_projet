"""Test du balayage de formes quelconques, sans ROS.

Pour chaque forme et chaque mode, on calcule le parcours, on mesure la part de la
surface vue par la caméra et la distance maximale parcourue hors de la forme, puis
on enregistre un dessin dans le fichier coverage_test.png.
"""

import math
import random

from coverage import (lane_spacing, plan_coverage, rotate,
                      point_in_polygon, dist_point_segment)

SHAPES = {
    'Rectangle tourné de 30°': rotate([(0, 0), (40, 0), (40, 15), (0, 15)], math.radians(30)),
    'Quadrilatère irrégulier': [(0, 0), (35, 10), (30, 35), (-5, 25)],
    'Forme en L': [(0, 0), (40, 0), (40, 12), (14, 12), (14, 35), (0, 35)],
    'Forme en U': [(0, 0), (40, 0), (40, 30), (28, 30), (28, 10), (12, 10), (12, 30), (0, 30)],
}
MODES = {'Couverture complète': False, 'Rester dans la forme': True}

altitude = 10.0
spacing = lane_spacing(altitude, fov=math.radians(70), overlap=0.2)
print(f'Écart entre deux passages : {spacing:.1f} m (caméra de 70°, à {altitude:.0f} m)')


def coverage_rate(polygon, path2d):
    """Part des points de la forme à moins d'un demi-écart d'un passage (vus par la caméra)."""
    random.seed(0)
    xs, ys = zip(*polygon)
    samples = []
    while len(samples) < 2000:
        p = (random.uniform(min(xs), max(xs)), random.uniform(min(ys), max(ys)))
        if point_in_polygon(p, polygon):
            samples.append(p)
    legs = list(zip(path2d[1:-1], path2d[2:-1]))       # sans l'aller et le retour au départ
    seen = sum(min(dist_point_segment(p, a, b) for a, b in legs) <= spacing / 2 * 1.05
               for p in samples)
    return 100.0 * seen / len(samples)


def max_outside(polygon, path2d):
    """Plus grande distance (m) entre le parcours et la forme, quand il en sort."""
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    worst = 0.0
    for a, b in zip(path2d[1:-1], path2d[2:-1]):
        for k in range(21):
            p = (a[0] + (b[0] - a[0]) * k / 20, a[1] + (b[1] - a[1]) * k / 20)
            if not point_in_polygon(p, polygon):
                worst = max(worst, min(dist_point_segment(p, e1, e2) for e1, e2 in edges))
    return worst


results = []
for mode, stay in MODES.items():
    print(f'\n--- {mode} ---')
    for name, polygon in SHAPES.items():
        waypoints, infos = plan_coverage(polygon, altitude, spacing, stay_inside=stay)
        path2d = [(x, y) for x, y, _ in waypoints]
        rate = coverage_rate(polygon, path2d)
        out = max_outside(polygon, path2d)
        results.append((mode, name, polygon, path2d, infos, rate, out))
        print(f'{name:25s} : {infos["angle_deg"]:3.0f}°, {infos["cells"]} cellule(s), '
              f'{infos["length"]:4.0f} m, surface vue {rate:5.1f} %, '
              f'sortie max {out:.1f} m')
        if stay:
            assert out < 0.5, f'{name} : le drone sort de la forme'
            assert rate >= 90.0, f'{name} : couverture trop faible'
        else:
            assert rate >= 98.0, f'{name} : couverture insuffisante'
            assert out <= spacing / 2 + 0.5, f'{name} : le drone sort trop loin'

# ---------- Dessin : une ligne par mode ----------
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(MODES), len(SHAPES), figsize=(5 * len(SHAPES), 5 * len(MODES)))
    for ax, (mode, name, polygon, path2d, infos, rate, out) in zip(axes.flat, results):
        px, py = zip(*(polygon + polygon[:1]))
        ax.fill(px, py, color='#dbe7f3', zorder=0)
        ax.plot(px, py, color='#1d4e89', lw=1.5)
        wx, wy = zip(*path2d)
        ax.plot(wx, wy, color='#c2691c', lw=1.2, marker='o', ms=2.5)
        ax.plot(0, 0, marker='^', color='#3c8d4f', ms=10)
        ax.set_title(f'{mode} — {name}\n{infos["angle_deg"]:.0f}°, {infos["length"]:.0f} m, '
                     f'vue {rate:.0f} %, sortie max {out:.1f} m', fontsize=9)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig('coverage_test.png', dpi=100)
    print('\nDessin enregistré : coverage_test.png')
except ImportError:
    print('\n(matplotlib absent : pas de dessin)')

print('\nTest réussi.')
