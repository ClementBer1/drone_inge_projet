"""Formes de patrouille (fonctions pures) : cercle d'orbite, périmètre autour de points."""

import math

import numpy as np


def convex_hull(points):
    """Enveloppe convexe (algorithme de la « chaîne monotone »), sens trigonométrique."""
    pts = sorted(set(map(tuple, points)))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def perimeter(points, margin, ds=0.5):
    """Contour fermé qui entoure tous les points à `margin` mètres, angles arrondis.
    (Enveloppe convexe de petits cercles autour de chaque point.) Points espacés de ds."""
    circle = [(margin * math.cos(a), margin * math.sin(a))
              for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    cloud = [(x + cx, y + cy) for x, y in points for cx, cy in circle]
    return densify_loop(convex_hull(cloud), ds)


def densify_loop(poly, ds=0.5):
    """Points tous les ds mètres le long d'un polygone fermé."""
    out = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        n = max(1, int(math.dist(a, b) / ds))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    return out


def circle_points(center, radius, n=48):
    return [(center[0] + radius * math.cos(a), center[1] + radius * math.sin(a))
            for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
