"""Évitement d'obstacles : carte 2D des obstacles + recherche de chemin A*.

Fonctions pures (sans ROS) pour pouvoir les tester hors simulation.
Tout est dans le repère odom (x Est, y Nord), en mètres.

Idée :
  1. les points de profondeur à la hauteur de vol tombent dans une grille 2D ;
  2. une case touchée plusieurs fois devient un obstacle (le bruit isolé est ignoré) ;
  3. on "gonfle" les obstacles de la taille du drone + une marge de sécurité ;
  4. si la ligne droite vers le prochain waypoint traverse un obstacle,
     A* calcule un détour, qu'on simplifie en quelques points.
"""
import heapq
import math

import numpy as np


def transform_points(xyz, translation, q_xyzw):
    """Applique une transformation TF (translation + quaternion x, y, z, w) à N points (N, 3)."""
    x, y, z, w = q_xyzw
    u = np.array([x, y, z])
    t = 2.0 * np.cross(u, xyz)
    return xyz + w * t + np.cross(u, t) + np.asarray(translation, dtype=float)


class ObstacleGrid:
    """Grille 2D d'obstacles centrée sur un point, en repère odom."""

    def __init__(self, center, size=160.0, resolution=0.5, min_hits=3, inflation=1.5):
        self.res = resolution
        self.n = int(round(size / resolution))
        self.origin = (center[0] - size / 2.0, center[1] - size / 2.0)   # coin bas gauche
        self.hits = np.zeros((self.n, self.n), dtype=np.int32)          # indices [iy, ix]
        self.min_hits = min_hits
        self.inflation = inflation
        self.blocked = np.zeros((self.n, self.n), dtype=bool)
        self.changed = False

    # ---------- Conversions mètres <-> cases ----------
    def to_cell(self, x, y):
        return int((x - self.origin[0]) / self.res), int((y - self.origin[1]) / self.res)

    def to_xy(self, ix, iy):
        return (self.origin[0] + (ix + 0.5) * self.res, self.origin[1] + (iy + 0.5) * self.res)

    def inside(self, ix, iy):
        return 0 <= ix < self.n and 0 <= iy < self.n

    # ---------- Construction de la carte ----------
    def add_points(self, xy):
        """Ajoute des points d'obstacle (tableau (N, 2)). Un point compte une fois par case et par appel."""
        if len(xy) == 0:
            return
        ix = ((xy[:, 0] - self.origin[0]) / self.res).astype(int)
        iy = ((xy[:, 1] - self.origin[1]) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        cells = np.unique(iy[ok] * self.n + ix[ok])
        before = self.hits.ravel()[cells] >= self.min_hits
        self.hits.ravel()[cells] += 1
        after = self.hits.ravel()[cells] >= self.min_hits
        if np.any(after & ~before):          # de nouvelles cases deviennent des obstacles
            self.update_blocked()
            self.changed = True

    def occupied(self):
        return self.hits >= self.min_hits

    def update_blocked(self):
        """Gonfle les obstacles d'un disque de rayon `inflation`."""
        occ = self.occupied()
        r = int(math.ceil(self.inflation / self.res))
        blocked = np.zeros_like(occ)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                shifted = np.roll(np.roll(occ, dy, axis=0), dx, axis=1)
                # np.roll fait le tour de la grille : on efface les bords qui ont "bouclé"
                if dy > 0: shifted[:dy, :] = False
                if dy < 0: shifted[dy:, :] = False
                if dx > 0: shifted[:, :dx] = False
                if dx < 0: shifted[:, dx:] = False
                blocked |= shifted
        self.blocked = blocked

    # ---------- Questions sur la carte ----------
    def is_blocked(self, x, y):
        ix, iy = self.to_cell(x, y)
        return (not self.inside(ix, iy)) or bool(self.blocked[iy, ix])

    def segment_free(self, a, b):
        """La ligne droite de a à b (x, y) évite-t-elle tous les obstacles gonflés ?"""
        d = math.dist(a, b)
        steps = max(2, int(d / (self.res / 2.0)) + 1)
        for k in range(steps + 1):
            s = k / steps
            if self.is_blocked(a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])):
                return False
        return True

    def nearest_free(self, x, y, max_radius=10.0):
        """Case libre la plus proche (utile si le drone est déjà trop près d'un obstacle)."""
        ix0, iy0 = self.to_cell(x, y)
        for r in range(0, int(max_radius / self.res) + 1):
            best = None
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    ix, iy = ix0 + dx, iy0 + dy
                    if self.inside(ix, iy) and not self.blocked[iy, ix]:
                        d = dx * dx + dy * dy
                        if best is None or d < best[0]:
                            best = (d, ix, iy)
            if best:
                return self.to_xy(best[1], best[2])
        return None

    # ---------- Recherche de chemin ----------
    def astar(self, start, goal, max_expansions=200000):
        """Plus court chemin (liste de points x, y) de start à goal en évitant les obstacles.
        Retourne None si aucun chemin n'existe."""
        s, g = self.to_cell(*start), self.to_cell(*goal)
        if not (self.inside(*s) and self.inside(*g)) or self.blocked[g[1], g[0]]:
            return None
        if self.blocked[s[1], s[0]]:
            return None

        def h(c):                                   # distance "octile" : sans obstacle
            dx, dy = abs(c[0] - g[0]), abs(c[1] - g[1])
            return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)

        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
                 (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
        open_heap = [(h(s), 0.0, s)]
        came_from = {s: None}
        cost = {s: 0.0}
        expansions = 0
        while open_heap:
            _, c_cost, c = heapq.heappop(open_heap)
            if c == g:
                path = []
                while c is not None:
                    path.append(self.to_xy(*c))
                    c = came_from[c]
                path.reverse()
                path[0], path[-1] = tuple(start), tuple(goal)
                return path
            if c_cost > cost[c]:
                continue                            # entrée périmée dans la file
            expansions += 1
            if expansions > max_expansions:
                return None
            for dx, dy, step in moves:
                n = (c[0] + dx, c[1] + dy)
                if not self.inside(*n) or self.blocked[n[1], n[0]]:
                    continue
                new_cost = c_cost + step
                if new_cost < cost.get(n, math.inf):
                    cost[n] = new_cost
                    came_from[n] = c
                    heapq.heappush(open_heap, (new_cost + h(n), new_cost, n))
        return None

    def simplify(self, path):
        """Garde seulement les points nécessaires : on saute tant que la ligne droite est libre."""
        if not path:
            return path
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.segment_free(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        return out
