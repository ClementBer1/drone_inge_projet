"""Évitement d'obstacles : carte « 2,5D » des obstacles + recherche de chemin A*.

Fonctions pures (sans ROS) pour pouvoir les tester hors simulation.
Tout est dans le repère odom (x Est, y Nord, z Haut), en mètres.

Idée :
  1. chaque point de profondeur assez haut au-dessus du sol tombe dans une case de 50 cm ;
     la case retient combien de fois elle a été touchée, et la HAUTEUR du point le plus haut ;
  2. une case touchée plusieurs fois devient un obstacle (le bruit isolé est ignoré) ;
  3. MODE 2D (max_altitude non réglée) : on "gonfle" les obstacles de la taille du drone +
     une marge, et on ne peut que les contourner ;
  4. MODE 2,5D (configure_altitude) : chaque case reçoit une "altitude requise" =
     sommet de l'obstacle + marge verticale (gonflée elle aussi autour de l'obstacle).
     - au-dessus de l'altitude max autorisée : infranchissable, on contourne ;
     - sinon : on peut passer PAR-DESSUS, mais monter coûte (climb_weight) : A* choisit
       entre contourner (plus long) et survoler (plus de montée).
  5. SOMMET INCONNU : la caméra ne voit qu'à ±29° en vertical. Si le haut d'un obstacle
     sort du champ, on ne connaît pas sa hauteur : on le considère infranchissable,
     jusqu'à ce qu'on le voie de plus loin, sommet compris.
"""
import heapq
import math

import numpy as np

try:                                   # pour savoir vite si un but est enfermé (facultatif)
    from scipy.ndimage import label
except ImportError:
    label = None


def transform_points(xyz, translation, q_xyzw):
    """Applique une transformation TF (translation + quaternion x, y, z, w) à N points (N, 3)."""
    x, y, z, w = q_xyzw
    u = np.array([x, y, z])
    t = 2.0 * np.cross(u, xyz)
    return xyz + w * t + np.cross(u, t) + np.asarray(translation, dtype=float)


def disc_offsets(radius_cells):
    return [(dx, dy) for dy in range(-radius_cells, radius_cells + 1)
            for dx in range(-radius_cells, radius_cells + 1)
            if dx * dx + dy * dy <= radius_cells * radius_cells]


def shift(a, dx, dy, fill):
    """Décale un tableau 2D de (dx, dy) cases, sans "faire le tour" des bords."""
    out = np.full_like(a, fill)
    h, w = a.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


class ObstacleGrid:
    """Grille d'obstacles centrée sur un point, en repère odom, avec la hauteur des obstacles."""

    def __init__(self, center, size=160.0, resolution=0.5, min_hits=3, inflation=1.5):
        self.res = resolution
        self.n = int(round(size / resolution))
        self.origin = (center[0] - size / 2.0, center[1] - size / 2.0)   # coin bas gauche
        self.hits = np.zeros((self.n, self.n), dtype=np.int32)          # indices [iy, ix]
        self.top = np.full((self.n, self.n), -np.inf, dtype=np.float32)  # sommet vu (m)
        self.seen_above = np.full((self.n, self.n), -np.inf, dtype=np.float32)  # vu jusqu'à (m)
        self.min_hits = min_hits
        self.inflation = inflation
        self.blocked = np.zeros((self.n, self.n), dtype=bool)
        self.req = None              # altitude requise par case (mode 2,5D)
        self.req_raw = None          # la même, sans le plancher de l'altitude de croisière
        self.cruise = None           # altitude de croisière
        self.max_alt = None          # altitude max autorisée (None = mode 2D)
        self.clearance = 1.5         # marge verticale au-dessus des obstacles
        self.climb_weight = 3.0      # 1 m de montée "coûte" autant que 3 m de détour
        self.changed = False
        self.keep_out = None         # zones interdites ajoutées par une mission (cercles)
        self.base_blocked = self.blocked
        self.version = 0             # augmente à chaque changement de la carte
        # Obstacles reçus de la base (vus par les autres drones) : sommet (m) par case,
        # -inf = rien, +inf = hauteur inconnue. Gardés à part : jamais renvoyés ni enregistrés.
        self.ext_top = None

    # ---------- Réglage du mode 2,5D ----------
    def configure_altitude(self, cruise, max_alt, clearance=1.5, climb_weight=3.0):
        """Active le survol : vol normal à `cruise`, jamais plus haut que `max_alt`."""
        self.cruise, self.max_alt = float(cruise), float(max_alt)
        self.clearance, self.climb_weight = float(clearance), float(climb_weight)
        self.update_blocked()

    @property
    def three_d(self):
        return self.max_alt is not None and self.max_alt > (self.cruise or 0.0)

    # ---------- Conversions mètres <-> cases ----------
    def to_cell(self, x, y):
        return int((x - self.origin[0]) / self.res), int((y - self.origin[1]) / self.res)

    def to_xy(self, ix, iy):
        return (self.origin[0] + (ix + 0.5) * self.res, self.origin[1] + (iy + 0.5) * self.res)

    def inside(self, ix, iy):
        return 0 <= ix < self.n and 0 <= iy < self.n

    # ---------- Construction de la carte ----------
    def add_points(self, xy, z=None, visible_top=None):
        """Ajoute des points d'obstacle.
        xy : (N, 2) ; z : hauteurs (N,) ; visible_top : jusqu'où la caméra voyait au-dessus de
        chaque point (N,). Sans z, la hauteur est inconnue (obstacle infranchissable)."""
        if len(xy) == 0:
            return
        ix = ((xy[:, 0] - self.origin[0]) / self.res).astype(int)
        iy = ((xy[:, 1] - self.origin[1]) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        flat = iy[ok] * self.n + ix[ok]
        cells = np.unique(flat)
        before = self.hits.ravel()[cells] >= self.min_hits
        self.hits.ravel()[cells] += 1                  # une fois par case et par appel
        changed = bool(np.any((self.hits.ravel()[cells] >= self.min_hits) & ~before))
        top, seen = self.top.ravel(), self.seen_above.ravel()
        if z is not None:
            z = np.asarray(z, dtype=np.float32)[ok]
            old_top = top[cells].copy()
            np.maximum.at(top, flat, z)
            changed |= bool(np.any(top[cells] > old_top + 0.3))
            if visible_top is not None:
                vt = np.asarray(visible_top, dtype=np.float32)[ok]
                old_seen = seen[cells].copy()
                np.maximum.at(seen, flat, vt)
                changed |= bool(np.any(seen[cells] > old_seen + 0.3))
        else:
            top[cells] = np.inf                        # hauteur inconnue
        if changed:
            self.update_blocked()
            self.changed = True

    def own_occupied(self):
        """Obstacles vus par CE drone."""
        return self.hits >= self.min_hits

    def occupied(self):
        """Obstacles vus par ce drone ou reçus de la base."""
        occ = self.hits >= self.min_hits
        return occ if self.ext_top is None else occ | (self.ext_top > -np.inf)

    def set_external(self, origin, res, tops):
        """Remplace les obstacles reçus de la base. tops : grille [iy, ix] des sommets (m),
        -inf = rien, +inf = hauteur inconnue ; origin : coin bas gauche dans NOTRE repère ;
        res : taille des cases (multiple entier de la nôtre). Retourne True si ça change."""
        tops = np.asarray(tops, dtype=np.float32)
        k = int(round(res / self.res))
        if k < 1 or abs(k * self.res - res) > 1e-6:
            raise ValueError(f'cases de {res} m incompatibles avec {self.res} m')
        if k > 1:
            tops = np.repeat(np.repeat(tops, k, axis=0), k, axis=1)
        ext = np.full((self.n, self.n), -np.inf, dtype=np.float32)
        ox = int(round((origin[0] - self.origin[0]) / self.res))
        oy = int(round((origin[1] - self.origin[1]) / self.res))
        h, w = tops.shape
        x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + w, self.n), min(oy + h, self.n)
        if x0 < x1 and y0 < y1:
            ext[y0:y1, x0:x1] = tops[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        old = self.ext_top
        if old is not None and np.array_equal(old, ext):
            return False
        self.ext_top = ext if np.any(ext > -np.inf) else None
        if old is None and self.ext_top is None:
            return False
        self.update_blocked()
        self.changed = True
        return True

    def top_known(self):
        """Sommet connu : la caméra a vu nettement AU-DESSUS du point le plus haut."""
        return np.isfinite(self.top) & (self.seen_above > self.top + 0.5)

    def update_blocked(self):
        self.version += 1
        occ = self.occupied()
        offsets = disc_offsets(int(math.ceil(self.inflation / self.res)))
        if not self.three_d:
            # Mode 2D : tout obstacle est infranchissable
            blocked = np.zeros_like(occ)
            for dx, dy in offsets:
                blocked |= shift(occ, dx, dy, False)
            self.base_blocked, self.req, self.req_raw = blocked, None, None
            self._apply_keep_out()
            return
        # Mode 2,5D : altitude requise = sommet + marge (infinie si sommet inconnu)
        own = self.own_occupied()
        need = np.where(own, np.where(self.top_known(), self.top + self.clearance, np.inf),
                        -np.inf).astype(np.float32)
        if self.ext_top is not None:                    # obstacles vus par les autres drones
            need = np.maximum(need, self.ext_top + self.clearance)
        req = np.full_like(need, -np.inf)
        for dx, dy in offsets:                          # gonflée autour de l'obstacle
            req = np.maximum(req, shift(need, dx, dy, -np.inf))
        self.req_raw = req                          # imposée par les obstacles seuls
        self.req = np.maximum(req, self.cruise)
        self.base_blocked = self.req > self.max_alt
        self._apply_keep_out()

    def set_keep_out(self, circles):
        """Zones interdites : liste de (x, y, rayon). Ex. : ne jamais passer à moins de 2,5 m
        d'une personne, même si on pourrait la survoler."""
        mask = np.zeros((self.n, self.n), dtype=bool)
        if circles:
            ys, xs = np.mgrid[0:self.n, 0:self.n]
            cx = self.origin[0] + (xs + 0.5) * self.res
            cy = self.origin[1] + (ys + 0.5) * self.res
            for x, y, r in circles:
                mask |= (cx - x) ** 2 + (cy - y) ** 2 <= r * r
        self.keep_out = mask
        self._apply_keep_out()

    def _apply_keep_out(self):
        self.blocked = self.base_blocked if self.keep_out is None \
            else self.base_blocked | self.keep_out

    # ---------- Questions sur la carte ----------
    def is_blocked(self, x, y):
        ix, iy = self.to_cell(x, y)
        return (not self.inside(ix, iy)) or bool(self.blocked[iy, ix])

    def required_altitude(self, x, y):
        """Altitude minimale pour passer en (x, y) (l'altitude de croisière s'il n'y a rien)."""
        if self.req is None:
            return self.cruise
        ix, iy = self.to_cell(x, y)
        if not self.inside(ix, iy):
            return self.cruise
        return float(self.req[iy, ix])

    def max_required_along(self, pts):
        """Altitude requise maximale le long d'une suite de points."""
        if self.req is None:
            return self.cruise
        return max(self.required_altitude(x, y) for x, y in pts)

    def obstacle_altitude_along(self, pts):
        """Altitude minimale imposée par les OBSTACLES seuls le long des points (-inf si rien).
        Utile pour voler plus bas que la croisière (ex. : à hauteur de visage)."""
        if self.req_raw is None:
            return -np.inf
        best = -np.inf
        for x, y in pts:
            ix, iy = self.to_cell(x, y)
            if self.inside(ix, iy):
                best = max(best, float(self.req_raw[iy, ix]))
        return best

    def segment_points(self, a, b):
        d = math.dist(a, b)
        steps = max(2, int(d / (self.res / 2.0)) + 1)
        return [(a[0] + k / steps * (b[0] - a[0]), a[1] + k / steps * (b[1] - a[1]))
                for k in range(steps + 1)]

    def segment_free(self, a, b):
        """La ligne droite de a à b évite-t-elle tous les obstacles infranchissables ?"""
        return not any(self.is_blocked(x, y) for x, y in self.segment_points(a, b))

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
    def connected(self, a, b):
        """Les cases a et b sont-elles reliées par des cases libres ? (étiquetage des zones
        libres, recalculé seulement quand la carte change ; quelques millisecondes)."""
        if label is None:
            return True
        if getattr(self, '_labels_of', None) is not self.blocked:
            self._labels, _ = label(~self.blocked, structure=np.ones((3, 3), dtype=int))
            self._labels_of = self.blocked
        la, lb = self._labels[a[1], a[0]], self._labels[b[1], b[0]]
        return la != 0 and la == lb

    def astar(self, start, goal, max_expansions=300000):
        """Chemin (liste de points x, y) de start à goal. En mode 2,5D, chaque mètre de
        montée ou de descente coûte climb_weight mètres : A* choisit contourner ou survoler."""
        s, g = self.to_cell(*start), self.to_cell(*goal)
        if not (self.inside(*s) and self.inside(*g)) or self.blocked[g[1], g[0]]:
            return None
        if self.blocked[s[1], s[0]]:
            return None
        if not self.connected(s, g):                # but enfermé : inutile de chercher
            return None
        req = self.req

        def h(c):                                   # distance "octile" : sans obstacle
            dx, dy = abs(c[0] - g[0]), abs(c[1] - g[1])
            return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)

        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
                 (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
        w = self.climb_weight / self.res            # coût de montée, en "cases"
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
                if req is not None:
                    new_cost += w * abs(float(req[n[1], n[0]]) - float(req[c[1], c[0]]))
                if new_cost < cost.get(n, math.inf):
                    cost[n] = new_cost
                    came_from[n] = c
                    heapq.heappush(open_heap, (new_cost + h(n), new_cost, n))
        return None

    def simplify(self, path):
        """Garde seulement les points nécessaires : on saute tant que la ligne droite est libre
        ET ne demande pas de monter plus haut que le chemin d'origine."""
        if not path:
            return path
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self.segment_free(path[i], path[j]):
                    if self.req is None:
                        break
                    direct = self.max_required_along(self.segment_points(path[i], path[j]))
                    original = self.max_required_along(path[i:j + 1])
                    if direct <= original + 0.1:
                        break
                j -= 1
            out.append(path[j])
            i = j
        return out

    # ---------- Sauvegarde : réutiliser la carte d'un vol à l'autre ----------
    def save(self, path):
        """Enregistre la carte (fichier .npz). Le point de départ du drone doit être le même
        au vol suivant : les coordonnées sont dans le repère odom (origine = décollage)."""
        np.savez_compressed(path, hits=self.hits, top=self.top, seen_above=self.seen_above,
                            origin=np.array(self.origin), res=self.res,
                            min_hits=self.min_hits, inflation=self.inflation)

    @classmethod
    def load(cls, path, inflation=None, min_hits=None):
        """Recharge une carte enregistrée (on peut changer la marge de sécurité)."""
        d = np.load(path)
        res = float(d['res'])
        n = d['hits'].shape[0]
        origin = d['origin']
        g = cls(center=(origin[0] + n * res / 2, origin[1] + n * res / 2), size=n * res,
                resolution=res,
                min_hits=int(d['min_hits']) if min_hits is None else min_hits,
                inflation=float(d['inflation']) if inflation is None else inflation)
        g.hits = d['hits'].copy()
        if 'top' in d:                                  # cartes enregistrées en 2,5D
            g.top, g.seen_above = d['top'].copy(), d['seen_above'].copy()
        else:                                           # anciennes cartes : hauteur inconnue
            g.top = np.where(g.hits > 0, np.inf, -np.inf).astype(np.float32)
        g.update_blocked()
        return g
