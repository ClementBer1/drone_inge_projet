"""Carte d'exploration : ce que la caméra a déjà vu, et où aller pour voir du nouveau.

Principe (exploration par « frontières », la méthode classique des robots explorateurs) :
  - la carte a la même grille que la carte des obstacles (mêmes cases de 0,5 m) ;
  - à chaque instant, on marque comme VUES les cases dans le champ de la caméra,
    jusqu'à `view_range` mètres, en s'arrêtant derrière les obstacles (lancer de rayons) ;
  - une FRONTIÈRE est une case vue, libre, qui touche une case pas encore vue ;
  - on va vers la frontière la plus intéressante : beaucoup d'inconnu à découvrir autour,
    pas trop loin (score = surface inconnue / (distance + 4 m)).
Aucune dépendance à ROS : testable seul (test_exploration.py).
"""

import math

import numpy as np


def box_sum(a, r):
    """Somme de `a` sur un carré de (2r+1) cases autour de chaque case (image intégrale)."""
    p = np.pad(a.astype(np.int32), ((r + 1, r), (r + 1, r)))   # 1re ligne/colonne à zéro
    c = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


class ExplorationMap:
    def __init__(self, origin, n, res, zone, view_range=10.0, hfov_deg=70.0):
        """origin, n, res : géométrie de la grille (celle de ObstacleGrid).
        zone : (xmin, xmax, ymin, ymax) absolus, la zone à explorer."""
        self.origin, self.n, self.res = origin, n, res
        self.view_range, self.hfov = view_range, math.radians(hfov_deg)
        self.seen = np.zeros((n, n), dtype=bool)                   # indices [iy, ix]
        cx = origin[0] + (np.arange(n) + 0.5) * res
        cy = origin[1] + (np.arange(n) + 0.5) * res
        xmin, xmax, ymin, ymax = zone
        self.zone = ((cy[:, None] >= ymin) & (cy[:, None] <= ymax)
                     & (cx[None, :] >= xmin) & (cx[None, :] <= xmax))
        self.blacklist = []                                         # buts inatteignables

    def to_cell(self, x, y):
        return int((x - self.origin[0]) / self.res), int((y - self.origin[1]) / self.res)

    def to_xy(self, ix, iy):
        return (self.origin[0] + (ix + 0.5) * self.res, self.origin[1] + (iy + 0.5) * self.res)

    # ---------- Ce que voit la caméra ----------
    def mark_view(self, x, y, yaw_enu, occupied=None):
        """Marque les cases visibles depuis (x, y), caméra tournée vers yaw_enu (rad).
        occupied : grille booléenne des obstacles (les rayons s'y arrêtent)."""
        n_rays = max(9, int(math.degrees(self.hfov) / 2))
        steps = np.arange(0.0, self.view_range, self.res * 0.7)
        for a in np.linspace(yaw_enu - self.hfov / 2, yaw_enu + self.hfov / 2, n_rays):
            ix = ((x + steps * math.cos(a) - self.origin[0]) / self.res).astype(int)
            iy = ((y + steps * math.sin(a) - self.origin[1]) / self.res).astype(int)
            ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
            ix, iy = ix[ok], iy[ok]
            if occupied is not None and len(ix):
                hit = np.nonzero(occupied[iy, ix])[0]
                if len(hit):                      # on voit l'obstacle, pas ce qu'il cache
                    ix, iy = ix[:hit[0] + 1], iy[:hit[0] + 1]
            self.seen[iy, ix] = True

    def merge_seen(self, seen, origin, res):
        """Ajoute des cases vues par d'autres drones (reçues de la base).
        seen : grille booléenne [iy, ix] ; origin : coin bas gauche dans NOTRE repère ;
        res : taille des cases (multiple entier de la nôtre). Retourne le nombre de cases
        nouvellement vues."""
        seen = np.asarray(seen, dtype=bool)
        k = int(round(res / self.res))
        if k < 1 or abs(k * self.res - res) > 1e-6:
            raise ValueError(f'cases de {res} m incompatibles avec {self.res} m')
        if k > 1:
            seen = np.repeat(np.repeat(seen, k, axis=0), k, axis=1)
        ox = int(round((origin[0] - self.origin[0]) / self.res))
        oy = int(round((origin[1] - self.origin[1]) / self.res))
        h, w = seen.shape
        x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + w, self.n), min(oy + h, self.n)
        if x0 >= x1 or y0 >= y1:
            return 0
        part = seen[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        new = int((part & ~self.seen[y0:y1, x0:x1]).sum())
        self.seen[y0:y1, x0:x1] |= part
        return new

    def coverage(self):
        """Part de la zone déjà vue (0 à 1)."""
        return float((self.seen & self.zone).sum()) / max(1, int(self.zone.sum()))

    # ---------- Où aller ? ----------
    def frontiers(self, blocked=None):
        """Cases vues, libres, dans la zone, qui touchent une case de la zone pas encore vue."""
        unknown = self.zone & ~self.seen
        if blocked is not None:
            unknown &= ~blocked
        near = np.zeros_like(unknown)
        near[1:, :] |= unknown[:-1, :]
        near[:-1, :] |= unknown[1:, :]
        near[:, 1:] |= unknown[:, :-1]
        near[:, :-1] |= unknown[:, 1:]
        f = self.seen & self.zone & near
        if blocked is not None:
            f &= ~blocked
        return f

    def best_goal(self, pos, blocked=None, gain_radius=5.0, min_gain=4.0, block=6):
        """Meilleur point à visiter : (x, y, surface inconnue m²) ou None s'il n'y en a plus.
        Les frontières sont regroupées par carrés de `block` cases pour aller plus vite."""
        f = self.frontiers(blocked)
        if not f.any():
            return None
        unknown = self.zone & ~self.seen
        if blocked is not None:
            unknown &= ~blocked                   # l'intérieur des obstacles : rien à voir
        gain = box_sum(unknown, max(1, int(gain_radius / self.res))) * self.res ** 2
        iy, ix = np.nonzero(f)
        # Un seul candidat par carré : la case frontière de plus fort gain
        keys = (iy // block) * (self.n // block + 1) + ix // block
        order = np.lexsort((-gain[iy, ix], keys))
        first = np.ones(len(order), dtype=bool)
        first[1:] = keys[order][1:] != keys[order][:-1]
        sel = order[first]
        iy, ix = iy[sel], ix[sel]
        g = gain[iy, ix]
        xs = self.origin[0] + (ix + 0.5) * self.res
        ys = self.origin[1] + (iy + 0.5) * self.res
        ok = g >= min_gain
        for bx, by in self.blacklist:
            ok &= np.hypot(xs - bx, ys - by) > 3.0
        if not ok.any():
            return None
        d = np.hypot(xs - pos[0], ys - pos[1])
        score = np.where(ok, g / (d + 4.0), -1.0)
        k = int(np.argmax(score))
        return float(xs[k]), float(ys[k]), float(g[k])

    def gain_at(self, x, y, gain_radius=5.0, blocked=None):
        """Surface encore inconnue (m²) autour d'un point."""
        r = max(1, int(gain_radius / self.res))
        ix, iy = self.to_cell(x, y)
        y0, y1 = max(0, iy - r), min(self.n, iy + r + 1)
        x0, x1 = max(0, ix - r), min(self.n, ix + r + 1)
        u = self.zone[y0:y1, x0:x1] & ~self.seen[y0:y1, x0:x1]
        if blocked is not None:
            u &= ~blocked[y0:y1, x0:x1]
        return float(u.sum()) * self.res ** 2

    # ---------- Réglages et mémoire entre deux vols ----------
    def set_zone(self, zone=None):
        """Nouvelle zone (xmin, xmax, ymin, ymax) absolue ; None = toute la grille."""
        if zone is None:
            self.zone = np.ones((self.n, self.n), dtype=bool)
            return
        cx = self.origin[0] + (np.arange(self.n) + 0.5) * self.res
        cy = self.origin[1] + (np.arange(self.n) + 0.5) * self.res
        xmin, xmax, ymin, ymax = zone
        self.zone = ((cy[:, None] >= ymin) & (cy[:, None] <= ymax)
                     & (cx[None, :] >= xmin) & (cx[None, :] <= xmax))

    def save(self, path):
        np.savez_compressed(path, seen=self.seen, origin=np.array(self.origin), n=self.n,
                            res=self.res)

    def load(self, path):
        """Recharge ce qui a été vu lors des vols précédents (même grille seulement)."""
        try:
            d = np.load(path)
        except (OSError, ValueError):
            return False
        if int(d['n']) != self.n or abs(float(d['res']) - self.res) > 1e-6 \
                or np.abs(d['origin'] - np.array(self.origin)).max() > 1e-3:
            return False
        self.seen |= d['seen']
        return True

    def coarse(self, factor=2):
        """Version grossière (cases de factor x res) : vu si au moins une case fine est vue."""
        m = self.n // factor * factor
        s = self.seen[:m, :m].reshape(m // factor, factor, m // factor, factor)
        return s.any(axis=(1, 3))
