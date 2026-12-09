"""Trajet le plus rapide sur une carte connue (fonctions pures, testables sans ROS).

Idée (celle des drones de course autonomes, en simplifié) :
  1. CHEMIN : A* trouve le plus court chemin dans la grille d'obstacles, puis on le
     simplifie en quelques segments droits ;
  2. VIRAGES : chaque coin est remplacé par un arc de cercle, le plus grand possible
     sans toucher les obstacles. Un grand rayon permet de tourner vite ;
  3. PROFIL DE VITESSE : en chaque point, la vitesse est limitée par
       - la vitesse max du drone,
       - le virage : v² / R <= accélération latérale max (sinon il "sort" du virage),
       - le freinage avant et l'accélération après : v² <= v_voisin² + 2 a d ;
     on calcule ces limites par un passage avant puis un passage arrière ;
  4. ALTITUDE (mode 2,5D) : en chaque point, l'altitude requise par la carte ; on commence
     à monter AVANT l'obstacle et on redescend APRÈS, avec une pente maximale (cônes) ;
     la vitesse est aussi limitée par la vitesse de montée et de descente de PX4 ;
  5. TRAJECTOIRE : position, vitesse et accélération en fonction du temps, que l'on
     envoie à PX4 (la vitesse et l'accélération l'aident à anticiper).
"""
import math

import numpy as np


# ---------- 2. Virages arrondis ----------
def fillet(path, grid, max_radius=6.0, ds=0.2, gates=(), gate_tolerance=1.0):
    """Remplace chaque coin par un arc de cercle sans collision. Retourne des points serrés.
    gates : points de passage obligés ; l'arc doit passer à moins de gate_tolerance d'eux."""
    pts = [np.asarray(p, dtype=float) for p in path]
    if len(pts) < 3:
        return densify(pts, ds)
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = out[-1], pts[i], pts[i + 1]
        u, w = a - b, c - b
        lu, lw = np.linalg.norm(u), np.linalg.norm(w)
        if lu < 1e-6 or lw < 1e-6:
            continue
        u, w = u / lu, w / lw
        angle = math.acos(np.clip(np.dot(u, w), -1, 1))        # angle intérieur du coin
        if angle > math.pi - 0.05 or angle < 0.05:            # tout droit, ou demi-tour
            out.append(b)
            continue
        tan_half = math.tan(angle / 2)
        # Rayon limité par la place disponible (la moitié de chaque segment)
        radius = min(max_radius, 0.5 * min(lu, lw) * tan_half)
        # Coin = étape obligée : l'arc passe à R (1/sin(angle/2) - 1) du coin, on le limite
        if any(np.linalg.norm(b - np.asarray(g, dtype=float)) < 1e-6 for g in gates):
            gap = 1.0 / math.sin(angle / 2) - 1.0
            if gap > 1e-6:
                radius = min(radius, gate_tolerance / gap)
        arc = None
        while radius > 0.3:
            d = radius / tan_half                              # distance coin -> début d'arc
            p1, p2 = b + u * d, b + w * d
            bis = (u + w) / np.linalg.norm(u + w)
            center = b + bis * radius / math.sin(angle / 2)
            a1 = math.atan2(*(p1 - center)[::-1])
            a2 = math.atan2(*(p2 - center)[::-1])
            da = math.remainder(a2 - a1, 2 * math.pi)
            n = max(3, int(abs(da) * radius / ds))
            arc = [center + radius * np.array([math.cos(a1 + da * k / n), math.sin(a1 + da * k / n)])
                   for k in range(n + 1)]
            seq = [out[-1]] + arc
            if grid is None or all(grid.segment_free(tuple(p), tuple(q)) for p, q in zip(seq, seq[1:])):
                break
            radius *= 0.7                                      # collision : arc plus serré
            arc = None
        out.extend(arc if arc else [b])
    out.append(pts[-1])
    return densify(out, ds)


def densify(pts, ds=0.2):
    """Points régulièrement espacés de ds le long de la ligne brisée."""
    pts = [np.asarray(p, dtype=float) for p in pts]
    res = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        L = np.linalg.norm(b - a)
        n = max(1, int(L / ds))
        res.extend(a + (b - a) * k / n for k in range(1, n + 1))
    return np.array(res)


# ---------- 3. Profil de vitesse ----------
def curvature(p):
    """Courbure (1/rayon) en chaque point, par le cercle passant par 3 points voisins."""
    k = np.zeros(len(p))
    for i in range(1, len(p) - 1):
        a, b, c = p[i - 1], p[i], p[i + 1]
        ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
        cross = abs((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0])
        if ab * bc * ca > 1e-9:
            k[i] = 2 * cross / (ab * bc * ca)
    return k


def altitude_profile(p, grid, cruise, max_slope=0.6):
    """Altitude en chaque point : l'altitude requise, puis des "cônes" de pente max_slope
    pour monter avant l'obstacle et redescendre après (pente 0,6 = environ 31°)."""
    if grid is None or grid.req is None:
        return np.full(len(p), cruise)
    z = np.array([grid.required_altitude(x, y) for x, y in p])
    z = np.maximum(z, cruise)
    ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
    for i in range(1, len(z)):                       # redescendre doucement après
        z[i] = max(z[i], z[i - 1] - max_slope * ds[i - 1])
    for i in range(len(z) - 2, -1, -1):              # monter assez tôt avant
        z[i] = max(z[i], z[i + 1] - max_slope * ds[i])
    return z


def speed_profile(p, v_max, a_max, a_lat, v_start=0.0, v_end=0.0, z=None, vz_up=2.5,
                  vz_down=1.2):
    ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
    k = curvature(p)
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(k, 1e-6)))   # limite des virages
    if z is not None:                                # limite de montée / descente de PX4
        slope = np.append(np.diff(z) / np.maximum(ds, 1e-6), 0.0)
        lim = np.where(slope > 0, vz_up / np.maximum(slope, 1e-6),
                       vz_down / np.maximum(-slope, 1e-6))
        v = np.minimum(v, np.where(np.abs(slope) > 1e-3, lim, np.inf))
    v[0], v[-1] = min(v[0], v_start), min(v[-1], v_end)
    for i in range(1, len(v)):                                     # passage avant : accélérer
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_max * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):                            # passage arrière : freiner
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_max * ds[i]))
    return v


class Trajectory:
    """Trajectoire datée : position, vitesse et accélération à chaque instant."""

    def __init__(self, path, grid=None, v_max=8.0, a_max=4.0, a_lat=4.0, max_radius=6.0,
                 v_start=0.0, gates=(), gate_tolerance=1.0, cruise=4.0, max_slope=0.6,
                 vz_up=2.5, vz_down=1.2):
        self.p = fillet(path, grid, max_radius, gates=gates, gate_tolerance=gate_tolerance)
        self.z = altitude_profile(self.p, grid, cruise, max_slope)
        self.speed = speed_profile(self.p, v_max, a_max, a_lat, v_start=v_start, z=self.z,
                                   vz_up=vz_up, vz_down=vz_down)
        ds = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
        v_mid = np.maximum((self.speed[:-1] + self.speed[1:]) / 2, 0.05)
        self.t = np.concatenate([[0.0], np.cumsum(ds / v_mid)])    # date de passage en chaque point
        self.length = float(ds.sum())
        self.duration = float(self.t[-1])
        tangent = np.gradient(self.p, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        self.vel = tangent * self.speed[:, None]
        dt = np.maximum(np.gradient(self.t), 1e-3)
        self.acc = np.gradient(self.vel, axis=0) / dt[:, None]
        self.vz = np.gradient(self.z) / dt                       # vitesse verticale
        self.max_z = float(self.z.max())

    def sample(self, t):
        """(position, vitesse, accélération) à l'instant t (interpolation linéaire)."""
        t = min(max(t, 0.0), self.duration)
        i = int(np.searchsorted(self.t, t))
        i = min(max(i, 1), len(self.t) - 1)
        s = (t - self.t[i - 1]) / max(self.t[i] - self.t[i - 1], 1e-9)
        lerp = lambda x: x[i - 1] + s * (x[i] - x[i - 1])
        return lerp(self.p), lerp(self.vel), lerp(self.acc)

    def sample3(self, t):
        """Comme sample, en 3D : (x, y, z), (vx, vy, vz), (ax, ay, 0)."""
        t = min(max(t, 0.0), self.duration)
        i = int(np.searchsorted(self.t, t))
        i = min(max(i, 1), len(self.t) - 1)
        s = (t - self.t[i - 1]) / max(self.t[i] - self.t[i - 1], 1e-9)
        lerp = lambda x: x[i - 1] + s * (x[i] - x[i - 1])
        p, v, a = lerp(self.p), lerp(self.vel), lerp(self.acc)
        return (p[0], p[1], lerp(self.z)), (v[0], v[1], lerp(self.vz)), (a[0], a[1], 0.0)

    def remaining(self, t, step=10):
        """Points restants à parcourir (pour l'affichage)."""
        i = int(np.searchsorted(self.t, t))
        return [tuple(x) for x in self.p[i::step]] + [tuple(self.p[-1])]


def plan_route(grid, start, goals):
    """A* entre chaque étape, puis simplification : ligne brisée sans collision, ou None."""
    route, here = [tuple(start)], tuple(start)
    if grid is None:
        return route + [tuple(g) for g in goals]
    if grid.is_blocked(*here):
        free = grid.nearest_free(*here)
        if free is None:
            return None
        route.append(free)
        here = free
    for g in goals:
        g = tuple(g)
        if grid.is_blocked(*g):
            g = grid.nearest_free(*g)
            if g is None:
                return None
        leg = grid.astar(here, g)
        if leg is None:
            return None
        route += grid.simplify(leg)[1:]
        here = g
    return route
