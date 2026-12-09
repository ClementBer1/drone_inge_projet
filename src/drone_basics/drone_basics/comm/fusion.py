"""Fusion des cartes des drones dans un repère commun (sans ROS : testable seul).

Chaque drone construit sa carte dans SON repère : origine = son point de décollage
(origine du repère local de PX4). Pour les assembler, le sol estime l'origine GPS de
chaque drone :  origine = position GPS - position dans son repère local.
Le repère commun « monde » a pour origine celle du premier drone (x Est, y Nord).
"""

import numpy as np

from drone_basics.comm.link_model import gps_to_xy, xy_to_gps


class OriginEstimator:
    """Origine GPS du repère local d'un drone : moyenne des (GPS - position locale),
    prise quand le drone bouge peu (sinon le décalage d'horodatage fausse la mesure)."""

    def __init__(self, max_speed=0.5, max_samples=200):
        self.max_speed, self.max_samples = max_speed, max_samples
        self.samples = []

    def add(self, lat, lon, local_xy, speed):
        if speed > self.max_speed:
            return
        # Origine en GPS : on retire la position locale (en mètres) au point GPS
        self.samples.append(xy_to_gps(-local_xy[0], -local_xy[1], lat, lon))
        self.samples = self.samples[-self.max_samples:]

    @property
    def ready(self):
        return len(self.samples) >= 3

    def origin(self):
        if not self.ready:
            return None
        a = np.array(self.samples)
        return float(a[:, 0].mean()), float(a[:, 1].mean())


def offset_in_world(origin, reference):
    """Décalage (m) du repère d'un drone dans le repère monde (origine `reference`)."""
    return gps_to_xy(origin[0], origin[1], reference[0], reference[1])


class FusedGrid:
    """Grille commune (cases carrées) ; on y reporte les grilles des drones par maximum."""

    def __init__(self, size_m, resolution, center=(0.0, 0.0), unknown=-1):
        self.res = float(resolution)
        self.n = int(round(size_m / resolution))
        self.origin = (center[0] - size_m / 2.0, center[1] - size_m / 2.0)
        self.unknown = unknown
        self.data = np.full((self.n, self.n), unknown, dtype=np.int16)   # [iy, ix]

    def clear(self):
        self.data.fill(self.unknown)

    def paste_max(self, src, src_origin, src_res, offset):
        """Reporte la grille src ([iy, ix], origine src_origin dans le repère du drone,
        cases de src_res m) décalée de offset (m) : chaque case garde le maximum."""
        src = np.asarray(src)
        if abs(src_res - self.res) > 1e-6:
            k = src_res / self.res                    # rééchantillonnage simple
            if k >= 1 and abs(k - round(k)) < 1e-6:
                k = int(round(k))
                src = np.repeat(np.repeat(src, k, axis=0), k, axis=1)
            else:
                raise ValueError(f'résolution {src_res} m incompatible avec {self.res} m')
        ox = int(round((src_origin[0] + offset[0] - self.origin[0]) / self.res))
        oy = int(round((src_origin[1] + offset[1] - self.origin[1]) / self.res))
        h, w = src.shape
        x0, y0 = max(ox, 0), max(oy, 0)
        x1, y1 = min(ox + w, self.n), min(oy + h, self.n)
        if x0 >= x1 or y0 >= y1:
            return False                              # hors de la grille commune
        part = src[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        np.maximum(self.data[y0:y1, x0:x1], part, out=self.data[y0:y1, x0:x1])
        return True

    def crop(self, center, size_m):
        """Morceau carré de la grille autour de center (m) : (tableau, coin bas gauche).
        Coupé aux bords de la grille ; None si center est hors de la grille."""
        h = int(round(size_m / 2.0 / self.res))
        cx = int((center[0] - self.origin[0]) / self.res)
        cy = int((center[1] - self.origin[1]) / self.res)
        x0, y0 = max(cx - h, 0), max(cy - h, 0)
        x1, y1 = min(cx + h, self.n), min(cy + h, self.n)
        if x0 >= x1 or y0 >= y1:
            return None
        origin = (self.origin[0] + x0 * self.res, self.origin[1] + y0 * self.res)
        return self.data[y0:y1, x0:x1].copy(), origin
