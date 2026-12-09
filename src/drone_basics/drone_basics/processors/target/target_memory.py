"""Mémoire 3D de la cible cliquée (sans ROS, testable seul).

  - TargetMemory : position de la cible dans le repère odom = médiane des dernières mesures
    de profondeur ; une mesure isolée trop loin de la médiane (fond derrière la cible,
    reflet...) est ignorée ; si l'écart persiste, c'est que la cible a vraiment bougé.
  - project : point dans le repère caméra (x devant, y à gauche, z en haut) -> pixel.
  - search_window : où chercher la cible perdue dans l'image (ou nulle part).
"""
import math
from collections import deque

import numpy as np

from drone_basics.processors.target.visual_tracker import SKIP


class TargetMemory:
    def __init__(self, window=10, outlier=3.0, persist=5):
        self.window, self.outlier, self.persist = window, outlier, persist
        self.reset()

    def reset(self):
        self.points = deque(maxlen=self.window)
        self.rejected = []
        self.time = None                          # date (s) de la dernière mesure acceptée

    def position(self):
        if not self.points:
            return None
        return tuple(float(v) for v in np.median(np.array(self.points), axis=0))

    def add(self, p, t):
        """Ajoute une mesure (x, y, z) prise à la date t. Renvoie True si elle est acceptée."""
        p = tuple(float(v) for v in p)
        est = self.position()
        if est is not None and len(self.points) >= 3 and math.dist(p, est) > self.outlier:
            self.rejected.append(p)
            if len(self.rejected) < self.persist:
                return False
            # écart persistant : la cible a bougé, on repart des mesures récentes
            self.points = deque(self.rejected[-self.persist:], maxlen=self.window)
            self.rejected = []
            self.time = t
            return True
        self.rejected = []
        self.points.append(p)
        self.time = t
        return True


def project(p_cam, intr):
    """Point (repère caméra : x devant, y gauche, z haut) -> (u, v, distance) ou None."""
    x, y, z = p_cam
    if x <= 0.3:
        return None                               # derrière la caméra
    fx, fy, cx, cy = intr
    return cx + fx * (-y / x), cy + fy * (-z / x), float(x)


def search_window(p_cam, intr, img_w, img_h, box_size, ref_depth, lost_s,
                  base_radius=120.0, margin=0.15):
    """Consigne de recherche pour ClickTracker.update : (u, v, rayon, échelle) ou SKIP."""
    proj = project(p_cam, intr)
    if proj is None:
        return SKIP
    u, v, dist = proj
    mx, my = margin * img_w, margin * img_h
    if not (-mx <= u < img_w + mx and -my <= v < img_h + my):
        return SKIP                               # hors champ : on attend qu'elle revienne
    r = max(base_radius, 2.0 * (box_size or 0)) * (1.0 + 0.5 * min(lost_s, 4.0))
    k = ref_depth / dist if ref_depth else 1.0
    return (float(u), float(v), float(r), float(k))
