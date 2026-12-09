"""Codage des hauteurs d'obstacles pour la radio (cartes partagées entre drones).

Une carte de hauteurs est une OccupancyGrid dont chaque case vaut :
   -1        pas d'obstacle connu
   0 .. 126  obstacle dont le sommet est à code x 0,5 m au-dessus du point de décollage
   127       obstacle de hauteur inconnue (infranchissable)
"""

import numpy as np

HEIGHT_STEP = 0.5
UNKNOWN = 127
NONE = -1


def encode_heights(tops, occupied):
    """tops : sommets (m, inf = inconnu) ; occupied : cases d'obstacle -> codes int8."""
    tops = np.asarray(tops, dtype=np.float32)
    codes = np.full(tops.shape, NONE, dtype=np.int8)
    known = occupied & np.isfinite(tops)
    codes[known] = np.clip(np.round(tops[known] / HEIGHT_STEP), 0, UNKNOWN - 1).astype(np.int8)
    codes[occupied & ~np.isfinite(tops)] = UNKNOWN
    return codes


def decode_heights(codes):
    """Codes -> sommets (m) : -inf = rien, +inf = hauteur inconnue."""
    codes = np.asarray(codes, dtype=np.int16)
    tops = np.where(codes >= 0, codes * HEIGHT_STEP, -np.inf).astype(np.float32)
    tops[codes >= UNKNOWN] = np.inf
    return tops
