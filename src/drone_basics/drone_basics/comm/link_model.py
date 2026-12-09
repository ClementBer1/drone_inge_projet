"""Modèle d'une liaison radio drone <-> sol (sans ROS : testable seul).

Une liaison, dans un sens (descente drone -> sol, ou montée sol -> drone) :
  - portée : au-delà de `range_m` de l'antenne, plus rien ne passe ;
  - pertes : chaque message est perdu avec la probabilité
        base_loss + (1 - base_loss) * (distance / portée) ** loss_exponent
    (quasi rien près de l'antenne, de plus en plus en s'éloignant) ;
  - débit : la radio envoie les messages l'un après l'autre, à `rate_bytes` octets/s.
    Un gros message (une carte) occupe la radio un moment ; si la file d'attente dépasse
    `max_backlog` secondes, les messages non essentiels sont abandonnés (« saturé ») ;
  - délai : `latency` s + un tirage entre 0 et `jitter` s, en plus du temps d'envoi.
"""

import math
import random


class Link:
    def __init__(self, range_m=300.0, base_loss=0.01, loss_exponent=4.0, latency=0.08,
                 jitter=0.04, rate_bytes=64000.0, max_backlog=2.0, seed=None):
        self.range_m = float(range_m)
        self.base_loss = float(base_loss)
        self.loss_exponent = float(loss_exponent)
        self.latency = float(latency)
        self.jitter = float(jitter)
        self.rate = float(rate_bytes)
        self.max_backlog = float(max_backlog)
        self.rng = random.Random(seed)
        self.free_at = 0.0          # instant où la radio aura fini d'envoyer sa file
        self.window = []            # (instant, octets, résultat) des 5 dernières secondes

    # ---------- Propagation ----------
    def loss_probability(self, distance):
        if distance is None or distance >= self.range_m:
            return 1.0
        x = max(distance, 0.0) / self.range_m
        return min(1.0, self.base_loss + (1.0 - self.base_loss) * x ** self.loss_exponent)

    def quality(self, distance):
        """Qualité du signal, de 0 (rien) à 1 (parfait) : pour l'affichage."""
        return 1.0 - self.loss_probability(distance)

    # ---------- Envoi d'un message ----------
    def send(self, now, size, distance, essential=False):
        """Tente d'envoyer `size` octets. Retourne l'instant d'arrivée, ou None si perdu."""
        start = max(now, self.free_at)
        if start - now > self.max_backlog and not essential:
            self._note(now, size, 'sature')
            return None
        self.free_at = start + size / self.rate      # la radio est occupée pendant l'envoi
        if self.rng.random() < self.loss_probability(distance):
            self._note(now, size, 'perdu')
            return None
        self._note(now, size, 'ok')
        return self.free_at + self.latency + self.rng.uniform(0.0, self.jitter)

    # ---------- Statistiques (5 dernières secondes) ----------
    def _note(self, now, size, result):
        self.window.append((now, size, result))
        self.window = [w for w in self.window if now - w[0] <= 5.0]

    def stats(self, now):
        w = [x for x in self.window if now - x[0] <= 5.0]
        n = len(w)
        ok = sum(1 for x in w if x[2] == 'ok')
        return {
            'messages': n,
            'pertes': (sum(1 for x in w if x[2] == 'perdu') / n) if n else 0.0,
            'satures': sum(1 for x in w if x[2] == 'sature'),
            'debit_ko_s': sum(x[1] for x in w if x[2] == 'ok') / 5.0 / 1000.0,
            'file_s': max(0.0, self.free_at - now),
            'recus': ok,
        }


def distance_m(lat1, lon1, lat2, lon2):
    """Distance au sol entre deux points GPS (m), précise à quelques km."""
    k = math.pi / 180.0 * 6371000.0
    dx = (lon2 - lon1) * k * math.cos(math.radians((lat1 + lat2) / 2.0))
    dy = (lat2 - lat1) * k
    return math.hypot(dx, dy)


def gps_to_xy(lat, lon, lat0, lon0):
    """Point GPS -> (x Est, y Nord) en mètres autour de (lat0, lon0)."""
    k = math.pi / 180.0 * 6371000.0
    return ((lon - lon0) * k * math.cos(math.radians(lat0)), (lat - lat0) * k)


def xy_to_gps(x, y, lat0, lon0):
    """(x Est, y Nord) en mètres autour de (lat0, lon0) -> point GPS."""
    k = math.pi / 180.0 * 6371000.0
    return (lat0 + y / k, lon0 + x / (k * math.cos(math.radians(lat0))))
