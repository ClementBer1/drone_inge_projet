"""Suivi de personnes au fil des images (fonctions pures, testables sans ROS).

Problème : à chaque image, object_locator donne une liste de personnes (x, y), sans dire
laquelle est laquelle. Pour suivre UNE personne, il faut savoir qui est qui d'une image
à l'autre. On suit donc TOUTES les personnes visibles (suivi multi-cibles) :
  1. chaque piste prédit où sa personne devrait être (position + vitesse x temps) ;
  2. chaque détection est attribuée à la piste la plus proche, sans doublon, en commençant
     par les paires les plus proches, et seulement dans une "porte" de quelques mètres ;
     une personne immobile garde ainsi sa propre détection, et ne "vole" pas la piste
     de la personne qui passe à côté d'elle ;
  3. chaque piste corrige position et vitesse (filtre alpha-bêta, cousin simplifié
     du filtre de Kalman) ;
  4. une détection sans piste crée une nouvelle piste ; une piste trop longtemps
     sans détection est supprimée.
"""
import numpy as np


class Track:
    """Une personne suivie : position et vitesse estimées."""

    def __init__(self, ident, t, xy, alpha, beta, max_speed, max_horizon):
        self.id = ident
        self.pos = np.asarray(xy, dtype=float).copy()
        self.vel = np.zeros(2)
        self.t = self.last_seen = self.first_seen = t
        self.hits = 1
        self.alpha, self.beta = alpha, beta
        self.max_speed, self.max_horizon = max_speed, max_horizon

    def predict(self, t):
        """Position prévue à la date t (on ne prédit pas plus loin que max_horizon)."""
        dt = min(max(t - self.t, 0.0), self.max_horizon)
        return self.pos + self.vel * dt

    def correct(self, t, xy):
        dt = t - self.t
        if dt <= 0:
            return
        pred = self.predict(t)
        r = np.asarray(xy, dtype=float) - pred       # écart mesure - prédiction
        self.pos = pred + self.alpha * r
        self.vel = self.vel + self.beta * r / dt
        speed = np.linalg.norm(self.vel)
        if speed > self.max_speed:                   # une personne ne court pas à 10 m/s
            self.vel *= self.max_speed / speed
        self.t = self.last_seen = t
        self.hits += 1


class MultiTracker:
    def __init__(self, gate=2.0, alpha=0.5, beta=0.2, max_speed=3.0, max_horizon=2.0,
                 forget_after=5.0):
        self.gate = gate                  # m : distance max prédiction <-> détection
        self.forget_after = forget_after  # s sans détection -> piste supprimée
        self.params = dict(alpha=alpha, beta=beta, max_speed=max_speed, max_horizon=max_horizon)
        self.tracks = {}
        self.next_id = 1

    def update(self, t, detections):
        """detections : tableau (N, 2). Retourne l'ensemble des numéros de pistes mises à jour."""
        dets = np.asarray(detections, dtype=float).reshape(-1, 2)
        # Toutes les paires (piste, détection) assez proches, de la plus proche à la plus loin
        pairs = []
        for tid, tr in self.tracks.items():
            pred = tr.predict(t)
            # La porte s'élargit un peu quand la piste n'a pas été vue depuis un moment
            gate = self.gate + 0.5 * min(t - tr.last_seen, tr.max_horizon)
            for j, d in enumerate(np.linalg.norm(dets - pred, axis=1) if len(dets) else []):
                if d <= gate:
                    pairs.append((d, tid, j))
        pairs.sort()
        used_tracks, used_dets = set(), set()
        for d, tid, j in pairs:
            if tid in used_tracks or j in used_dets:
                continue
            self.tracks[tid].correct(t, dets[j])
            used_tracks.add(tid)
            used_dets.add(j)
        # Détections sans piste : nouvelles personnes
        for j in range(len(dets)):
            if j not in used_dets:
                self.tracks[self.next_id] = Track(self.next_id, t, dets[j], **self.params)
                used_tracks.add(self.next_id)
                self.next_id += 1
        # Pistes oubliées
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_seen > self.forget_after]:
            del self.tracks[tid]
        return used_tracks

    def confirmed(self, min_hits=3, t=None, max_age=None):
        """Pistes vues au moins min_hits fois (et, si t est donné, vues il y a moins de max_age s)."""
        return {k: tr for k, tr in self.tracks.items()
                if tr.hits >= min_hits and (t is None or t - tr.last_seen <= max_age)}

    def nearest(self, xy, min_hits=3, t=None, max_age=None):
        """Numéro de la piste confirmée la plus proche de xy (ou None)."""
        best, best_d = None, float('inf')
        for k, tr in self.confirmed(min_hits, t, max_age).items():
            d = np.linalg.norm(tr.pos - np.asarray(xy[:2], dtype=float))
            if d < best_d:
                best, best_d = k, d
        return best
