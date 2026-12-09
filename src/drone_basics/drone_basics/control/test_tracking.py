"""Test hors simulation du suivi : une personne qui marche, une autre immobile à 1 m de son
chemin, et 30 % des images où la marcheuse n'est pas détectée.
Lancer depuis ce dossier :  python3 test_tracking.py
"""
import numpy as np

from tracking import MultiTracker

rng = np.random.default_rng(3)
mt = MultiTracker()
immobile = np.array([12.0, -3.0])
suivie, erreurs, sur_immobile = None, [], 0
for k in range(300):                                  # 60 s à 5 images par seconde
    t = k * 0.2
    x = 6.0 + (t % 20) if (t % 40) < 20 else 26.0 - (t % 20)   # aller-retour de 20 m
    vraie = np.array([x, -4.0])
    vues = [immobile + rng.normal(0, 0.15, 2)]
    if rng.random() > 0.3:
        vues.append(vraie + rng.normal(0, 0.25, 2))
    mt.update(t, np.array(vues))
    if suivie is None and t >= 1.0:                    # après 1 s d'observation, on choisit
        suivie = mt.nearest((0.0, -4.0))               # la personne la plus proche du drone
    if suivie in mt.tracks:
        est = mt.tracks[suivie].predict(t)
        erreurs.append(np.linalg.norm(est - vraie))
        sur_immobile += np.linalg.norm(est - immobile) < 0.5
print(f'Piste suivie : n°{suivie}, toujours active : {suivie in mt.tracks}')
print(f'Erreur moyenne : {np.mean(erreurs):.2f} m, max : {np.max(erreurs):.2f} m')
print(f'Vitesse estimée à la fin : {np.round(mt.tracks[suivie].vel, 2)} m/s '
      f'(vraie : ±1 m/s en x)')
print(f'Images où la piste a sauté sur la personne immobile : {sur_immobile} (attendu : 0)')
