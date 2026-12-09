"""Test hors simulation : 4 personnes vues de face, de dos, de loin, sous des éclairages
différents ; des visages reconnus de temps en temps ; puis une personne qui change de veste.
Lancer depuis ce dossier :  python3 test_identites.py
"""
import shutil
import tempfile

import cv2
import numpy as np

from library import IdentityLibrary
from silhouette import signature

rng = np.random.default_rng(2)
# (nom, couleur du haut, couleur du bas) en BGR
PERSONNES = [('Clement', (200, 80, 30), (30, 30, 30)),       # haut bleu, pantalon noir
             ('Antoine', (40, 40, 200), (150, 90, 40)),      # haut rouge, jean bleu
             (None, (60, 160, 60), (150, 190, 210)),         # haut vert, pantalon beige
             (None, (200, 80, 30), (150, 190, 210))]         # haut bleu (comme Clément), beige


def vue(haut, bas, lumiere, taille):
    """Image 640x480 : décor texturé + une silhouette de `taille` pixels de haut."""
    img = rng.integers(70, 130, (480, 640, 3)).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    h, w = taille, taille // 3
    x, y = int(rng.integers(20, 640 - w - 20)), int(rng.integers(10, 480 - h - 10))
    cv2.ellipse(img, (x + w // 2, y + h // 10), (w // 4, h // 10), 0, 0, 360, (140, 170, 220), -1)
    cv2.rectangle(img, (x, y + h // 5), (x + w, y + h // 2), haut, -1)
    cv2.rectangle(img, (x + w // 8, y + h // 2), (x + 7 * w // 8, y + h), bas, -1)
    img = np.clip(img.astype(np.float32) * lumiere + rng.normal(0, 6, img.shape), 0, 255)
    return img.astype(np.uint8), (x, y, w, h)


dossier = tempfile.mkdtemp()
lib = IdentityLibrary(dossier)
vrai, trouve = [], []
for k in range(400):
    i = int(rng.integers(0, 4))
    nom, haut, bas = PERSONNES[i]
    img, box = vue(haut, bas, rng.uniform(0.7, 1.25), int(rng.integers(90, 300)))
    pid = lib.observe(signature(img, box), position=(i * 5.0, 0.0), now=k * 0.2)
    if pid and nom and rng.random() < 0.15:          # parfois, le visage est vu et reconnu
        lib.link_face(pid, nom)
    if pid:
        vrai.append(i)
        trouve.append(pid)

# Chaque vraie personne doit correspondre à UNE seule identité, et inversement
paires = {(v, t) for v, t in zip(vrai, trouve)}
print(f'Identités créées : {len(lib.people)} (attendu : 4)')
print(f'Associations personne -> identité : {sorted(paires)}')
erreurs = sum(1 for v, t in zip(vrai, trouve)
              if t != max({t2 for v2, t2 in paires if v2 == v}, key=trouve.count))
print(f'Silhouettes reconnues : {len(trouve)} vues, {erreurs} erreur(s)')

# Clément change de veste (orange) : nouvelle silhouette... puis son visage est reconnu
for k in range(12):
    img, box = vue((30, 140, 240), (30, 30, 30), rng.uniform(0.8, 1.2), 200)
    pid = lib.observe(signature(img, box), now=200 + k * 0.2)
    if pid and k > 6:
        lib.link_face(pid, 'Clement')
for e in lib.pop_events():
    print('  événement :', e)
print('Bibliothèque finale :')
for ligne in lib.summary():
    print('  ', ligne)
lib.save()
lib2 = IdentityLibrary(dossier)
print(f'Rechargée depuis le disque : {len(lib2.people)} identités')
shutil.rmtree(dossier)
