"""Fichiers propres à chaque drone (carte des obstacles, brouillard de guerre...).

En essaim, chaque drone tourne dans son espace de noms (/px4_1, /px4_2...) et
construit SA carte, dans SON repère (origine = son point de décollage). Ses fichiers
portent donc son nom :  carte_obstacles.npz  ->  carte_obstacles_px4_1.npz
Sans espace de noms (un seul drone), le nom ne change pas.
"""

import os


def drone_name(node):
    """Nom du drone d'après l'espace de noms du nœud ('' si un seul drone)."""
    return node.get_namespace().strip('/').replace('/', '_')


def per_drone_file(node, path):
    """Ajoute le nom du drone avant l'extension du fichier."""
    name = drone_name(node)
    if not name:
        return path
    base, ext = os.path.splitext(path)
    return f'{base}_{name}{ext}'
