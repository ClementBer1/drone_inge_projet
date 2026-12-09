#!/usr/bin/env python3
"""Correctif idempotent (apres alleger_station.py) : le cadrage de la carte sautait
toutes les ~2 s. set_extent() recadre la carte sur le brouillard ; avant l'allegement
il etait appele a chaque rafraichissement, apres seulement quand le brouillard changeait.
On le rappelle a chaque rafraichissement (c'est gratuit), seul le recalcul de l'image
reste limite aux changements."""
import shutil
import sys
from pathlib import Path

MARQUE = "# allegement2"
defaut = Path.home() / "drone_inge_projet/src/drone_basics/drone_basics/ui/ground_station.py"
f = Path(sys.argv[1]) if len(sys.argv) > 1 else defaut
if not f.exists():
    sys.exit(f"ERREUR : fichier introuvable : {f}")
src = f.read_text(encoding="utf-8")
if MARQUE in src:
    print("Correctif du brouillard deja applique, rien a faire.")
    sys.exit(0)
old = ("                self.fog.set_data(rgba)\n"
       "                self.fog.set_extent(extent)\n")
new = ("                self.fog.set_data(rgba)\n"
       "            self.fog.set_extent(extent)  # allegement2 : a chaque fois, comme avant\n")
if src.count(old) != 1:
    sys.exit("ERREUR : passage introuvable (alleger_station.py a-t-il ete applique ?). Fichier NON modifie.")
src = src.replace(old, new)
compile(src, str(f), "exec")
shutil.copy2(f, f.with_name(f.name + ".avant_brouillard"))
f.write_text(src, encoding="utf-8")
print(f"Correctif du brouillard applique a {f}")
