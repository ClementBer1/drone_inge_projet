#!/usr/bin/env python3
"""Correctif idempotent : Ctrl+clic sur la carte du poste de pilotage.
matplotlib ne connait la touche Ctrl que si la carte a le focus clavier ; sinon le
Ctrl+clic est pris pour un simple clic (= aller a ce point). On lit l'etat de Ctrl
directement dans Qt, et le point s'affiche tout de suite."""
import shutil
import sys
from pathlib import Path

MARQUE = "# correctif-ctrl"
defaut = Path.home() / "drone_inge_projet/src/drone_basics/drone_basics/ui/ground_station.py"
f = Path(sys.argv[1]) if len(sys.argv) > 1 else defaut
if not f.exists():
    sys.exit(f"ERREUR : fichier introuvable : {f}")
src = f.read_text(encoding="utf-8")
if MARQUE in src:
    print("Correctif Ctrl+clic deja applique, rien a faire.")
    sys.exit(0)
REMPLACEMENTS = [
    ("        ctrl = ev.key is not None and 'control' in ev.key\n",
     "        ctrl = bool(QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ControlModifier) \\\n"
     "            or (ev.key is not None and 'control' in ev.key)  # correctif-ctrl\n"),
    ("            self.pois.append((x, y))\n            self.publish_pois()\n",
     "            self.pois.append((x, y))\n            self.publish_pois()\n"
     "            self.draw_overlays()  # correctif-ctrl : affichage immediat\n"
     "            self.log_status(f'Point d\\'intérêt POI{len(self.pois)} ajouté')  # correctif-ctrl\n"),
]
manquants = [i + 1 for i, (old, _) in enumerate(REMPLACEMENTS) if src.count(old) != 1]
if manquants:
    sys.exit(f"ERREUR : passage(s) {manquants} introuvable(s), fichier NON modifie.")
for old, new in REMPLACEMENTS:
    src = src.replace(old, new)
compile(src, str(f), "exec")
shutil.copy2(f, f.with_name(f.name + ".avant_ctrl"))
f.write_text(src, encoding="utf-8")
print(f"Correctif Ctrl+clic applique a {f}")
