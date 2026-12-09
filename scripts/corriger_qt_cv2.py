#!/usr/bin/env python3
"""Correctif idempotent : l'OpenCV de pip impose ses plugins Qt (cv2/qt/plugins)
via QT_QPA_PLATFORM_PLUGIN_PATH, ce qui empeche le poste de pilotage de demarrer.
On retire ces variables juste avant la creation de QApplication."""
import shutil
import sys
from pathlib import Path

MARQUE = "# correctif-qt-cv2"
defaut = Path.home() / "drone_inge_projet/src/drone_basics/drone_basics/ui/ground_station.py"
fichier = Path(sys.argv[1]) if len(sys.argv) > 1 else defaut

if not fichier.exists():
    sys.exit(f"ERREUR : fichier introuvable : {fichier}")

lignes = fichier.read_text(encoding="utf-8").splitlines(keepends=True)
if any(MARQUE in l for l in lignes):
    print("Correctif deja applique, rien a faire.")
    sys.exit(0)

cible = None
for i, l in enumerate(lignes):
    s = l.strip()
    if "QApplication(" in s and not s.startswith(("import", "from", "#")):
        cible = i
        break
if cible is None:
    sys.exit("ERREUR : aucune ligne 'QApplication(' trouvee ; envoie-moi la sortie de : grep -n QApplication " + str(fichier))

retrait = lignes[cible][: len(lignes[cible]) - len(lignes[cible].lstrip())]
ajout = [
    f"{retrait}import os  {MARQUE}\n",
    f"{retrait}for _var in ('QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR'):  {MARQUE}\n",
    f"{retrait}    os.environ.pop(_var, None)  {MARQUE}\n",
]
shutil.copy2(fichier, fichier.with_name(fichier.name + ".avant_correctif"))
lignes[cible:cible] = ajout
fichier.write_text("".join(lignes), encoding="utf-8")
print(f"Correctif applique ligne {cible + 1} de {fichier}")
print("Sauvegarde : " + str(fichier.with_name(fichier.name + ".avant_correctif")))
