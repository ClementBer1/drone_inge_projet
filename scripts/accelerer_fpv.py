#!/usr/bin/env python3
"""Correctif idempotent : vue FPV fluide dans le poste de pilotage.

Le profil py-spy montre que le fil ROS de la station garde Python (le GIL) 82 % du temps.
Chaque fonction OpenCV de la vue FPV (redimensionner, convertir, dessiner un cadre, un
texte...) relâche puis reprend le GIL, et doit chaque fois attendre jusqu'à 5 ms que le
fil ROS le rende : 10 à 20 appels par image = 50 à 100 ms par image.
  1. on ramène ce délai de 5 ms à 0,5 ms (sys.setswitchinterval) ;
  2. on ne redessine la vue que si quelque chose a changé (nouvelle image, détections...) ;
  3. la MESURE indique en plus le nombre d'images NEUVES affichées par seconde."""
import shutil
import sys
from pathlib import Path

MARQUE = "# perf-fpv"
defaut = Path.home() / "drone_inge_projet/src/drone_basics/drone_basics/ui/ground_station.py"
f = Path(sys.argv[1]) if len(sys.argv) > 1 else defaut
if not f.exists():
    sys.exit(f"ERREUR : fichier introuvable : {f}")
src = f.read_text(encoding="utf-8")
if MARQUE in src:
    print("Correctif FPV deja applique, rien a faire.")
    sys.exit(0)
REMPLACEMENTS = [
    ("    rclpy.init(args=args)\n    data = MissionData(node_name='station_map')\n",
     "    import sys  # perf-fpv\n"
     "    sys.setswitchinterval(0.0005)  # perf-fpv : GIL rendu en 0,5 ms au lieu de 5 ms\n"
     "    rclpy.init(args=args)\n    data = MissionData(node_name='station_map')\n"),
    ("    def update_fpv(self):\n        img = self.fpv.render()\n",
     "    def update_fpv(self):\n"
     "        f = self.fpv  # perf-fpv : rien de neuf -> on ne redessine pas\n"
     "        key = (id(f.image), f.dets_time, f.idents_time, f.target_box_time, f.target_time,\n"
     "               f.drag_now, f.target_status, f.status, self.fpv_label.width(),\n"
     "               self.fpv_label.height())\n"
     "        if key == getattr(self, '_fpv_key', None):\n"
     "            return\n"
     "        self._fpv_key = key\n"
     "        if f.image is not getattr(self, '_fpv_img', None):\n"
     "            self._fpv_img = f.image\n"
     "            self._fpv_new = getattr(self, '_fpv_new', 0) + 1\n"
     "        img = self.fpv.render()\n"),
    ("        self.tele.get_logger().info('MESURE station | ' + ' | '.join(txt))\n",
     "        txt.append(f'images FPV neuves: {getattr(self, \"_fpv_new\", 0) / 10:.1f}/s')  # perf-fpv\n"
     "        self._fpv_new = 0\n"
     "        self.tele.get_logger().info('MESURE station | ' + ' | '.join(txt))\n"),
]
manquants = [i + 1 for i, (old, _) in enumerate(REMPLACEMENTS) if src.count(old) != 1]
if manquants:
    sys.exit(f"ERREUR : passage(s) {manquants} introuvable(s), fichier NON modifie.")
for old, new in REMPLACEMENTS:
    src = src.replace(old, new)
compile(src, str(f), "exec")
shutil.copy2(f, f.with_name(f.name + ".avant_perf_fpv"))
f.write_text(src, encoding="utf-8")
print(f"Correctif FPV applique a {f}")
