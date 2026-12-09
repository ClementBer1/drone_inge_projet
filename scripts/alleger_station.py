#!/usr/bin/env python3
"""Correctif idempotent : allege le poste de pilotage (ground_station.py).
 - carte redessinee 1 fois/s au lieu de 2 ;
 - brouillard recalcule seulement quand la carte vue change (uint8 au lieu de float) ;
 - mise en page 'constrained' figee apres 3 s (elle etait recalculee a chaque dessin) ;
 - mesure : toutes les 10 s, le journal donne le nombre d'images FPV affichees et
   le temps passe dans la vue FPV et dans la carte."""
import shutil
import sys
from pathlib import Path

MARQUE = "# allegement"
defaut = Path.home() / "drone_inge_projet/src/drone_basics/drone_basics/ui/ground_station.py"
f = Path(sys.argv[1]) if len(sys.argv) > 1 else defaut
if not f.exists():
    sys.exit(f"ERREUR : fichier introuvable : {f}")
src = f.read_text(encoding="utf-8")
if MARQUE in src:
    print("Allegement deja applique, rien a faire.")
    sys.exit(0)

REMPLACEMENTS = [
    # 1) minuteries : mesure + carte a 1 Hz + gel de la mise en page
    ("        self.t_fpv = QtCore.QTimer(self, timeout=self.update_fpv)\n",
     "        self._fog_key = None  # allegement\n"
     "        self._prof = {'update_fpv': [0, 0.0, 0], 'update_slow': [0, 0.0, 0]}  # allegement\n"
     "        for _n in self._prof:  # allegement\n"
     "            setattr(self, _n, self._timed(_n, getattr(self, _n)))  # allegement\n"
     "        self.t_prof = QtCore.QTimer(self, timeout=self.report_prof)  # allegement\n"
     "        self.t_prof.start(10000)  # allegement\n"
     "        QtCore.QTimer.singleShot(3000, self.freeze_layout)  # allegement\n"
     "        self.t_fpv = QtCore.QTimer(self, timeout=self.update_fpv)\n"),
    ("        self.t_map.start(500)",
     "        self.t_map.start(1000)  # allegement : 1 fois/s\n        pass"),
    # 2) nouvelles methodes
    ("    # ================= Carte =================\n",
     "    def _timed(self, name, fn):  # allegement\n"
     "        def wrapper():\n"
     "            t0 = time.perf_counter()\n"
     "            fn()\n"
     "            p = self._prof[name]\n"
     "            p[0] += 1\n"
     "            p[1] += time.perf_counter() - t0\n"
     "        return wrapper\n"
     "\n"
     "    def report_prof(self):  # allegement\n"
     "        txt = []\n"
     "        for name, p in self._prof.items():\n"
     "            n, t = p[0], p[1]\n"
     "            txt.append(f'{name}: {n / 10:.1f}/s, {1000 * t / max(n, 1):.0f} ms par appel')\n"
     "            p[0], p[1] = 0, 0.0\n"
     "        self.tele.get_logger().info('MESURE station | ' + ' | '.join(txt))\n"
     "\n"
     "    def freeze_layout(self):  # allegement\n"
     "        try:\n"
     "            self.canvas.draw()\n"
     "            self.fig.set_layout_engine('none')\n"
     "            self.tele.get_logger().info('Mise en page de la carte figee')\n"
     "        except Exception as e:\n"
     "            self.tele.get_logger().warn(f'freeze_layout impossible : {e}')\n"
     "\n"
     "    # ================= Carte =================\n"),
    # 3) brouillard : seulement si la carte vue a change
    ("            rgba = np.zeros(img.shape + (4,), dtype=float)\n"
     "            rgba[img == 0] = (0.06, 0.06, 0.09, 1.0)         # jamais vu : noir\n"
     "            rgba[img == 1] = (0.80, 0.80, 0.80, 1.0)         # déjà vu : gris clair\n"
     "            self.fog.set_data(rgba)\n"
     "            self.fog.set_extent(extent)\n",
     "            a = np.asarray(img)  # allegement\n"
     "            key = (a.shape, tuple(extent), hash(a.tobytes()))  # allegement\n"
     "            if key != self._fog_key:  # allegement : recalcul seulement si nouveau\n"
     "                self._fog_key = key\n"
     "                rgba = np.zeros(a.shape + (4,), dtype=np.uint8)\n"
     "                rgba[a == 0] = (15, 15, 23, 255)              # jamais vu : noir\n"
     "                rgba[a == 1] = (204, 204, 204, 255)           # déjà vu : gris clair\n"
     "                self.fog.set_data(rgba)\n"
     "                self.fog.set_extent(extent)\n"),
]
manquants = [i + 1 for i, (old, _) in enumerate(REMPLACEMENTS) if src.count(old) != 1]
if manquants:
    sys.exit(f"ERREUR : passage(s) {manquants} introuvable(s) ou en double, fichier NON modifie. "
             "Envoie-moi ground_station.py tel qu'il est.")
for old, new in REMPLACEMENTS:
    src = src.replace(old, new)
compile(src, str(f), "exec")
shutil.copy2(f, f.with_name(f.name + ".avant_allegement"))
f.write_text(src, encoding="utf-8")
print(f"Allegement applique a {f}")
print("Sauvegarde : " + str(f.with_name(f.name + ".avant_allegement")))
