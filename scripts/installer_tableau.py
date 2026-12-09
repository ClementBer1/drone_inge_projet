"""Ajoute (une seule fois) l'entrée 'dashboard' dans setup.py."""
import os, re, shutil, sys

p = os.path.expanduser('~/drone_inge_projet/src/drone_basics/setup.py')
s = open(p).read()
if re.search(r"'dashboard\s*=", s):
    print('setup.py  dashboard  OK (déjà présent)')
    sys.exit(0)
m = re.search(r"^(\s*)'follow_person\s*=.*$", s, re.M)
if not m:
    print("ERREUR : ligne 'follow_person = ...' introuvable dans setup.py")
    sys.exit(1)
shutil.copy(p, p + '.avant_tableau')
line = m.group(0) if m.group(0).rstrip().endswith(',') else m.group(0) + ','
s = s.replace(m.group(0), line + f"\n{m.group(1)}'dashboard = drone_basics.ui.dashboard:main',", 1)
open(p, 'w').write(s)
print('setup.py  dashboard  OK (ajouté)')
