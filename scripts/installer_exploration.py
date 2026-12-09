"""Ajoute (une seule fois) les entrées 'explore_mission' et 'dashboard' dans setup.py."""
import os, re, shutil, sys

ENTREES = {'explore_mission': 'drone_basics.control.explore_mission:main',
           'dashboard': 'drone_basics.ui.dashboard:main'}
p = os.path.expanduser('~/drone_inge_projet/src/drone_basics/setup.py')
s = open(p).read()
m = re.search(r"^(\s*)'follow_person\s*=.*$", s, re.M)
if not m:
    print("ERREUR : ligne 'follow_person = ...' introuvable dans setup.py")
    sys.exit(1)
ajout = ''.join(f"\n{m.group(1)}'{k} = {v}'," for k, v in ENTREES.items()
                if not re.search(rf"'{k}\s*=", s))
if ajout:
    shutil.copy(p, p + '.avant_exploration')
    line = m.group(0) if m.group(0).rstrip().endswith(',') else m.group(0) + ','
    s = s.replace(m.group(0), line + ajout, 1)
    open(p, 'w').write(s)
for k in ENTREES:
    print(f"setup.py  {k:16s} {'OK' if re.search(rf'{k}\s*=', s) else 'MANQUANT'}")
