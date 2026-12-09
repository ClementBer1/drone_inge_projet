"""Ajoute (une seule fois) les entrées setup.py et les nœuds du launch pour l'identification.
Sans danger si on le relance : ce qui est déjà présent n'est pas ajouté deux fois."""
import os, re, shutil, sys

PKG = os.path.expanduser('~/drone_inge_projet/src/drone_basics')
ok = True

# ---------- setup.py ----------
ENTREES = {
    'fast_mission': 'drone_basics.control.fast_mission:main',
    'goto_mission': 'drone_basics.control.goto_mission:main',
    'target_tracker': 'drone_basics.processors.target.target_tracker:main',
    'person_identifier': 'drone_basics.processors.identity.person_identifier:main',
    'identify_mission': 'drone_basics.control.identify_mission:main',
}
p = os.path.join(PKG, 'setup.py')
s = open(p).read()
m = re.search(r"^(\s*)'follow_person\s*=.*$", s, re.M)
if not m:
    print("ERREUR : ligne 'follow_person = ...' introuvable dans setup.py"); ok = False
else:
    ajout = ''.join(f"\n{m.group(1)}'{k} = {v}'," for k, v in ENTREES.items()
                    if not re.search(rf"'{k}\s*=", s))
    line = m.group(0) if m.group(0).rstrip().endswith(',') else m.group(0) + ','
    if ajout:
        shutil.copy(p, p + '.avant_identification')
        s = s.replace(m.group(0), line + ajout, 1)
        open(p, 'w').write(s)
    for k in ENTREES:
        print(f"setup.py  {k:18s} {'OK' if re.search(rf'{k}\s*=', s) else 'MANQUANT'}")

# ---------- drone.launch.py ----------
NOEUDS = [
    "('target_tracker', {}),",
    "('face_detector', {'image_topic': '/drone/camera/image_raw', 'publish_image': False}),",
    "('person_identifier', {}),",
]
p = os.path.join(PKG, 'launch', 'drone.launch.py')
s = open(p).read()
m = re.search(r"^(\s*)\('object_locator'.*$", s, re.M)
if not m:
    print("ERREUR : ligne ('object_locator', ...) introuvable dans drone.launch.py"); ok = False
else:
    ajout = ''.join(f"\n{m.group(1)}{n}" for n in NOEUDS if n.split(',')[0] not in s)
    if ajout:
        shutil.copy(p, p + '.avant_identification')
        line = m.group(0) if m.group(0).rstrip().endswith(',') else m.group(0) + ','
        s = s.replace(m.group(0), line + ajout, 1)
        open(p, 'w').write(s)
    for n in NOEUDS:
        name = n.split("'")[1]
        print(f"launch    {name:18s} {'OK' if repr(name) in s else 'MANQUANT'}")
sys.exit(0 if ok else 1)
