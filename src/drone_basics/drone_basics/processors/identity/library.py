"""Bibliothèque des personnes : relier SILHOUETTES et VISAGES (sans ROS, testable seul).

Chaque personne rencontrée devient une "identité" (P001, P002...) qui regroupe :
    - plusieurs signatures de silhouette (vue de face, de dos, de côté...) ;
    - les visages vus sur cette silhouette, et le NOM reconnu (vote sur plusieurs vues) ;
    - une photo du corps, des photos du visage, la dernière position connue.

Le lien se fait quand, sur la même image, un visage apparaît dans le haut du cadre d'une
silhouette : ce visage APPARTIENT à cette silhouette. Ensuite, la silhouette seule suffit à
retrouver le nom, même de dos ou de loin.

Si un même nom se retrouve sur deux identités (par exemple la même personne vue avec et sans
manteau), les deux identités sont FUSIONNÉES.

Stockage : ~/drone_inge_projet/identites/
    index.json            noms, dates, positions, votes
    P001/silhouettes.npy  signatures
    P001/corps.jpg, P001/visage_000.jpg ...
"""
import json
import os
import shutil
import time
from collections import Counter

import cv2
import numpy as np

try:
    from drone_basics.processors.identity.silhouette import similarity
except ImportError:                                # test lancé seul, depuis ce dossier
    from silhouette import similarity

LIBRARY_DIR = os.path.expanduser('~/drone_inge_projet/identites')
UNKNOWN = 'inconnu'


class IdentityLibrary:
    def __init__(self, folder=LIBRARY_DIR, match_threshold=0.70, new_threshold=0.60,
                 confirm_views=5, max_signatures=40, name_votes=2):
        self.folder = folder
        self.match_threshold = match_threshold    # au-dessus : c'est une personne connue
        self.new_threshold = new_threshold        # en dessous : c'est peut-être quelqu'un de nouveau
        self.confirm_views = confirm_views        # vues nécessaires avant de créer une identité
        self.max_signatures = max_signatures
        self.name_votes = name_votes              # visages reconnus nécessaires pour nommer
        self.people = {}                          # id -> dict
        self.pending = []                         # silhouettes pas encore confirmées
        self.next_number = 1
        self.events = []                          # messages à afficher (créations, noms...)
        self.load()

    # ---------- Silhouettes ----------
    def match(self, sig):
        """Identité la plus ressemblante : (id, ressemblance), ou (None, 0)."""
        best, best_s = None, 0.0
        for pid, p in self.people.items():
            s = max(similarity(sig, ref) for ref in p['signatures'])
            if s > best_s:
                best, best_s = pid, s
        return best, best_s

    def observe(self, sig, position=None, body_crop=None, now=None):
        """Une silhouette vue sur une image -> id de l'identité (ou None si pas encore sûr)."""
        now = time.time() if now is None else now
        pid, s = self.match(sig)
        if pid is not None and s >= self.match_threshold:
            p = self.people[pid]
            p['last_seen'], p['views'] = now, p['views'] + 1
            if position is not None:
                p['position'] = [float(c) for c in position[:2]]
            # On garde des vues variées (face, dos, côté...) : seulement si un peu différente
            if s < 0.9 and len(p['signatures']) < self.max_signatures:
                p['signatures'].append(sig)
            return pid
        if pid is not None and s > self.new_threshold:
            return None                           # zone grise : on ne décide pas
        # Peut-être quelqu'un de nouveau : il faut le revoir plusieurs fois avant de le créer
        for cand in self.pending:
            if similarity(sig, cand['sig']) >= self.match_threshold:
                cand['count'] += 1
                cand['last'] = now
                if cand['count'] >= self.confirm_views:
                    self.pending.remove(cand)
                    return self.create(sig, position, body_crop, now)
                return None
        self.pending = [c for c in self.pending if now - c['last'] < 10.0]
        self.pending.append({'sig': sig, 'count': 1, 'last': now})
        return None

    def create(self, sig, position, body_crop, now):
        pid = f'P{self.next_number:03d}'
        self.next_number += 1
        self.people[pid] = {'name': UNKNOWN, 'votes': Counter(), 'signatures': [sig],
                            'created': now, 'last_seen': now, 'views': 1, 'faces': 0,
                            'position': [float(c) for c in position[:2]] if position is not None else None}
        if body_crop is not None:
            self._write(pid, 'corps.jpg', body_crop)
        self.events.append(f'Nouvelle personne : {pid}')
        return pid

    # ---------- Visages ----------
    def link_face(self, pid, face_name, face_crop=None):
        """Un visage a été vu DANS la silhouette pid. face_name : nom reconnu, ou 'inconnu'."""
        if pid not in self.people:
            return pid
        p = self.people[pid]
        p['faces'] += 1
        if face_crop is not None and p['faces'] <= 10:
            self._write(pid, f'visage_{p["faces"] - 1:03d}.jpg', face_crop)
        if face_name and face_name not in (UNKNOWN, 'face'):
            p['votes'][face_name] += 1
            name, n = p['votes'].most_common(1)[0]
            if n >= self.name_votes and p['name'] != name:
                # Le même nom sur une autre identité ? c'est la même personne : on fusionne
                other = next((q for q, o in self.people.items() if q != pid and o['name'] == name), None)
                if other is not None:
                    return self.merge(other, pid)
                p['name'] = name
                self.events.append(f'{pid} identifié : {name}')
        return pid

    def merge(self, keep, drop):
        """Deux identités sont la même personne : on garde `keep` et on y verse `drop`."""
        a, b = self.people[keep], self.people.pop(drop)
        a['signatures'] = (a['signatures'] + b['signatures'])[-self.max_signatures:]
        a['votes'] += b['votes']
        a['views'] += b['views']
        a['faces'] += b['faces']
        a['last_seen'] = max(a['last_seen'], b['last_seen'])
        if b['position'] is not None and b['last_seen'] >= a['last_seen']:
            a['position'] = b['position']
        src = os.path.join(self.folder, drop)
        if os.path.isdir(src):
            dst = os.path.join(self.folder, keep)
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                if f.endswith('.jpg'):
                    shutil.move(os.path.join(src, f), os.path.join(dst, f'{drop}_{f}'))
            shutil.rmtree(src, ignore_errors=True)
        self.events.append(f'{drop} et {keep} sont la même personne ({a["name"]}) : fusion')
        return keep

    def label(self, pid):
        p = self.people.get(pid)
        if p is None:
            return '?'
        return pid if p['name'] == UNKNOWN else f'{pid} {p["name"]}'

    def has_face(self, pid):
        return pid in self.people and self.people[pid]['faces'] > 0

    def pop_events(self):
        ev, self.events = self.events, []
        return ev

    # ---------- Sauvegarde ----------
    def _write(self, pid, name, img):
        d = os.path.join(self.folder, pid)
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, name), img)

    def save(self):
        os.makedirs(self.folder, exist_ok=True)
        index = {}
        for pid, p in self.people.items():
            d = os.path.join(self.folder, pid)
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, 'silhouettes.npy'), np.array(p['signatures']))
            index[pid] = {k: (dict(v) if k == 'votes' else v) for k, v in p.items()
                          if k != 'signatures'}
        with open(os.path.join(self.folder, 'index.json'), 'w') as f:
            json.dump({'next_number': self.next_number, 'people': index}, f, indent=2,
                      ensure_ascii=False)

    def load(self):
        f = os.path.join(self.folder, 'index.json')
        if not os.path.exists(f):
            return
        data = json.load(open(f))
        self.next_number = data.get('next_number', 1)
        for pid, p in data['people'].items():
            sig_file = os.path.join(self.folder, pid, 'silhouettes.npy')
            if not os.path.exists(sig_file):
                continue
            p['signatures'] = list(np.load(sig_file))
            p['votes'] = Counter(p.get('votes', {}))
            self.people[pid] = p

    def summary(self):
        lines = []
        for pid, p in sorted(self.people.items()):
            pos = p['position']
            where = f'en x={pos[0]:.1f} y={pos[1]:.1f}' if pos else ''
            face = f'{p["faces"]} visage(s)' if p['faces'] else 'visage jamais vu'
            lines.append(f'{pid}  {p["name"]:12s} {face:18s} {p["views"]:4d} vues  {where}')
        return lines
