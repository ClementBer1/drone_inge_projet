"""Gestionnaire de missions : UN seul programme, toutes les missions, changement EN VOL.

Le poste de pilotage (ui/ground_station.py) envoie des ordres ; le drone enchaîne les
missions sans se poser : il passe d'une mission à l'autre depuis là où il est.

Missions (topic mission/request, texte JSON {"mission": nom, ...réglages}) :
  goto       Aller à un point        : mode RAPIDE sur carte connue, PRUDENT dans l'inconnu
  patrol     Patrouille point(s) d'intérêt : orbite autour de chaque point, l'un après l'autre
  perimeter  Patrouille périmètre auto : ronde autour d'une forme qui contient tous les points
  search     Fouille autonome        : exploration par frontières d'une zone
  find       Trouve et suis          : explore jusqu'à trouver la personne, puis la suit
  inspect    Inspecte                : tours d'un objet ou d'une personne connus, à 2 altitudes
  home       Retour à la base        : rentre (mode rapide si possible) et atterrit
  land       Atterrissage d'urgence  : se pose immédiatement, là où il est
Ordres courts (mission/command) : 'stop' (stationnaire), 'home', 'land'.

Fouille (search, find) : réglage `zone` = [xmin, xmax, ymin, ymax] dans le repère du drone
(la station au sol découpe une zone entre les drones) ; sinon carré de `size` autour du départ.

Cartes partagées (essaim) : la base renvoie à chaque drone, autour de lui, les obstacles
(carte/partagee, hauteurs) et les zones déjà vues (carte/vue_partagee) par TOUTE la flotte.
Le drone les évite et ne refouille pas ce que les autres ont déjà vu.

Liaison radio (essaim, paramètre link_timeout > 0) : la radio publie radio/sol à chaque
message reçu du sol. Sans nouvelles du sol pendant link_timeout secondes en vol, le drone
abandonne sa mission et revient vers la base ; dès que la liaison revient, il s'arrête en
stationnaire et attend les ordres.

Points d'intérêt = points cliqués sur la carte (mission/pois) + personnes trouvées.
Sécurité permanente : jamais à moins de `min_person_distance` d'une personne.
Brouillard de guerre : ce que la caméra a vu est mémorisé (mission/explored) et
enregistré à l'atterrissage avec la carte des obstacles (repris au vol suivant).
"""

import json
import math
import os

import numpy as np
from geometry_msgs.msg import PointStamped, PolygonStamped
from nav_msgs.msg import OccupancyGrid, Path
from px4_msgs.msg import TrajectorySetpoint
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Header, String
from vision_msgs.msg import Detection3DArray

from drone_basics.comm.codes import decode_heights
from drone_basics.common.drone_files import per_drone_file
from drone_basics.control.avoidance import BLOQUE, BUT_DANS_OBSTACLE, Avoider
from drone_basics.control.exploration import ExplorationMap
from drone_basics.control.navigator import ARRIVE, ECHEC, Navigator
from drone_basics.control.shapes import circle_points, perimeter
from drone_basics.control.waypoint_mission import (State, WaypointMission, enu_to_ned,
                                                   run_mission)

FOG_FILE = os.path.expanduser('~/drone_inge_projet/maps/brouillard.npz')
TITLES = {'goto': 'Aller à un point', 'patrol': 'Patrouille point(s) d\'intérêt',
          'perimeter': 'Patrouille périmètre auto', 'search': 'Fouille autonome',
          'find': 'Trouve et suis', 'inspect': 'Inspecte', 'home': 'Retour à la base',
          'hold': 'Stationnaire', 'seek_link': 'Liaison perdue : retour vers la base'}
RADIUS_BY_CLASS = {'person': 4.0, 'car': 6.0, 'truck': 8.0, 'vehicle': 6.0}


def enu_yaw(yaw_ned):
    return math.pi / 2 - yaw_ned


# =====================================================================================
#  Les missions (« comportements »). Chacune reçoit le gestionnaire m et ses réglages p.
# =====================================================================================
class Behavior:
    key = ''

    def __init__(self, m, p):
        self.m, self.p = m, p
        self.done = False             # True : mission terminée -> stationnaire
        self.text = ''                # état affiché
        self.alt = float(p.get('altitude', m.default_alt))
        m.cruise_alt = self.alt

    def step(self, now, dt):
        pass

    def stop(self):
        pass

    def path(self):
        return self.m.nav.path()

    def shape(self):
        return None                   # contour affiché sur la carte (points absolus)

    def target(self):
        return None                   # point suivi / observé (viseur FPV)


class Hold(Behavior):
    key = 'hold'

    def __init__(self, m, p):
        super().__init__(m, p)
        pos = m.position
        self.point = (pos[0], pos[1], max(pos[2], m.home[2] + 1.5))
        self.text = 'en vol stationnaire'
        m.nav.stop()

    def step(self, now, dt):
        self.m.send_setpoint(self.point, self.m.yaw_ned)

    def path(self):
        return [tuple(self.m.position[:2])]


class Goto(Behavior):
    key = 'goto'

    def __init__(self, m, p):
        super().__init__(m, p)
        self.set_goal((float(p['x']), float(p['y'])))

    def set_goal(self, goal):
        self.goal, self.arrived = goal, False
        self.m.nav.set_goal(goal, self.m.zf(self.alt))
        self.text = f'vers ({goal[0]:.0f}, {goal[1]:.0f})'

    def step(self, now, dt):
        m = self.m
        if self.arrived:
            m.send_setpoint((*self.goal, m.zf(self.alt)), m.yaw_ned)
            return
        r = m.nav.step(now, dt)
        d = math.dist(m.position[:2], self.goal)
        self.text = f'vers ({self.goal[0]:.0f}, {self.goal[1]:.0f}), {d:.0f} m, mode {m.nav.mode}'
        if r == ARRIVE:
            self.arrived, self.text = True, 'arrivé : en attente'
            m.get_logger().info('>>> Destination atteinte')
        elif r == ECHEC:
            m.get_logger().warning('Destination inaccessible : stationnaire')
            self.done = True


class Home(Goto):
    key = 'home'

    def __init__(self, m, p):
        p = dict(p, x=m.home[0], y=m.home[1])
        super().__init__(m, p)

    def step(self, now, dt):
        m = self.m
        r = m.nav.step(now, dt)
        self.text = f'retour, {math.dist(m.position[:2], self.goal):.0f} m, mode {m.nav.mode}'
        if r in (ARRIVE, ECHEC):
            m.get_logger().info('>>> Au-dessus de la base : atterrissage' if r == ARRIVE
                                else 'Retour impossible : atterrissage sur place')
            m.land()


class SeekLink(Goto):
    """Liaison radio perdue : on revient vers la base (sans atterrir) pour la retrouver."""
    key = 'seek_link'

    def __init__(self, m, p):
        p = dict(p, x=m.home[0], y=m.home[1], altitude=m.cruise_alt)
        super().__init__(m, p)


class Orbit:
    """Tourner autour d'un centre (qui peut bouger), caméra vers le centre, avec évitement."""

    def __init__(self, m, radius, z, speed, direction):
        self.m, self.r, self.z, self.v, self.dir = m, radius, z, speed, direction
        self.theta, self.turned = None, 0.0

    def step(self, center, dt):
        m, pos = self.m, self.m.position
        if self.theta is None:
            self.theta = math.atan2(pos[1] - center[1], pos[0] - center[0])
        on_circle = abs(math.dist(pos[:2], center) - self.r) < 2.0
        if on_circle:                                  # on n'avance que si l'on suit
            d = self.dir * self.v / self.r * dt
            self.theta += d
            self.turned += abs(d)
        lead = self.theta + self.dir * min(1.2, 3.0 / self.r)
        aim = (center[0] + self.r * math.cos(lead), center[1] + self.r * math.sin(lead))
        state, target = m.avoider.compute(pos[:2], aim)
        if state == BUT_DANS_OBSTACLE or (state == BLOQUE and m.avoider.stuck_for() > 4.0):
            self.theta += self.dir * 0.15              # arc inaccessible : on le saute
            self.turned += 0.15
            m.avoider.reset()
            sp = pos[:2]
        elif state == BLOQUE:
            sp = pos[:2]
        else:
            sp = Avoider.carrot(pos, target, 3.0)
        m.yaw_ned = m.yaw_ned_towards(center[0] - pos[0], center[1] - pos[1])
        z = m.avoider.altitude_ahead(pos, aim, floor=self.z)
        m.send_setpoint((sp[0], sp[1], z), m.yaw_ned)

    def entry(self, center):
        """Point du cercle le plus proche du drone (pour y entrer)."""
        pos = self.m.position
        a = math.atan2(pos[1] - center[1], pos[0] - center[0])
        return (center[0] + self.r * math.cos(a), center[1] + self.r * math.sin(a))


class Patrol(Behavior):
    """Orbite autour de chaque point d'intérêt, l'un après l'autre, en boucle."""
    key = 'patrol'

    def __init__(self, m, p):
        super().__init__(m, p)
        self.radius = float(p.get('radius', 8.0))
        self.turns = float(p.get('turns', 1.0))       # tours par point (0 = sans fin)
        self.speed = float(p.get('speed', 2.0))
        self.dir = -1 if p.get('direction', 'horaire') == 'horaire' else 1
        self.i, self.phase, self.orbit, self.key_now = 0, 'approche', None, None

    def step(self, now, dt):
        m = self.m
        pois = m.pois()
        if not pois:
            self.text = 'aucun point d\'intérêt : clique sur la carte (Ctrl+clic)'
            m.send_setpoint((*m.position[:2], m.zf(self.alt)), m.yaw_ned)
            return
        self.i %= len(pois)
        key, center = pois[self.i]
        if key != self.key_now:                       # nouveau point : on s'en approche
            self.key_now, self.phase = key, 'approche'
            self.orbit = Orbit(m, self.radius, m.zf(self.alt), self.speed, self.dir)
        if self.phase == 'approche':
            m.nav.set_goal(self.orbit.entry(center), m.zf(self.alt), radius=2.0, look_at=center)
            r = m.nav.step(now, dt)
            self.text = f'vers {key} ({self.i + 1}/{len(pois)})'
            if r == ARRIVE or math.dist(m.position[:2], center) < self.radius + 1.0:
                self.phase = 'orbite'
            elif r == ECHEC:
                self.i += 1
            return
        self.orbit.step(center, dt)
        tours = self.orbit.turned / (2 * math.pi)
        self.text = (f'orbite {key} ({self.i + 1}/{len(pois)}), tour {tours:.1f}'
                     + (f'/{self.turns:.0f}' if self.turns > 0 else ''))
        if self.turns > 0 and tours >= self.turns and len(pois) > 1:
            self.i += 1

    def shape(self):
        pois = self.m.pois()
        if not pois:
            return None
        return circle_points(pois[self.i % len(pois)][1], self.radius)

    def target(self):
        pois = self.m.pois()
        return pois[self.i % len(pois)][1] if pois else None

    def path(self):
        return self.m.nav.path() if self.phase == 'approche' else [tuple(self.m.position[:2])]


class Perimeter(Behavior):
    """Ronde autour d'une forme qui contient tous les points d'intérêt (+ marge)."""
    key = 'perimeter'

    def __init__(self, m, p):
        super().__init__(m, p)
        self.margin = float(p.get('margin', 8.0))
        self.turns = float(p.get('turns', 0.0))       # 0 = sans fin
        self.speed = float(p.get('speed', 2.5))
        self.dir = -1 if p.get('direction', 'horaire') == 'horaire' else 1
        self.camera = p.get('camera', 'avant')         # 'avant' ou 'interieur'
        self.ring, self.sig, self.next_update = None, None, 0.0
        self.phase, self.idx, self.progress = 'approche', None, 0.0

    def update_ring(self, now):
        if now < self.next_update and self.ring is not None:
            return
        self.next_update = now + 3.0
        pts = [c for _, c in self.m.pois()]
        sig = [(round(x), round(y)) for x, y in pts]
        if sig != self.sig:
            self.sig = sig
            self.ring = perimeter(pts, self.margin) if pts else None
            self.idx = None

    def step(self, now, dt):
        m, pos = self.m, self.m.position
        self.update_ring(now)
        if not self.ring:
            self.text = 'aucun point d\'intérêt : clique sur la carte (Ctrl+clic)'
            m.send_setpoint((*pos[:2], m.zf(self.alt)), m.yaw_ned)
            return
        ring = np.array(self.ring)
        n = len(ring)
        near = int(np.argmin(np.hypot(ring[:, 0] - pos[0], ring[:, 1] - pos[1])))
        if self.phase == 'approche':
            m.nav.set_goal(tuple(ring[near]), m.zf(self.alt), radius=2.0)
            r = m.nav.step(now, dt)
            self.text = 'vers le périmètre'
            if r == ARRIVE or math.dist(pos[:2], ring[near]) < 2.0:
                self.phase, self.idx = 'ronde', near
            return
        if self.idx is None:
            self.idx = near
        # On avance le long du contour : le point visé est `lookahead` devant
        if math.dist(pos[:2], ring[self.idx % n]) < 3.0:
            step = max(1, int(round(self.speed * dt / 0.5 * 2)))     # points de 0,5 m
            self.idx += self.dir * step
            self.progress += step / n
        aim = tuple(ring[(self.idx + self.dir * 6) % n])            # 3 m devant
        state, target = m.avoider.compute(pos[:2], aim)
        if state == BUT_DANS_OBSTACLE or (state == BLOQUE and m.avoider.stuck_for() > 4.0):
            self.idx += self.dir * 4                   # morceau inaccessible : on le saute
            m.avoider.reset()
            sp = pos[:2]
        elif state == BLOQUE:
            sp = pos[:2]
        else:
            sp = Avoider.carrot(pos, target, 2.0 + self.speed)
        if self.camera == 'interieur':
            c = ring.mean(axis=0)
            m.yaw_ned = m.yaw_ned_towards(c[0] - pos[0], c[1] - pos[1])
        elif math.dist(sp, pos[:2]) > 0.8:
            m.yaw_ned = m.yaw_ned_towards(sp[0] - pos[0], sp[1] - pos[1])
        z = m.avoider.altitude_ahead(pos, aim, floor=m.zf(self.alt))
        m.send_setpoint((sp[0], sp[1], z), m.yaw_ned)
        self.text = (f'ronde : tour {self.progress:.1f}'
                     + (f'/{self.turns:.0f}' if self.turns > 0 else '')
                     + f', {len(self.sig)} point(s) d\'intérêt')
        if self.turns > 0 and self.progress >= self.turns:
            m.get_logger().info('>>> Ronde terminée')
            self.done = True

    def shape(self):
        return self.ring

    def path(self):
        return self.m.nav.path() if self.phase == 'approche' else [tuple(self.m.position[:2])]


class Search(Behavior):
    """Fouille autonome : de frontière en frontière (voir exploration.py)."""
    key = 'search'

    def __init__(self, m, p):
        super().__init__(m, p)
        zone = p.get('zone')                           # (xmin, xmax, ymin, ymax) imposée
        if zone is not None and len(zone) == 4 and zone[0] < zone[1] and zone[2] < zone[3]:
            self.rect = tuple(float(v) for v in zone)  # ex. : part d'une zone partagée
        else:
            h = float(p.get('size', 30.0))             # demi-côté de la zone, autour du départ
            hx, hy = m.home[:2]
            self.rect = (hx - h, hx + h, hy - h, hy + h)
        m.emap.set_zone(self.rect)
        self.min_gain, self.gain_r = 6.0, 5.0
        self.phase, self.goal, self.n = 'spin', None, 0
        self.start_spin(m.now_s())

    def start_spin(self, now):
        self.phase, self.spin_t0, self.yaw0 = 'spin', now, self.m.yaw_ned
        p = self.m.position
        self.spin_pos = (p[0], p[1], max(p[2], self.m.zf(self.alt)))

    def step(self, now, dt):
        m = self.m
        cover = f'{100 * m.emap.coverage():.0f} % vu'
        if self.phase == 'spin':
            k = int((now - self.spin_t0) / 1.2)
            if k * math.pi / 2 >= 2 * math.pi:
                self.phase = 'choix'
            else:
                m.yaw_ned = math.remainder(self.yaw0 + k * math.pi / 2, 2 * math.pi)
                m.send_setpoint(self.spin_pos, m.yaw_ned)
                self.text = f'tour d\'horizon | {cover}'
                return
        if self.phase == 'choix':
            best = m.emap.best_goal(m.position[:2], m.avoider.grid.blocked, self.gain_r,
                                    self.min_gain)
            if best is None:
                m.get_logger().info(f'>>> Fouille terminée : {cover}')
                self.done = True
                return
            self.goal, self.phase, self.n = best[:2], 'vol', self.n + 1
            self.t_goal = now
            self.timeout = math.dist(m.position[:2], self.goal) / 0.5 + 20.0
            m.nav.set_goal(self.goal, m.zf(self.alt), radius=1.5)
            self.next_check = now + 1.0
        if now >= self.next_check:
            self.next_check = now + 1.0
            if m.emap.gain_at(*self.goal, self.gain_r, m.avoider.grid.blocked) < self.min_gain / 2:
                self.phase = 'choix'
                return
            if now - self.t_goal > self.timeout:
                m.emap.blacklist.append(self.goal)
                self.phase = 'choix'
                return
        r = m.nav.step(now, dt)
        self.text = f'frontière {self.n}, mode {m.nav.mode} | {cover}'
        if r == ARRIVE:
            self.start_spin(now)
        elif r == ECHEC:
            m.emap.blacklist.append(self.goal)
            self.phase = 'choix'

    def stop(self):
        self.m.emap.set_zone(None)

    def shape(self):
        x0, x1, y0, y1 = self.rect
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def path(self):
        return self.m.nav.path() if self.phase == 'vol' else [tuple(self.m.position[:2])]


class FindFollow(Behavior):
    """Cherche une personne (nom, identifiant Pxxx, ou '*' = n'importe qui), puis la suit."""
    key = 'find'

    def __init__(self, m, p):
        super().__init__(m, p)
        self.who = str(p.get('who', '*')).strip()
        self.dist = float(p.get('distance', 6.0))
        self.search = Search(m, p)
        self.phase = 'recherche'
        self.tpos, self.tvel, self.tlast, self.lost_t = None, np.zeros(2), -1e9, None

    def matches(self, pid, info):
        if self.who in ('*', ''):
            return True
        return self.who.lower() in (pid.lower(), info['name'].lower())

    def update_track(self, now):
        m = self.m
        seen = None
        for pid, info in m.people.items():            # identités (person_identifier)
            if now - info['t'] < 1.5 and self.matches(pid, info):
                if self.tpos is None or math.dist(info['pos'], self.tpos) < 6.0:
                    seen = np.array(info['pos'])
                    break
        if now - m.dets_t < 0.5 and m.dets:          # détections image par image
            dets = np.array(m.dets)
            if self.tpos is not None and now - self.tlast < 4.0:
                pred = self.tpos + self.tvel * min(now - self.tlast, 2.0)
                d = np.hypot(dets[:, 0] - pred[0], dets[:, 1] - pred[1])
                if d.min() < 2.5:
                    seen = dets[int(np.argmin(d))]
            elif seen is None and self.who in ('*', ''):
                p = np.array(m.position[:2])
                seen = dets[int(np.argmin(np.hypot(*(dets - p).T)))]
        if seen is not None:
            if self.tpos is not None and now - self.tlast < 2.0:
                dtt = max(now - self.tlast, 0.05)
                self.tvel = 0.7 * self.tvel + 0.3 * (seen - self.tpos) / dtt
            else:
                self.tvel = np.zeros(2)
            self.tpos, self.tlast = np.array(seen, dtype=float), now

    def step(self, now, dt):
        m = self.m
        self.update_track(now)
        fresh = now - self.tlast < 3.0
        if self.phase == 'recherche':
            if fresh:
                m.get_logger().info(f'>>> {self.who} trouvé(e) en ({self.tpos[0]:.0f}, '
                                    f'{self.tpos[1]:.0f}) : suivi')
                self.phase = 'suivi'
            else:
                if not self.search.done:
                    self.search.step(now, dt)
                else:
                    m.send_setpoint((*m.position[:2], m.zf(self.alt)), m.yaw_ned)
                self.text = f'recherche de {self.who} : {self.search.text}'
                return
        if self.phase == 'suivi' and not fresh:
            m.get_logger().warning(f'{self.who} perdu(e) de vue : vers sa dernière position')
            self.phase, self.lost_t = 'perdu', now
        if self.phase == 'perdu':
            if fresh:
                self.phase = 'suivi'
            elif now - self.lost_t > 25.0:
                m.get_logger().warning(f'{self.who} introuvable : reprise de la recherche')
                self.phase, self.search = 'recherche', Search(m, self.p)
                return
            else:
                # Elle a continué à marcher : on vise là où elle devrait être maintenant
                guess = self.tpos + self.tvel * min(now - self.lost_t + 1.0, 8.0)
                st = m.go_careful(guess, m.zf(self.alt), stop_at=2.0)
                if st == 'arrivé':                        # tour d'horizon sur place
                    m.yaw_ned = math.remainder(m.yaw_ned + 0.6 * dt, 2 * math.pi)
                self.text = f'{self.who} perdu(e) depuis {now - self.lost_t:.0f} s'
                return
        # Suivi : se placer à `dist` de la personne, de notre côté, caméra sur elle
        pos = np.array(m.position[:2])
        ahead = self.tpos + self.tvel * 1.0               # là où elle sera dans 1 s
        away = pos - ahead
        n = np.linalg.norm(away)
        goal = ahead + (away / n if n > 0.1 else np.array([1.0, 0.0])) * self.dist
        n = np.linalg.norm(pos - self.tpos)
        m.go_careful(tuple(goal), m.zf(self.alt), look_at=tuple(self.tpos))
        self.text = f'suivi de {self.who} à {n:.1f} m'

    def stop(self):
        self.search.stop()

    def target(self):
        return tuple(self.tpos) if self.tpos is not None and self.phase != 'recherche' else None

    def shape(self):
        return self.search.shape() if self.phase == 'recherche' else None

    def path(self):
        if self.phase == 'recherche':
            return self.search.path()
        return self.m.avoider.path(self.m.position, self.m.last_goal or self.m.position[:2])


class Inspect(Behavior):
    """Un tour complet d'un objet connu, à deux altitudes, caméra toujours sur lui."""
    key = 'inspect'

    def __init__(self, m, p):
        super().__init__(m, p)
        self.spec = p.get('target', '')
        found = m.lookup(self.spec)
        if found is None:
            m.get_logger().warning(f'Objet « {self.spec} » inconnu')
            self.done, self.center, cls = True, m.position[:2], ''
        else:
            self.center, cls = found
        r = float(p.get('radius', 0.0))
        self.radius = r if r > 0 else RADIUS_BY_CLASS.get(cls, 5.0)
        self.levels = [float(p.get('alt_low', 2.5)), float(p.get('alt_high', 6.0))]
        m.cruise_alt = min(self.levels)
        self.speed = float(p.get('speed', 1.5))
        self.k, self.phase, self.orbit = 0, 'approche', None

    def step(self, now, dt):
        m = self.m
        if self.done:
            return
        found = m.lookup(self.spec)
        if found is not None:
            self.center = found[0]
        z = m.zf(self.levels[self.k])
        if self.orbit is None:
            self.orbit = Orbit(m, self.radius, z, self.speed, 1)
        if self.phase == 'approche':
            m.nav.set_goal(self.orbit.entry(self.center), z, radius=1.5, look_at=self.center)
            r = m.nav.step(now, dt)
            self.text = f'approche de {self.spec}'
            if r == ARRIVE or math.dist(m.position[:2], self.center) < self.radius + 1.0:
                self.phase = 'tour'
            elif r == ECHEC:
                self.done = True
            return
        self.orbit.step(self.center, dt)
        turned = self.orbit.turned / (2 * math.pi)
        self.text = (f'inspection de {self.spec} : niveau {self.k + 1}/{len(self.levels)} '
                     f'({self.levels[self.k]:.1f} m), {100 * min(turned, 1):.0f} %')
        if turned >= 1.0:
            self.k += 1
            if self.k >= len(self.levels):
                m.get_logger().info(f'>>> Inspection de {self.spec} terminée')
                self.done = True
            else:
                self.orbit = Orbit(m, self.radius, m.zf(self.levels[self.k]), self.speed, 1)
                self.orbit.theta = math.atan2(m.position[1] - self.center[1],
                                              m.position[0] - self.center[0])

    def shape(self):
        return circle_points(self.center, self.radius)

    def target(self):
        return tuple(self.center)

    def path(self):
        return self.m.nav.path() if self.phase == 'approche' else [tuple(self.m.position[:2])]


BEHAVIORS = {b.key: b for b in (Hold, Goto, Home, Patrol, Perimeter, Search, FindFollow,
                                Inspect, SeekLink)}


# =====================================================================================
#  Le gestionnaire : décollage, choix de la mission, sécurité, brouillard, affichage
# =====================================================================================
class MissionManager(WaypointMission):
    def __init__(self):
        super().__init__(node_name='mission_manager')
        P = lambda name, default: self.declare_parameter(name, default).value
        self.default_alt = P('altitude', 4.0)
        self.cruise_alt = self.default_alt
        self.max_range = P('max_range', 80.0)          # m : destinations refusées au-delà
        self.min_person = P('min_person_distance', 2.5)
        self.view_range = P('view_range', 10.0)
        self.hfov = P('camera_hfov_deg', 70.0)
        self.waypoints = [(0.0, 0.0, self.default_alt)]

        self.avoider = Avoider(self, lambda: None if self.home is None
                               else (self.home[:2], self.home[2] + self.cruise_alt))
        self.fog_file = per_drone_file(self, FOG_FILE)   # un brouillard par drone en essaim
        if P('load_map', True) and self.avoider.load_map():
            self.get_logger().info(f'Carte des obstacles chargée ({self.avoider.map_file})')
        self.nav = Navigator(self, v_max=P('max_speed', 8.0), a_max=P('max_accel', 4.0),
                             a_lat=P('max_lateral_accel', 4.0), lookahead=P('lookahead', 3.0),
                             stuck_timeout=P('stuck_timeout', 10.0))
        self.emap = None
        self.behavior = None
        self.pending = None           # mission demandée au sol : lancée après le décollage
        self.go = False               # True : décollage autorisé
        self.takeoff_xy = None
        self.climbing = False
        self.last_tick = None
        self.last_goal = None
        self.people = {}              # identités : id -> {name, face, pos, t}
        self.dets, self.dets_t = [], -1e9      # personnes vues à l'instant
        self.objects = {}             # id -> (classe, (x, y))
        self.clicked = None           # (x, y, t) : cible désignée dans la vue FPV
        self.user_pois = []           # points d'intérêt cliqués
        self.keep_sig = None
        self.tick = 0
        # Liaison radio avec le sol (0 = pas de surveillance : drone seul, sans radio simulée)
        self.link_timeout = float(P('link_timeout', 0.0))
        self.last_link = None         # instant du dernier message reçu du sol
        self.link_lost = False

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, 'mission/request', self.on_request, 10)
        self.create_subscription(String, 'mission/command', self.on_command, 10)
        self.create_subscription(PointStamped, 'mission/goto', self.on_goto, 10)
        self.create_subscription(Path, 'mission/pois', self.on_pois, latched)
        self.create_subscription(Detection3DArray, 'people/identities_3d', self.on_people, 10)
        self.create_subscription(Detection3DArray, 'drone/detections_3d', self.on_dets, 10)
        self.create_subscription(Detection3DArray, 'drone/objects', self.on_objects, 10)
        self.create_subscription(Detection3DArray, 'target/detections_3d', self.on_clicked, 10)
        self.create_subscription(Header, 'radio/sol', self.on_link, 10)
        self.create_subscription(OccupancyGrid, 'carte/partagee', self.on_shared_obstacles,
                                 latched)
        self.create_subscription(OccupancyGrid, 'carte/vue_partagee', self.on_shared_seen,
                                 latched)
        self.explored_pub = self.create_publisher(OccupancyGrid, 'mission/explored', latched)
        self.create_timer(0.05, self.control_loop)     # 20 consignes par seconde
        self.create_timer(1.0, self.publish_explored)
        self.create_timer(0.5, self.update_keep_out)
        self.get_logger().info('Gestionnaire de missions prêt : choisis une mission dans le '
                               'poste de pilotage')

    # ---------- Outils pour les missions ----------
    def zf(self, alt):
        return self.home[2] + alt

    def send_full(self, p, v, a, yaw_ned):
        msg = TrajectorySetpoint()
        msg.position = [float(c) for c in enu_to_ned(p)]
        msg.velocity = [float(c) for c in enu_to_ned(v)]
        msg.acceleration = [float(c) for c in enu_to_ned(a)]
        msg.yaw = float(yaw_ned)
        msg.timestamp = self.now_us()
        self.setpoint_pub.publish(msg)

    def go_careful(self, goal, z, look_at=None, stop_at=0.0):
        """Aller vers un but qui bouge (suivi) : évitement direct, sans mode rapide."""
        pos = self.position
        self.last_goal = tuple(goal)
        if look_at is not None:                          # caméra sur la cible, même à l'arrêt
            self.yaw_ned = self.yaw_ned_towards(look_at[0] - pos[0], look_at[1] - pos[1])
        if math.dist(pos[:2], goal) < max(1.0, stop_at):
            self.send_setpoint((pos[0], pos[1], z), self.yaw_ned)
            return 'arrivé'
        state, target = self.avoider.compute(pos[:2], tuple(goal))
        if state == BUT_DANS_OBSTACLE:
            free = self.avoider.grid.nearest_free(*goal, max_radius=5.0)
            state, target = (BLOQUE, None) if free is None \
                else self.avoider.compute(pos[:2], free)
        sp = pos[:2] if state in (BLOQUE, BUT_DANS_OBSTACLE) \
            else Avoider.carrot(pos, target, 3.0)
        if look_at is not None:
            self.yaw_ned = self.yaw_ned_towards(look_at[0] - pos[0], look_at[1] - pos[1])
        elif math.dist(sp, pos[:2]) > 0.8:
            self.yaw_ned = self.yaw_ned_towards(sp[0] - pos[0], sp[1] - pos[1])
        zz = self.avoider.altitude_ahead(pos, tuple(goal), floor=z)
        self.send_setpoint((sp[0], sp[1], zz), self.yaw_ned)
        return 'en route'

    def pois(self):
        """Points d'intérêt : cliqués, puis personnes vues ces 2 dernières minutes."""
        now = self.now_s()
        out = [(f'POI{i + 1}', p) for i, p in enumerate(self.user_pois)]
        people = [(pid, tuple(info['pos'])) for pid, info in sorted(self.people.items())
                  if now - info['t'] < 120.0]
        if not people:                                 # sans person_identifier
            people = [(oid, pos) for oid, (cls, pos) in sorted(self.objects.items())
                      if cls == 'person']
        return out + people

    def lookup(self, spec):
        """Position et classe d'un objet connu : 'Pxxx', 'POIn', un id d'objet, ou 'cible'."""
        if spec == 'cible' and self.clicked is not None:
            return self.clicked[:2], 'objet'
        if spec in self.people:
            return tuple(self.people[spec]['pos']), 'person'
        if spec in self.objects:
            cls, pos = self.objects[spec]
            return pos, cls
        for key, pos in self.pois():
            if key == spec:
                return pos, 'poi'
        return None

    # ---------- Réception ----------
    def on_people(self, msg):
        now = self.now_s()
        for d in msg.detections:
            if d.results:
                h = d.results[0].hypothesis
                self.people[d.id] = {'name': h.class_id, 'face': h.score > 0.5, 't': now,
                                     'pos': (d.bbox.center.position.x, d.bbox.center.position.y)}

    def on_dets(self, msg):
        self.dets = [(d.bbox.center.position.x, d.bbox.center.position.y)
                     for d in msg.detections
                     if d.results and d.results[0].hypothesis.class_id == 'person']
        self.dets_t = self.now_s()

    def on_objects(self, msg):
        self.objects = {d.id: (d.results[0].hypothesis.class_id,
                               (d.bbox.center.position.x, d.bbox.center.position.y))
                        for d in msg.detections if d.results}

    def on_clicked(self, msg):
        if msg.detections:
            c = msg.detections[0].bbox.center.position
            self.clicked = (c.x, c.y, self.now_s())

    # ---------- Cartes partagées par la base ----------
    @staticmethod
    def grid_of(msg):
        a = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        o = msg.info.origin.position
        return a, (o.x, o.y), msg.info.resolution

    def on_shared_obstacles(self, msg):
        if not self.avoider.ensure_ready():
            return
        codes, origin, res = self.grid_of(msg)
        try:
            if self.avoider.grid.set_external(origin, res, decode_heights(codes)):
                n = int((codes >= 0).sum())
                self.get_logger().info(f'Carte partagée reçue : {n} case(s) d\'obstacle '
                                       'connues de la flotte', throttle_duration_sec=20.0)
        except ValueError as e:
            self.get_logger().warning(f'Carte partagée ignorée : {e}', throttle_duration_sec=30.0)

    def on_shared_seen(self, msg):
        self.ensure_fog()
        if self.emap is None:
            return
        seen, origin, res = self.grid_of(msg)
        try:
            new = self.emap.merge_seen(seen >= 0, origin, res)
        except ValueError as e:
            self.get_logger().warning(f'Zones vues ignorées : {e}', throttle_duration_sec=30.0)
            return
        if new:
            self.get_logger().info(f'Zones vues par la flotte : +{new * self.emap.res ** 2:.0f} m²',
                                   throttle_duration_sec=20.0)

    # ---------- Liaison radio avec le sol ----------
    def on_link(self, msg):
        self.last_link = self.now_s()
        if self.link_lost:
            self.link_lost = False
            self.get_logger().info('>>> Liaison radio retrouvée : stationnaire, en attente des ordres')
            if isinstance(self.behavior, SeekLink):
                self.start_behavior({'mission': 'hold'})

    def check_link(self):
        """En vol, sans nouvelles du sol depuis link_timeout s : retour vers la base."""
        if self.link_timeout <= 0 or self.state != State.MISSION or self.climbing:
            return
        now = self.now_s()
        if self.last_link is None:
            self.last_link = now                     # on compte à partir du décollage
        if not self.link_lost and now - self.last_link > self.link_timeout:
            self.link_lost = True
            self.get_logger().warning(f'>>> Liaison radio perdue depuis {self.link_timeout:.0f} s'
                                      ' : retour vers la base pour la retrouver')
            self.start_behavior({'mission': 'seek_link'})

    def on_pois(self, msg):
        self.user_pois = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.get_logger().info(f'{len(self.user_pois)} point(s) d\'intérêt cliqué(s)')

    def on_goto(self, msg):
        self.request({'mission': 'goto', 'x': msg.point.x, 'y': msg.point.y})

    def on_command(self, msg):
        if msg.data in ('land', 'stop', 'home'):
            self.request({'mission': {'stop': 'hold'}.get(msg.data, msg.data)})

    def on_request(self, msg):
        try:
            req = json.loads(msg.data)
        except ValueError:
            self.get_logger().error(f'Ordre illisible : {msg.data}')
            return
        self.request(req)

    def request(self, req):
        name = req.get('mission')
        if name == 'land':
            self.get_logger().warning('>>> ATTERRISSAGE D\'URGENCE')
            self.end_behavior()
            if self.state in (State.PREPARE, State.ARMING, State.MISSION):
                self.land()
            self.go, self.pending = False, None
            return
        if name not in BEHAVIORS:
            self.get_logger().error(f'Mission inconnue : {name}')
            return
        if name == 'goto' and self.home is not None:
            try:
                req['x'], req['y'] = float(req['x']), float(req['y'])
            except (KeyError, TypeError, ValueError):
                self.get_logger().error('Aller à un point : destination manquante')
                return
            if math.dist((req['x'], req['y']), self.home[:2]) > self.max_range:
                self.get_logger().warning(f'Destination refusée : à plus de '
                                          f'{self.max_range:.0f} m de la base')
                return
            if isinstance(self.behavior, Goto) and not isinstance(self.behavior, Home):
                self.behavior.set_goal((float(req['x']), float(req['y'])))
                return
        if self.state == State.MISSION and not self.climbing:
            self.start_behavior(req)
        elif self.state in (State.WAIT_ODOM, State.PREPARE, State.ARMING) or self.climbing:
            if name in ('hold', 'home') and not self.go:
                return
            self.pending, self.go = req, True
            self.get_logger().info(f'>>> {TITLES[name]} : décollage')
        else:
            self.get_logger().warning('Atterrissage en cours : ordre ignoré')

    def start_behavior(self, req):
        self.end_behavior()
        try:
            self.behavior = BEHAVIORS[req['mission']](self, req)
        except (KeyError, ValueError, TypeError) as e:
            self.get_logger().error(f'Réglages invalides ({e}) : stationnaire')
            self.behavior = Hold(self, {})
        self.get_logger().info(f'>>> Mission : {TITLES[self.behavior.key]}')
        self.publish_status()

    def end_behavior(self):
        if self.behavior is not None:
            self.behavior.stop()
        self.behavior = None
        self.nav.stop()
        self.cruise_alt = self.default_alt

    # ---------- Machine à états : on attend un ordre au sol, on ne s'arrête jamais ----------
    def loop(self):
        if self.state == State.WAIT_ODOM and self.home is not None and not self.go:
            self.counter += 1
            if self.counter % 10 == 1:
                self.publish_status()
            return                                   # au sol, moteurs coupés : on attend
        if self.state == State.DONE:
            self.counter += 1
            if self.counter >= 20:                   # posé : prêt pour une nouvelle mission
                self.save_memory()
                self.go, self.pending = False, None
                self.set_state(State.WAIT_ODOM)
            return
        if self.state == State.PREPARE and self.counter == 0:
            self.takeoff_xy = self.position[:2]
        self.check_link()
        super().loop()

    def set_state(self, state):
        if state == State.MISSION:
            self.climbing = True                     # on monte, puis la mission démarre
        super().set_state(state)

    def publish_target(self):
        if self.state != State.MISSION:
            xy = self.takeoff_xy or self.home[:2]
            self.send_setpoint((xy[0], xy[1], self.position[2] if self.state == State.LANDING
                                else self.home[2]), self.yaw_ned)

    def follow_waypoints(self):
        pass

    def land(self):
        self.end_behavior()
        self.climbing = False
        super().land()

    # ---------- La boucle de pilotage, 20 fois par seconde ----------
    def control_loop(self):
        if self.position is None or self.home is None:
            return
        self.ensure_fog()
        self.tick += 1
        if self.emap is not None and self.tick % 2 == 0 and self.position[2] > self.home[2] + 1.0:
            self.emap.mark_view(self.position[0], self.position[1], enu_yaw(self.yaw_ned),
                                self.avoider.grid.occupied())
        if self.state != State.MISSION:
            self.last_tick = None
            return
        now = self.now_s()
        dt = 0.0 if self.last_tick is None else min(now - self.last_tick, 0.2)
        self.last_tick = now
        if self.climbing:
            alt = float((self.pending or {}).get('altitude', self.default_alt))
            if self.pending and self.pending.get('mission') == 'inspect':
                alt = float(self.pending.get('alt_low', 2.5))
            xy = self.takeoff_xy or self.home[:2]
            self.send_setpoint((xy[0], xy[1], self.zf(alt)), self.yaw_ned)
            if abs(self.position[2] - self.zf(alt)) < 0.5:
                self.climbing = False
                self.start_behavior(self.pending or {'mission': 'hold'})
                self.pending = None
            return
        if self.behavior is None:
            self.behavior = Hold(self, {})
        self.behavior.step(now, dt)
        if self.behavior is not None and self.behavior.done and self.state == State.MISSION:
            self.get_logger().info('Mission terminée : stationnaire (choisis la suivante)')
            self.start_behavior({'mission': 'hold'})
        target = self.behavior.target() if self.behavior is not None else None
        if target is not None and self.tick % 4 == 0:
            self.publish_mission_target(target[0], target[1], self.home[2])

    # ---------- Sécurité : distance minimale aux personnes ----------
    def update_keep_out(self):
        g = self.avoider.grid
        if g is None:
            return
        now = self.now_s()
        pts = [info['pos'] for info in self.people.values() if now - info['t'] < 10.0]
        if now - self.dets_t < 1.0:
            pts += self.dets
        circles = [(float(x), float(y), self.min_person) for x, y in pts]
        sig = sorted((round(x / 0.5), round(y / 0.5)) for x, y, _ in circles)
        if sig != self.keep_sig:
            self.keep_sig = sig
            g.set_keep_out(circles)

    # ---------- Brouillard de guerre ----------
    def ensure_fog(self):
        if self.emap is None and self.avoider.ensure_ready():
            g = self.avoider.grid
            self.emap = ExplorationMap(g.origin, g.n, g.res, (-1e9, 1e9, -1e9, 1e9),
                                       self.view_range, self.hfov)
            if self.emap.load(self.fog_file):
                self.get_logger().info(f'Brouillard repris du vol précédent : '
                                       f'{int(self.emap.seen.sum() * g.res ** 2)} m² déjà vus')

    def publish_explored(self):
        if self.emap is None:
            return
        e, f = self.emap, 2                           # cases de 1 m : largement suffisant
        c = e.coarse(f)
        msg = OccupancyGrid()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(e.res * f)
        msg.info.width = msg.info.height = c.shape[0]
        msg.info.origin.position.x, msg.info.origin.position.y = e.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = np.where(c, 0, -1).astype(np.int8).ravel().tolist()
        self.explored_pub.publish(msg)

    def save_memory(self):
        saved = self.avoider.save_map()
        if self.emap is not None:
            os.makedirs(os.path.dirname(self.fog_file), exist_ok=True)
            self.emap.save(self.fog_file)
        if saved:
            self.get_logger().info('Carte et brouillard enregistrés pour le prochain vol')

    def destroy_node(self):
        self.save_memory()
        super().destroy_node()

    # ---------- Affichage (carte, poste de pilotage) ----------
    def publish_status(self):
        if self.state == State.WAIT_ODOM and self.home is None:
            text = 'WAIT_ODOM | pas de position du drone : décollage impossible (PX4 relié ?)'
        elif self.state == State.WAIT_ODOM:
            text = 'WAIT_ODOM | au sol : choisis une mission'
        elif self.state == State.MISSION and self.climbing:
            text = 'MISSION | décollage'
        elif self.state == State.MISSION and self.behavior is not None:
            text = f'MISSION | {TITLES[self.behavior.key]} | {self.behavior.text}'
        else:
            text = f'{self.state.name} |'
        self.status_pub.publish(String(data=text))

    def publish_mission_info(self):
        self.publish_status()
        if self.home is None:
            return
        shape = self.behavior.shape() if self.behavior is not None else None
        hx, hy, _ = self.home
        self.zone = [(x - hx, y - hy) for x, y in shape] if shape else None
        super().publish_mission_info()
        if not shape:                                 # effacer l'ancien contour affiché
            empty = PolygonStamped()
            empty.header.frame_id = 'odom'
            self.zone_pub.publish(empty)

    def mission_path(self):
        if self.behavior is None or self.climbing:
            return [tuple(self.position[:2])]
        return self.behavior.path()

    def current_target(self):
        return (*self.position[:2], self.zf(self.cruise_alt))


def main(args=None):
    run_mission(MissionManager, args)


if __name__ == '__main__':
    main()
