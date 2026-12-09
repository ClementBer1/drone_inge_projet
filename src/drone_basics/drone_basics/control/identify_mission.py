"""Mission d'identification : aller voir chaque personne DE FACE pour capturer son visage.

Utilise person_identifier (silhouettes + visages, bibliothèque) :
    /people/identities_3d : id P003, nom (ou 'inconnu'), score = 1 si un visage est déjà relié

Déroulement :
  1. décollage à `altitude` ; recherche de personnes en tournant sur place (par pas) ;
  2. on choisit la personne la plus proche dont on n'a PAS encore le visage ;
  3. APPROCHE : on se place à `face_distance` d'elle, du côté où l'on se trouve, et on
     descend à `face_altitude` (à hauteur de visage), caméra pointée sur elle ;
  4. OBSERVATION : si le visage n'apparaît pas (elle nous tourne le dos), on fait le tour
     d'elle par pas de 45°, en s'arrêtant à chaque pas ; si elle marche, on se place
     DEVANT elle (dans le sens de sa marche) ;
  5. dès que person_identifier a relié un visage à sa silhouette : personne suivante ;
     après un tour complet sans visage, on abandonne cette personne ;
  6. plus personne à voir pendant `scan_time` secondes : bilan et atterrissage.
"""

import math

import numpy as np
from vision_msgs.msg import Detection3DArray

from drone_basics.control.avoidance import BLOQUE, BUT_DANS_OBSTACLE, Avoider
from drone_basics.control.waypoint_mission import State, WaypointMission, run_mission


class IdentifyMission(WaypointMission):
    def __init__(self):
        super().__init__(node_name='identify_mission')
        P = lambda name, default: self.declare_parameter(name, default).value
        self.altitude = P('altitude', 3.0)              # m : altitude des déplacements
        self.face_alt = P('face_altitude', 2.2)         # m : altitude pour voir les visages
        self.face_dist = P('face_distance', 3.5)        # m entre le drone et la personne
        self.step = math.radians(P('orbit_step_deg', 45.0))
        self.dwell = P('orbit_dwell', 3.0)              # s d'arrêt à chaque pas autour d'elle
        self.max_steps = int(P('orbit_max_steps', 8))   # 8 x 45° = un tour complet
        self.lookahead = P('lookahead', 2.5)
        self.scan_time = P('scan_time', 40.0)           # s sans personne nouvelle -> fin
        self.scan_step = math.radians(P('scan_step_deg', 50.0))
        self.scan_dwell = P('scan_dwell', 2.5)
        self.min_person_dist = P('min_person_distance', 2.5)  # m : jamais plus près de quiconque
        self.keep_out_sig = None

        self.waypoints = [(0.0, 0.0, self.altitude)]
        self.avoider = Avoider(self, lambda: None if self.home is None
                               else (self.home[:2], self.home[2] + self.altitude))
        self.people = {}            # id -> {'name', 'face', 'pos', 'vel', 't'}
        self.done = {}              # id -> 'visage' ou 'abandon'
        self.phase = 'montee'
        self.target = None
        self.k = 0                  # numéro du pas autour de la personne
        self.base_bearing = 0.0
        self.arrived_at = None
        self.scan_start = None
        self.last_new = None
        self.create_subscription(Detection3DArray, '/people/identities_3d', self.on_people, 10)

    # ---------- Les personnes connues ----------
    def on_people(self, msg):
        now = self.now_s()
        for d in msg.detections:
            if not d.results:
                continue
            pos = np.array([d.bbox.center.position.x, d.bbox.center.position.y])
            old = self.people.get(d.id)
            vel = np.zeros(2)
            if old is not None and now - old['t'] > 0.3:
                vel = 0.7 * old['vel'] + 0.3 * (pos - old['pos']) / (now - old['t'])
            elif old is not None:
                vel = old['vel']
            if old is None:
                self.last_new = now
            self.people[d.id] = {'name': d.results[0].hypothesis.class_id,
                                 'face': d.results[0].hypothesis.score > 0.5,
                                 'pos': pos, 'vel': vel, 't': now}

    def zf(self, alt):
        return self.home[2] + alt

    # ---------- La consigne ----------
    def publish_target(self):
        if self.state != State.MISSION:
            super().publish_target()
            return
        pos, now = self.position, self.now_s()
        if self.phase == 'montee':
            self.send_setpoint((self.home[0], self.home[1], self.zf(self.altitude)), self.yaw_ned)
            if abs(pos[2] - self.zf(self.altitude)) < 0.5:
                self.phase = 'choix'
            return

        if self.phase == 'choix':
            self.choose(now)
        if self.phase == 'recherche':
            self.scan(now, pos)
            return

        person = self.people.get(self.target)
        if person is None:
            self.phase = 'choix'
            return
        if person['face']:                                  # visage relié : réussite !
            self.finish(f'>>> Visage de {self.target} capturé '
                        f'({person["name"] if person["name"] != "inconnu" else "non reconnu"})',
                        'visage')
            return

        # Où se placer : devant elle si elle marche, sinon autour d'elle par pas de 45°
        p = person['pos']
        speed = float(np.linalg.norm(person['vel']))
        if speed > 0.4:
            bearing = math.atan2(person['vel'][1], person['vel'][0])     # devant elle
        else:
            bearing = self.base_bearing + self.k * self.step
        goal = p + self.face_dist * np.array([math.cos(bearing), math.sin(bearing)])
        near = math.dist(pos[:2], goal) < 0.8
        close = math.dist(pos[:2], p) < self.face_dist + 3.0
        z = self.zf(self.face_alt) if close else self.zf(self.altitude)

        if self.phase == 'approche' and near:
            self.phase, self.arrived_at = 'observation', now
            self.get_logger().info(f'Devant {self.target} : recherche du visage')
        if self.phase == 'observation':
            if not near:
                self.arrived_at = None
            elif self.arrived_at is None:
                self.arrived_at = now
            elif now - self.arrived_at > self.dwell and speed <= 0.4:
                self.k += 1                                  # pas suivant autour d'elle
                self.arrived_at = None
                if self.k >= self.max_steps:
                    self.finish(f'Tour complet de {self.target} sans voir son visage : abandon',
                                'abandon')
                    return

        self.update_keep_out()
        state, target = self.avoider.compute(pos[:2], tuple(goal))
        sp = (pos[0], pos[1]) if state in (BLOQUE, BUT_DANS_OBSTACLE) \
            else Avoider.carrot(pos, target, self.lookahead)
        z = self.avoider.altitude_ahead(pos, tuple(goal), floor=z)   # 2,5D : obstacles
        self.yaw_ned = self.yaw_ned_towards(p[0] - pos[0], p[1] - pos[1])   # caméra sur elle
        self.send_setpoint((sp[0], sp[1], z), self.yaw_ned)

    def update_keep_out(self):
        """Personne n'est survolé ni frôlé : un cercle interdit autour de chacun."""
        g = self.avoider.grid
        if g is None:
            return
        circles = [(float(q['pos'][0]), float(q['pos'][1]), self.min_person_dist)
                   for q in self.people.values()]
        sig = [tuple(round(c / 0.3) for c in circle[:2]) for circle in circles]
        if sig != self.keep_out_sig:                   # seulement si quelqu'un a bougé
            self.keep_out_sig = sig
            g.set_keep_out(circles)

    def choose(self, now):
        todo = [(math.dist(self.position[:2], q['pos']), pid) for pid, q in self.people.items()
                if pid not in self.done and not q['face']]
        if not todo:
            if self.scan_start is None:
                self.scan_start, self.scan_center = now, self.yaw_ned
                self.hold = self.position[:2]
                self.get_logger().info('Personne à identifier pour l\'instant : recherche')
            self.phase = 'recherche'
            return
        _, self.target = min(todo)
        q = self.people[self.target]
        v = np.asarray(self.position[:2]) - q['pos']
        self.base_bearing = math.atan2(v[1], v[0])           # on commence du côté où l'on est
        self.k, self.arrived_at, self.scan_start = 0, None, None
        self.phase = 'approche'
        self.get_logger().info(f'>>> Direction {self.target} '
                               f'({q["name"]}) à {math.dist(self.position[:2], q["pos"]):.0f} m')

    def scan(self, now, pos):
        """Recherche de nouvelles personnes : rotation par pas, sur place."""
        k = int((now - self.scan_start) / self.scan_dwell)
        self.yaw_ned = math.remainder(self.scan_center + k * self.scan_step, 2 * math.pi)
        self.send_setpoint((self.hold[0], self.hold[1], self.zf(self.altitude)), self.yaw_ned)
        if any(pid not in self.done and not q['face'] for pid, q in self.people.items()):
            self.phase = 'choix'
        elif now - max(self.scan_start, self.last_new or 0) > self.scan_time:
            self.report()
            self.land()

    def finish(self, text, result):
        self.get_logger().info(text)
        self.done[self.target] = result
        self.target, self.phase = None, 'choix'

    def follow_waypoints(self):
        pass                                                 # la fin est gérée par scan()

    def report(self):
        self.get_logger().info('===== Bilan de l\'identification =====')
        for pid, q in sorted(self.people.items()):
            state = 'visage vu' if q['face'] else self.done.get(pid, 'non traité')
            self.get_logger().info(f'   {pid}  {q["name"]:12s} {state:12s} '
                                   f'en x={q["pos"][0]:.1f} y={q["pos"][1]:.1f}')

    def mission_path(self):
        goal = self.people[self.target]['pos'] if self.target in self.people else self.position[:2]
        return self.avoider.path(self.position, tuple(goal))


def main(args=None):
    run_mission(IdentifyMission, args)


if __name__ == '__main__':
    main()
