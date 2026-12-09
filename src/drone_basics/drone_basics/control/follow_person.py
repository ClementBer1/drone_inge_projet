"""Mission de suivi de personne : le drone choisit une personne et la suit.

Héritage et composition :
  WaypointMission : armement, offboard, décollage, atterrissage, carte 2D
  + MultiTracker  : sait qui est qui d'une image à l'autre (tracking.py)
  + Avoider       : évite les obstacles sur le chemin (avoidance.py)

Déroulement :
  1. décollage à `altitude` au-dessus du point de départ ;
  2. RECHERCHE : le drone tourne sur lui-même jusqu'à voir une personne ;
  3. VERROUILLAGE : après 1 s d'observation, il choisit la personne la plus proche ;
  4. SUIVI : il se place à `follow_distance` derrière elle (ou garde son angle si elle
     est immobile), la caméra toujours tournée vers elle, en évitant les obstacles.
     Quand elle tourne, le drone ne coupe pas en diagonale : il glisse sur un cercle
     autour d'elle (jamais plus de 20° à la fois), pour ne jamais la dépasser ni passer
     à côté d'elle, et la caméra vise là où elle sera dans un instant ;
  5. CIBLE PERDUE (cachée par un obstacle, sortie du champ) :
       a. POURSUITE : il continue vers là où elle devrait être (dernière position vue +
          vitesse x temps), la caméra pointée sur ce point ;
       b. BALAYAGE : arrivé là, il balaie d'abord autour de la direction où elle allait,
          puis fait des tours complets, plus vite qu'avant ;
     au bout de `lost_timeout` s, ou après `duration` s de mission, il atterrit.

Entrées en plus : /drone/detections_3d (personnes vues à chaque image, object_locator)

Peut aussi suivre N'IMPORTE QUEL objet désigné au clic dans la vue FPV :
    detections_topic: /target/detections_3d    (publié par target_tracker)
    target_class: cible
    scan_when_idle: false                      (on attend le clic au lieu de tourner)
voir config/follow_cible.yaml.
"""

import math

import numpy as np
from rclpy.time import Time
from vision_msgs.msg import Detection3DArray

from drone_basics.control.avoidance import BLOQUE, BUT_DANS_OBSTACLE, Avoider
from drone_basics.control.tracking import MultiTracker
from drone_basics.control.waypoint_mission import State, WaypointMission, run_mission


class FollowPerson(WaypointMission):
    def __init__(self):
        super().__init__(node_name='follow_person')
        P = lambda name, default: self.declare_parameter(name, default).value
        self.altitude = P('altitude', 4.0)                # m au-dessus du départ
        self.distance = P('follow_distance', 6.0)         # m entre le drone et la personne
        self.lookahead = P('lookahead', 4.0)              # m : distance de la carotte
        self.duration = P('duration', 180.0)              # s : durée max du suivi
        self.lost_after = P('lost_after', 3.0)            # s sans la voir -> perdue
        self.lost_timeout = P('lost_timeout', 20.0)       # s perdue -> atterrissage
        self.reacquire = P('reacquire_radius', 5.0)       # m : rayon initial pour la retrouver
        # Recherche par "pas" : tourner de scan_step degrés, s'arrêter, regarder, recommencer.
        # (En rotation continue, l'image est floue et object_locator ignore les détections.)
        self.scan_step = math.radians(P('scan_step_deg', 50.0))
        self.scan_dwell = P('scan_dwell', 2.5)            # s par position (rotation + arrêt)
        self.max_arc = math.radians(P('max_arc_deg', 20.0))  # ° : glissement max autour d'elle
        self.min_distance = P('min_distance', 4.0)        # m : jamais plus près
        self.yaw_lead = P('yaw_lead', 0.5)                # s : la caméra vise un peu en avance
        self.chase_time = P('chase_time', 6.0)            # s : durée max de la poursuite
        self.lock_delay = P('lock_delay', 1.0)            # s d'observation avant de choisir

        # Un seul waypoint : le point de décollage, à l'altitude de suivi
        self.waypoints = [(0.0, 0.0, self.altitude)]
        self.tracker = MultiTracker(gate=P('gate', 2.0))
        self.avoider = Avoider(self, self.avoidance_reference)

        self.target_id = None        # numéro de la piste suivie
        self.last_target = None      # position estimée de la cible perdue (x, y)
        self.last_seen = None        # (position, vitesse, date) de la dernière observation
        self.first_seen = None       # date de la première personne confirmée
        self.lost_since = None
        self.others = []             # autres personnes connues au moment de la perte
        self.mission_start = None
        self.hold = None             # point de stationnement en recherche
        self.goal_xy = None
        self.sp_xy = None
        self.scan_start, self.scan_center = None, 0.0
        self.scanning = False
        # D'où viennent les cibles, et lesquelles suivre (personnes, ou objet cliqué)
        topic = P('detections_topic', '/drone/detections_3d')
        self.target_class = P('target_class', 'person')
        self.scan_when_idle = P('scan_when_idle', True)   # false : attendre sans tourner
        self.create_subscription(Detection3DArray, topic, self.on_detections, 10)
        self.get_logger().info(f'Suivi : classe « {self.target_class} » sur {topic}')

    def avoidance_reference(self):
        if self.home is None:
            return None
        return self.home[:2], self.home[2] + self.altitude

    def flight_z(self):
        return self.home[2] + self.altitude

    # ---------- Qui est qui : le suivi multi-cibles ----------
    def on_detections(self, msg):
        if self.state != State.MISSION or self.position is None:
            return
        t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        people = [(d.bbox.center.position.x, d.bbox.center.position.y)
                  for d in msg.detections
                  if d.results and d.results[0].hypothesis.class_id == self.target_class]
        self.tracker.update(t, np.array(people) if people else np.empty((0, 2)))

        if self.target_id is None:
            self.choose_target(t)

    def choose_target(self, t):
        # Seules les personnes vues à l'instant comptent (pas une piste périmée)
        confirmed = self.tracker.confirmed(t=t, max_age=0.5)
        if not confirmed:
            return
        if self.last_target is not None:
            # On a perdu la cible. On ne reprend qu'une personne :
            #  - proche de sa dernière position (le rayon grandit avec le temps : 1,5 m/s au plus)
            #  - qui n'est pas une des AUTRES personnes connues au moment de la perte
            radius = self.reacquire + 1.5 * (t - self.lost_since if self.lost_since else 0.0)
            best, best_d = None, radius
            for tid, tr in confirmed.items():
                if any(np.linalg.norm(tr.pos - o) < 1.5 for o in self.others):
                    continue
                d = np.linalg.norm(tr.pos - self.last_target)
                if d < best_d:
                    best, best_d = tid, d
            if best is not None:
                self.lock(best, 'Cible retrouvée')
            return
        if self.first_seen is None:
            self.first_seen = t
        if t - self.first_seen >= self.lock_delay:
            self.lock(self.tracker.nearest(self.position[:2], t=t, max_age=0.5),
                      'Cible verrouillée')

    def lock(self, tid, text):
        self.target_id = tid
        self.lost_since = None
        self.hold, self.last_seen, self.scanning = None, None, False
        p = self.tracker.tracks[tid].pos
        self.get_logger().info(f'>>> {text} : personne n°{tid} en x={p[0]:.1f} y={p[1]:.1f}')

    def target_track(self, now):
        """La piste suivie si elle est vue récemment, sinon None."""
        tr = self.tracker.tracks.get(self.target_id)
        if tr is None or now - tr.last_seen > self.lost_after:
            return None
        return tr

    # ---------- Fin de mission ----------
    def follow_waypoints(self):
        """Remplace le parcours de waypoints : ici, on surveille la durée et la cible."""
        now = self.now_s()
        if self.mission_start is None:
            self.mission_start = now
        if now - self.mission_start > self.duration:
            self.get_logger().info(f'Durée de suivi écoulée ({self.duration:.0f} s) : atterrissage')
            self.land()
            return
        self.check_lost(now)
        if self.lost_since is not None and now - self.lost_since > self.lost_timeout:
            self.get_logger().warning(f'Cible introuvable depuis {self.lost_timeout:.0f} s : '
                                      f'atterrissage')
            self.land()

    # ---------- La consigne envoyée à PX4 ----------
    def check_lost(self, now):
        """La cible suivie n'a pas été vue depuis lost_after secondes : elle est perdue."""
        if self.target_id is None or self.target_track(now) is not None:
            return
        tr = self.tracker.tracks.get(self.target_id)
        if tr is not None:
            # On mémorise la dernière observation : position, vitesse, date
            self.last_seen = (tr.pos.copy(), tr.vel.copy(), tr.last_seen)
            self.last_target = self.predicted_lost(now)
        self.others = [o.pos.copy() for k, o in self.tracker.confirmed().items()
                       if k != self.target_id]
        self.lost_since, self.scanning, self.hold = now, False, None
        self.get_logger().warning('Cible perdue : poursuite vers sa position estimée')
        self.target_id = None

    def predicted_lost(self, now):
        """Où devrait être la cible perdue : dernière position vue + vitesse x temps."""
        if self.last_seen is None:
            return self.last_target
        pos, vel, t = self.last_seen
        return pos + vel * min(now - t, self.chase_time)

    def publish_target(self):
        if self.state != State.MISSION:
            super().publish_target()
            return
        now, pos, z = self.now_s(), self.position, self.flight_z()
        self.check_lost(now)
        tr = self.target_track(now) if self.target_id is not None else None

        if tr is None and self.lost_since is not None and self.last_seen is not None:
            self.search_lost(now, pos, z)
            return
        if tr is None:
            # RECHERCHE INITIALE : on reste au-dessus du départ et on tourne sur soi-même
            if self.hold is None:
                start = self.mission_start is not None
                self.hold = pos[:2] if start else self.current_target()[:2]
                self.scan_start, self.scan_center = now, self.yaw_ned
            if self.scan_when_idle:
                self.yaw_ned = self.scan_heading(now, full_turns_only=True)
            self.goal_xy = tuple(self.hold)
            self.send_setpoint((self.hold[0], self.hold[1], self.safe_z(pos, self.hold, z)),
                               self.yaw_ned)
            return

        # SUIVI
        self.hold, self.last_seen = None, None
        person = tr.predict(now)
        self.last_target = person
        goal = self.follow_point(pos, person, tr.vel)
        self.go_towards(pos, goal, z)
        # La caméra vise là où la personne sera dans `yaw_lead` secondes
        aim = person + tr.vel * self.yaw_lead
        self.yaw_ned = self.yaw_ned_towards(aim[0] - pos[0], aim[1] - pos[1])
        self.send_setpoint((self.sp_xy[0], self.sp_xy[1], self.safe_z(pos, goal, z)),
                           self.yaw_ned)
        self.publish_mission_target(person[0], person[1], self.home[2])

    def safe_z(self, pos, goal, z):
        """2,5D : altitude pour les prochains mètres vers goal (au moins z)."""
        return max(z, self.avoider.altitude_ahead(pos, goal))

    def go_towards(self, pos, goal, z):
        """Calcule la consigne (self.sp_xy) vers goal, en évitant les obstacles."""
        state, target = self.avoider.compute(pos[:2], goal)
        if state in (BLOQUE, BUT_DANS_OBSTACLE):
            self.sp_xy = (pos[0], pos[1])    # on attend sur place
        else:
            self.sp_xy = Avoider.carrot(pos, target, self.lookahead)
        self.goal_xy = tuple(goal)

    def search_lost(self, now, pos, z):
        """Cible perdue : poursuite vers sa position estimée, puis balayage."""
        t = now - self.lost_since
        guess = self.predicted_lost(now)
        self.last_target = guess
        self.publish_mission_target(guess[0], guess[1], self.home[2])
        to_guess = guess - np.asarray(pos[:2])
        dist = np.linalg.norm(to_guess)

        if t < self.chase_time and dist > self.distance * 0.6:
            # a. POURSUITE : on va vers elle (en restant à distance), caméra sur le point estimé
            goal = self.follow_point(pos, guess, self.last_seen[1])
            self.go_towards(pos, goal, z)
            self.yaw_ned = self.yaw_ned_towards(to_guess[0], to_guess[1])
            self.send_setpoint((self.sp_xy[0], self.sp_xy[1], self.safe_z(pos, goal, z)),
                               self.yaw_ned)
            return

        # b. BALAYAGE sur place : d'abord autour de la direction où elle allait
        #    (0, +50°, -50°, +100°, -100°...), puis des tours complets
        if not self.scanning:
            self.scanning = True
            self.hold = pos[:2]
            self.scan_start = now
            self.get_logger().info('Pas encore retrouvée : balayage sur place')
            vel = self.last_seen[1]
            ref = guess + vel if np.linalg.norm(vel) > 0.3 else guess
            self.scan_center = self.yaw_ned_towards(ref[0] - pos[0], ref[1] - pos[1])
        self.yaw_ned = self.scan_heading(now)
        self.goal_xy = tuple(self.hold)
        self.send_setpoint((self.hold[0], self.hold[1], self.safe_z(pos, self.hold, z)),
                           self.yaw_ned)

    def scan_heading(self, now, full_turns_only=False):
        """Cap du balayage par pas, à la date now."""
        k = int((now - self.scan_start) / self.scan_dwell)        # numéro du pas
        if not full_turns_only:
            n_side = int(math.pi / self.scan_step)                 # pas de chaque côté
            if k <= 2 * n_side:                                    # 0, +1, -1, +2, -2...
                offset = ((k + 1) // 2) * self.scan_step * (1 if k % 2 else -1)
                return math.remainder(self.scan_center + offset, 2 * math.pi)
            k -= 2 * n_side
        return math.remainder(self.scan_center + k * self.scan_step, 2 * math.pi)

    def follow_point(self, pos, person, vel):
        """Où placer le drone, à `distance` mètres de la personne :
        derrière elle si elle marche, sinon sur la même ligne qu'actuellement.
        On ne "glisse" jamais de plus de max_arc autour d'elle à la fois : quand elle
        tourne, le drone fait le tour sur un cercle au lieu de couper en diagonale."""
        person = np.asarray(person, dtype=float)
        v = np.asarray(pos[:2]) - person
        current = math.atan2(v[1], v[0])            # angle personne -> drone actuel
        speed = np.linalg.norm(vel)
        desired = math.atan2(-vel[1], -vel[0]) if speed > 0.4 else current
        delta = math.remainder(desired - current, 2 * math.pi)
        angle = current + max(-self.max_arc, min(self.max_arc, delta))
        radius = max(self.distance, self.min_distance)
        return tuple(person + radius * np.array([math.cos(angle), math.sin(angle)]))

    def mission_path(self):
        goal = self.goal_xy if self.goal_xy is not None else self.position[:2]
        return self.avoider.path(self.position, goal)


def main(args=None):
    run_mission(FollowPerson, args)


if __name__ == '__main__':
    main()
