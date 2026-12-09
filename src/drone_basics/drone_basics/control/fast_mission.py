"""Mission « trajet rapide » : sur une carte déjà faite, aller d'étape en étape le plus vite possible.

Déroulement :
  1. charge la carte des obstacles enregistrée par une mission précédente
     (~/drone_inge_projet/maps/carte_obstacles.npz, écrite par search_mission) ;
  2. décolle et monte à `altitude` au-dessus du départ ;
  3. calcule le trajet : A* entre les étapes, virages arrondis, profil de vitesse
     (vitesse max, freinages, virages limités par l'accélération latérale) ;
  4. le suit en envoyant à PX4 position + vitesse + accélération 50 fois par seconde ;
  5. SÉCURITÉS :
       - si le drone a trop de retard sur la trajectoire, la trajectoire "l'attend" ;
       - la caméra continue de compléter la carte : si un obstacle NOUVEAU apparaît
         sur les prochains mètres, le drone freine, recalcule un trajet et repart ;
  6. atterrit à la dernière étape et affiche le temps réalisé.

Les étapes sont le paramètre `waypoints` (x, y, z relatifs au départ ; z ignoré : on vole
à `altitude`). Voir config/fast_mission.yaml.
"""

import math

import numpy as np
from px4_msgs.msg import TrajectorySetpoint

from drone_basics.control.avoidance import Avoider
from drone_basics.control.fast_path import Trajectory, plan_route
from drone_basics.control.waypoint_mission import State, WaypointMission, enu_to_ned, run_mission


class FastMission(WaypointMission):
    def __init__(self, node_name='fast_mission'):
        super().__init__(node_name=node_name)
        P = lambda name, default: self.declare_parameter(name, default).value
        self.altitude = P('altitude', 4.0)
        self.v_max = P('max_speed', 8.0)                    # m/s
        self.a_max = P('max_accel', 4.0)                    # m/s² (accélérer / freiner)
        self.a_lat = P('max_lateral_accel', 4.0)            # m/s² dans les virages
        self.max_radius = P('max_turn_radius', 6.0)         # m : rayon max des virages arrondis
        self.gate_tol = P('gate_tolerance', 1.0)            # m : passer à moins de ça des étapes
        self.max_error = P('max_tracking_error', 2.0)       # m de retard avant d'"attendre"
        self.check_ahead = P('check_ahead', 15.0)           # m vérifiés devant le drone
        self.max_slope = P('max_slope', 0.6)                # pente max de montée/descente (2,5D)

        self.avoider = Avoider(self, self.avoidance_reference)
        map_file = P('map_file', '') or self.avoider.map_file
        if self.avoider.load_map(map_file):
            n = int(self.avoider.grid.occupied().sum())
            self.get_logger().info(f'Carte chargée : {n} cases d\'obstacle ({map_file})')
        else:
            self.get_logger().warning('Aucune carte enregistrée : le trajet sera calculé sans '
                                      'obstacles connus (lancer d\'abord search_mission)')

        self.phase = 'montee'        # montee -> course -> fini
        self.traj = None
        self.t_ref = 0.0             # temps écoulé SUR la trajectoire
        self.last_tick = None
        self.run_start = None
        self.next_check = 0.0
        self.goals = None
        self.passed = 0              # nombre d'étapes déjà franchies
        self.known_version = -1      # version de la carte au dernier calcul
        self.flown, self.prev_pos = 0.0, None
        self.hold = None             # point de vol stationnaire (phase attente)
        self.create_timer(0.02, self.fast_loop)              # 50 consignes par seconde

    def avoidance_reference(self):
        if self.home is None:
            return None
        return self.home[:2], self.home[2] + self.altitude

    # La boucle de base (10 Hz) gère armement et atterrissage ; en mission, c'est fast_loop
    def publish_target(self):
        if self.state != State.MISSION:
            super().publish_target()

    def follow_waypoints(self):
        pass                                                  # la fin est gérée par fast_loop

    # ---------- Calcul du trajet ----------
    def plan(self, start, v_start=0.0):
        if self.goals is None:
            hx, hy, _ = self.home
            self.goals = [(hx + x, hy + y) for x, y, _ in self.waypoints]
        self.avoider.ensure_ready()
        remaining = self.goals[self.next_goal_index(start):]
        route = plan_route(self.avoider.grid, start, remaining)
        if route is None:
            self.get_logger().error('Aucun chemin possible vers les étapes : atterrissage')
            self.land()
            return False
        self.traj = Trajectory(route, self.avoider.grid, self.v_max, self.a_max, self.a_lat,
                               self.max_radius, v_start=v_start, gates=remaining,
                               gate_tolerance=self.gate_tol, cruise=self.cruise_z(),
                               max_slope=self.max_slope)
        self.t_ref = 0.0
        self.known_version = self.map_version()
        climb = self.traj.max_z - self.cruise_z()
        self.get_logger().info(
            f'Trajet : {self.traj.length:.0f} m, durée prévue {self.traj.duration:.1f} s, '
            f'vitesse max {self.traj.speed.max():.1f} m/s, {len(remaining)} étape(s)'
            + (f', survol jusqu\'à +{climb:.1f} m' if climb > 0.2 else ''))
        return True

    def next_goal_index(self, pos):
        """Première étape pas encore franchie (on retire celles déjà passées)."""
        return self.passed

    def update_passed(self, pos):
        while self.passed < len(self.goals) and \
                math.dist(pos[:2], self.goals[self.passed]) < self.gate_tol + 0.5:
            self.get_logger().info(f'Étape {self.passed + 1}/{len(self.goals)} franchie')
            self.passed += 1

    def cruise_z(self):
        return self.home[2] + self.altitude

    def safe_z(self, x, y):
        """Altitude de vol stationnaire en (x, y) : croisière, ou plus haut au-dessus d'un obstacle."""
        g = self.avoider.grid
        req = g.required_altitude(x, y) if g is not None and g.req is not None else None
        return max(self.cruise_z(), req if req is not None and np.isfinite(req) else 0.0)

    def map_version(self):
        g = self.avoider.grid
        return -1 if g is None else g.version

    def path_ahead_blocked(self):
        """La carte a changé depuis le dernier calcul : les prochains mètres sont-ils encore
        sûrs ? (obstacle infranchissable, ou obstacle plus haut que l'altitude prévue)
        On ne regarde pas les 2 premiers mètres : le drone y est déjà."""
        g = self.avoider.grid
        if g is None or self.traj is None or g.version == self.known_version:
            return False                       # rien de nouveau sur la carte
        self.known_version = g.version
        i = int(np.searchsorted(self.traj.t, self.t_ref)) + int(2.0 / 0.2)
        j = i + int(self.check_ahead / 0.2)
        for (x, y), z in zip(self.traj.p[i:j:2], self.traj.z[i:j:2]):
            if g.is_blocked(x, y):
                return True
            if g.req is not None and g.required_altitude(x, y) > z + 0.3:
                return True
        return False

    # ---------- Boucle rapide ----------
    def fast_loop(self):
        if self.state != State.MISSION or self.position is None:
            self.last_tick = None
            return
        now = self.now_s()
        dt = 0.0 if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        pos, zf = self.position, self.cruise_z()

        if self.phase == 'montee':
            self.send_full((self.home[0], self.home[1], zf), (0, 0, 0), (0, 0, 0), self.yaw_ned)
            if abs(pos[2] - zf) < 0.5:
                self.on_climbed(pos, now)
            return

        if self.phase == 'attente':                          # vol stationnaire
            hz = self.safe_z(*self.hold)
            self.send_full((self.hold[0], self.hold[1], hz), (0, 0, 0), (0, 0, 0), self.yaw_ned)
            return

        if self.phase != 'course':
            return
        self.update_passed(pos)
        if self.prev_pos is not None:
            self.flown += math.dist(pos[:2], self.prev_pos)    # distance réellement parcourue
        self.prev_pos = pos[:2]

        # Sécurité 1 : obstacle nouveau sur les prochains mètres -> freiner et recalculer
        if now >= self.next_check:
            self.next_check = now + 0.2
            if self.path_ahead_blocked():
                self.get_logger().warning('Obstacle sur la trajectoire : freinage et nouveau calcul')
                self.send_full((pos[0], pos[1], max(pos[2], self.safe_z(pos[0], pos[1]))),
                               (0, 0, 0), (0, 0, 0), self.yaw_ned)
                self.avoider.reset()
                self.plan(pos[:2], v_start=0.0)
                return

        p, v, a = self.traj.sample3(self.t_ref)
        # Sécurité 2 : trop de retard -> la trajectoire attend le drone (le temps n'avance plus)
        if math.dist(pos, p) < self.max_error:
            self.t_ref += dt
        else:
            v, a = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

        speed = math.hypot(v[0], v[1])
        if speed > 0.5:
            self.yaw_ned = self.yaw_ned_towards(v[0], v[1])     # la caméra regarde devant
        self.send_full(p, v, a, self.yaw_ned)

        end = self.traj.p[-1]
        if self.t_ref >= self.traj.duration and math.dist(pos[:2], end) < 1.0:
            real = now - self.run_start
            self.get_logger().info(f'===== Arrivé : {self.flown:.0f} m parcourus en {real:.1f} s '
                                   f'(vitesse moyenne {self.flown / max(real, 0.1):.1f} m/s) =====')
            self.on_arrival(end)

    # ---------- Ce qui se passe après la montée et à l'arrivée (redéfinissable) ----------
    def on_climbed(self, pos, now):
        """Altitude atteinte : on calcule le trajet et on part."""
        self.passed = 0
        if self.plan(pos[:2]):
            self.start_run(now)

    def start_run(self, now):
        self.phase, self.run_start = 'course', now
        self.flown, self.prev_pos = 0.0, None

    def on_arrival(self, end):
        """Dernière étape atteinte : on atterrit."""
        self.phase = 'fini'
        self.land()

    def send_full(self, p, v, a, yaw_ned):
        """Consigne complète : position, vitesse et accélération (ENU -> NED)."""
        msg = TrajectorySetpoint()
        msg.position = [float(c) for c in enu_to_ned(p)]
        msg.velocity = [float(c) for c in enu_to_ned(v)]
        msg.acceleration = [float(c) for c in enu_to_ned(a)]
        msg.yaw = float(yaw_ned)
        msg.timestamp = self.now_us()
        self.setpoint_pub.publish(msg)

    def mission_path(self):
        if self.traj is None:
            return super().mission_path()
        return [self.position[:2]] + self.traj.remaining(self.t_ref)


def main(args=None):
    run_mission(FastMission, args)


if __name__ == '__main__':
    main()
