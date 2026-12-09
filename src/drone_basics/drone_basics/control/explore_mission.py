"""Exploration autonome : le drone découvre seul une zone inconnue, sans trajet prévu.

À chaque instant il sait ce que sa caméra a déjà vu (exploration.py). Il choisit la
« frontière » la plus intéressante (beaucoup d'inconnu à découvrir, pas trop loin),
y va en évitant les obstacles (Avoider, 2,5D), fait un tour d'horizon sur place,
puis recommence. Il rentre au point de départ et atterrit quand :
  - toute la zone a été vue (plus de frontière utile), ou
  - la durée maximale est dépassée, ou
  - la batterie descend sous `battery_return` %.

Pendant ce temps, YOLO + object_locator + person_identifier trouvent les personnes et les
véhicules : l'exploration est la « fouille » idéale quand on ne connaît pas les lieux.
À la fin, la carte des obstacles est enregistrée (pour fast_mission et goto_mission).

Publie aussi mission/explored (OccupancyGrid : 0 = vu, -1 = pas encore vu) pour la carte.
"""

import math

import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import BatteryState
from std_msgs.msg import String

from drone_basics.control.avoidance import BLOQUE, BUT_DANS_OBSTACLE, Avoider
from drone_basics.control.exploration import ExplorationMap
from drone_basics.control.waypoint_mission import State, WaypointMission, run_mission


def enu_yaw(yaw_ned):
    """Cap NED (0 = nord, sens horaire) -> angle ENU (0 = est, sens trigonométrique)."""
    return math.pi / 2 - yaw_ned


class ExploreMission(WaypointMission):
    def __init__(self):
        super().__init__(node_name='explore_mission')
        P = lambda name, default: self.declare_parameter(name, default).value
        self.altitude = P('altitude', 4.0)
        # Zone à explorer : xmin, xmax, ymin, ymax en m, par rapport au décollage
        self.zone_rect = list(P('zone', [-30.0, 30.0, -30.0, 30.0]))
        self.view_range = P('view_range', 10.0)       # m : jusqu'où on considère avoir "vu"
        self.hfov_deg = P('camera_hfov_deg', 70.0)
        self.gain_radius = P('gain_radius', 5.0)      # m : rayon pour mesurer l'inconnu à voir
        self.min_gain = P('min_gain', 6.0)            # m² : en dessous, frontière sans intérêt
        self.goal_radius = P('goal_radius', 1.5)      # m : but atteint
        self.spin_step = math.radians(P('spin_step_deg', 90.0))
        self.spin_dwell = P('spin_dwell', 1.2)        # s par pas du tour d'horizon
        self.lookahead = P('lookahead', 3.0)
        self.stuck_timeout = P('stuck_timeout', 8.0)
        self.max_time = P('max_time', 600.0)          # s : durée max de l'exploration
        self.battery_return = P('battery_return', 30.0)   # % : on rentre en dessous

        x0, x1, y0, y1 = self.zone_rect
        self.zone = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]     # affiché sur la carte
        self.waypoints = [(0.0, 0.0, self.altitude)]
        self.avoider = Avoider(self, lambda: None if self.home is None
                               else (self.home[:2], self.home[2] + self.altitude))
        self.emap = None
        self.phase = 'montee'
        self.goal = None
        self.goal_time = None
        self.goal_timeout = 60.0
        self.spin_start = None
        self.spin_yaw0 = 0.0
        self.start_time = None
        self.battery = None
        self.n_goals = 0
        self.last_check = 0.0
        self.end_reason = ''

        self.create_subscription(BatteryState, '/drone/battery', self.on_battery, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.explored_pub = self.create_publisher(OccupancyGrid, 'mission/explored', latched)
        self.create_timer(1.0, self.publish_explored)

    def on_battery(self, msg):
        if msg.percentage == msg.percentage:                      # pas NaN
            self.battery = msg.percentage * 100

    def zf(self):
        return self.home[2] + self.altitude

    def ensure_map(self):
        if self.emap is None and self.avoider.ensure_ready():
            g = self.avoider.grid
            hx, hy = self.home[:2]
            x0, x1, y0, y1 = self.zone_rect
            self.emap = ExplorationMap(g.origin, g.n, g.res, (hx + x0, hx + x1, hy + y0, hy + y1),
                                       self.view_range, self.hfov_deg)
        return self.emap is not None

    # ---------- La consigne, 10 fois par seconde ----------
    def publish_target(self):
        if self.state != State.MISSION or not self.ensure_map():
            super().publish_target()
            return
        pos, now = self.position, self.now_s()
        g = self.avoider.grid
        # Ce que la caméra voit en ce moment (seulement une fois en l'air)
        if pos[2] > self.home[2] + 1.0:
            self.emap.mark_view(pos[0], pos[1], enu_yaw(self.yaw_ned), g.occupied())

        if self.phase == 'montee':
            self.send_setpoint((self.home[0], self.home[1], self.zf()), self.yaw_ned)
            if abs(pos[2] - self.zf()) < 0.5:
                self.start_time = now
                self.get_logger().info('Altitude atteinte : tour d\'horizon puis exploration')
                self.start_spin(now)
            return

        if self.phase in ('spin', 'vol', 'choix') and self.should_return(now):
            self.phase, self.goal = 'retour', (self.home[0], self.home[1])
            self.avoider.reset()

        if self.phase == 'spin':
            k = int((now - self.spin_start) / self.spin_dwell)
            if k * self.spin_step >= 2 * math.pi:
                self.phase = 'choix'
            else:
                self.yaw_ned = math.remainder(self.spin_yaw0 + k * self.spin_step, 2 * math.pi)
                self.send_setpoint((self.spin_pos[0], self.spin_pos[1], self.spin_pos[2]),
                                   self.yaw_ned)
                return

        if self.phase == 'choix':
            self.choose_goal(now)
            if self.phase != 'vol':
                return

        # ---- Vol vers le but (frontière ou retour), avec évitement ----
        if math.dist(pos[:2], self.goal) < self.goal_radius:
            if self.phase == 'retour':
                self.report()
                self.land()
                return
            self.start_spin(now)
            return
        # Toutes les secondes : le but vaut-il encore le déplacement ?
        if self.phase == 'vol' and now - self.last_check > 1.0:
            self.last_check = now
            if self.emap.gain_at(*self.goal, self.gain_radius, g.blocked) < self.min_gain / 2:
                self.phase = 'choix'                              # déjà vu en chemin
                return
            if now - self.goal_time > self.goal_timeout:          # on n'y arrive pas
                self.get_logger().warning(f'Frontière ({self.goal[0]:.0f}, {self.goal[1]:.0f}) '
                                          'pas atteinte à temps : abandonnée')
                self.emap.blacklist.append(self.goal)
                self.phase = 'choix'
                return
        state, target = self.avoider.compute(pos[:2], self.goal)
        if state == BUT_DANS_OBSTACLE or (state == BLOQUE
                                          and self.avoider.stuck_for() > self.stuck_timeout):
            if self.phase == 'retour':                            # retour impossible : sur place
                self.get_logger().warning('Retour bloqué : atterrissage sur place')
                self.report()
                self.land()
                return
            self.get_logger().warning(f'But ({self.goal[0]:.0f}, {self.goal[1]:.0f}) '
                                      'inatteignable : on en choisit un autre')
            self.emap.blacklist.append(self.goal)
            self.phase = 'choix'
            return
        sp = (pos[0], pos[1]) if state == BLOQUE else Avoider.carrot(pos, target, self.lookahead)
        dx, dy = sp[0] - pos[0], sp[1] - pos[1]
        if math.hypot(dx, dy) > 0.8:                  # la caméra regarde où l'on va
            self.yaw_ned = self.yaw_ned_towards(dx, dy)
        z = self.avoider.altitude_ahead(pos, self.goal)
        self.send_setpoint((sp[0], sp[1], z), self.yaw_ned)

    def start_spin(self, now):
        self.phase, self.spin_start, self.spin_yaw0 = 'spin', now, self.yaw_ned
        p = self.position
        self.spin_pos = (p[0], p[1], max(p[2], self.zf()))

    def choose_goal(self, now):
        g = self.avoider.grid
        best = self.emap.best_goal(self.position[:2], g.blocked, self.gain_radius,
                                   self.min_gain)
        if best is None:
            self.end_reason = 'zone entièrement explorée'
            self.get_logger().info(f'Plus rien de nouveau à voir ({self.coverage_text()}) : retour')
            self.phase, self.goal = 'retour', (self.home[0], self.home[1])
            self.avoider.reset()
            return
        x, y, gain = best
        self.goal, self.phase = (x, y), 'vol'
        # Temps accordé pour l'atteindre : 0,5 m/s de moyenne, détours compris, + 20 s
        self.goal_time = now
        self.goal_timeout = math.dist(self.position[:2], (x, y)) / 0.5 + 20.0
        self.avoider.reset()
        self.n_goals += 1
        self.get_logger().info(f'>>> Frontière {self.n_goals} : ({x - self.home[0]:.0f}, '
                               f'{y - self.home[1]:.0f}) à {math.dist(self.position[:2], (x, y)):.0f} m, '
                               f'{gain:.0f} m² à découvrir | {self.coverage_text()}')

    def should_return(self, now):
        if self.start_time is not None and now - self.start_time > self.max_time:
            self.end_reason = f'durée max ({self.max_time:.0f} s) atteinte'
        elif self.battery is not None and self.battery < self.battery_return:
            self.end_reason = f'batterie faible ({self.battery:.0f} %)'
        else:
            return False
        self.get_logger().warning(f'{self.end_reason} : retour au départ')
        return True

    def follow_waypoints(self):
        pass                                          # tout est géré par publish_target

    # ---------- Affichage et bilan ----------
    def coverage_text(self):
        return f'zone vue à {100 * self.emap.coverage():.0f} %' if self.emap else ''

    def publish_status(self):
        text = f'{self.state.name} | exploration'
        if self.emap is not None and self.state == State.MISSION:
            text += f' {self.phase} | {100 * self.emap.coverage():.0f} % vu'
        self.status_pub.publish(String(data=text))

    def publish_explored(self):
        if self.emap is None:
            return
        e = self.emap
        msg = OccupancyGrid()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(e.res)
        msg.info.width = msg.info.height = e.n
        msg.info.origin.position.x, msg.info.origin.position.y = e.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = np.where(e.seen, 0, -1).astype(np.int8).ravel().tolist()
        self.explored_pub.publish(msg)

    def mission_path(self):
        goal = self.goal if self.goal is not None else self.position[:2]
        return self.avoider.path(self.position, goal)

    def report(self):
        dur = 0.0 if self.start_time is None else self.now_s() - self.start_time
        self.get_logger().info(f'===== Fin de l\'exploration : {self.end_reason} =====')
        self.get_logger().info(f'   {self.coverage_text()}, {self.n_goals} frontières visitées, '
                               f'{dur:.0f} s')
        saved = self.avoider.save_map()
        if saved:
            self.get_logger().info(f'   Carte des obstacles enregistrée : {saved}')


def main(args=None):
    run_mission(ExploreMission, args)


if __name__ == '__main__':
    main()
