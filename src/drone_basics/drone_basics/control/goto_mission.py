"""Mission « clique pour y aller » : le drone attend en vol, et va là où on clique sur la carte.

Utilise tout le pilotage automatique du trajet rapide (FastMission) :
carte des obstacles chargée, A*, virages arrondis, profil de vitesse, sécurités.

Commandes reçues (envoyées par la carte 2D mission_map, ou par n'importe quel nœud) :
    mission/goto       (geometry_msgs/PointStamped) : aller à ce point
    mission/goto_list  (nav_msgs/Path)              : enchaîner ces étapes
    mission/command    (std_msgs/String)            : 'stop' (vol stationnaire) ou 'land'

Déroulement : décollage -> attente en vol stationnaire -> trajet vers la destination
-> attente -> ... jusqu'à l'ordre d'atterrir.
"""

import math

from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Path
from std_msgs.msg import String

from drone_basics.control.fast_mission import FastMission
from drone_basics.control.waypoint_mission import run_mission


class GotoMission(FastMission):
    def __init__(self):
        super().__init__(node_name='goto_mission')
        # Sécurité : on refuse une destination trop loin du point de départ
        self.max_range = self.declare_parameter('max_range', 60.0).value
        self.request = None                       # liste d'étapes demandée, à traiter
        self.goals = []
        self.waypoints = [(0.0, 0.0, self.altitude)]   # pour l'affichage tant qu'on attend
        self.create_subscription(PointStamped, 'mission/goto', self.on_goto, 10)
        self.create_subscription(Path, 'mission/goto_list', self.on_goto_list, 10)
        self.create_subscription(String, 'mission/command', self.on_command, 10)

    # ---------- Réception des ordres ----------
    def on_goto(self, msg):
        self.accept([(msg.point.x, msg.point.y)])

    def on_goto_list(self, msg):
        self.accept([(p.pose.position.x, p.pose.position.y) for p in msg.poses])

    def accept(self, points):
        if self.home is None or not points:
            return
        far = [p for p in points if math.dist(p, self.home[:2]) > self.max_range]
        if far:
            self.get_logger().warning(f'Destination refusée : à plus de {self.max_range:.0f} m '
                                      f'du point de départ')
            return
        self.request = points
        txt = ', '.join(f'({x:.1f}, {y:.1f})' for x, y in points)
        self.get_logger().info(f'>>> Nouvelle destination : {txt}')

    def on_command(self, msg):
        if msg.data == 'land':
            self.get_logger().info('>>> Ordre : atterrissage')
            self.phase = 'fini'
            self.land()
        elif msg.data == 'stop' and self.position is not None:
            self.get_logger().info('>>> Ordre : vol stationnaire')
            self.hold = self.position[:2]
            self.phase = 'attente'

    # ---------- Redéfinitions de FastMission ----------
    def on_climbed(self, pos, now):
        """Altitude atteinte : on attend une destination."""
        self.hold, self.phase = pos[:2], 'attente'
        self.get_logger().info('En vol stationnaire : clique sur la carte pour choisir '
                               'une destination')

    def on_arrival(self, end):
        """Destination atteinte : on attend la suivante, sur place."""
        self.hold, self.phase = tuple(end), 'attente'
        self.get_logger().info('En attente d\'une nouvelle destination (clic sur la carte)')

    def fast_loop(self):
        # Une nouvelle destination arrive : (re)calcul du trajet depuis la position actuelle
        if self.request is not None and self.phase in ('attente', 'course') \
                and self.position is not None:
            self.goals, self.request = self.request, None
            hx, hy, _ = self.home
            self.waypoints = [(x - hx, y - hy, self.altitude) for x, y in self.goals]
            self.wp_index, self.passed = 0, 0
            if self.plan(self.position[:2]):
                self.start_run(self.now_s())
        super().fast_loop()

    def current_target(self):
        """Point visé (pour l'affichage) : la prochaine étape, sinon le point d'attente."""
        zf = self.home[2] + self.altitude
        if self.phase == 'course' and self.passed < len(self.goals):
            x, y = self.goals[self.passed]
            return (x, y, zf)
        x, y = self.hold if self.hold is not None else self.home[:2]
        return (x, y, zf)


def main(args=None):
    run_mission(GotoMission, args)


if __name__ == '__main__':
    main()
