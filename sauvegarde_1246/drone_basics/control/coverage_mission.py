"""Mission de balayage : le drone couvre une surface de forme et d'orientation quelconques.

Ce nœud HÉRITE de WaypointMission : il réutilise toute la machine à états
(armement, offboard, suivi des points, atterrissage, sécurité) et ne change
qu'une chose, la façon de fabriquer la liste des waypoints.
"""

import math

import rclpy

from drone_basics.control.waypoint_mission import WaypointMission
from drone_basics.control.coverage import lane_spacing, plan_coverage


class CoverageMission(WaypointMission):
    def __init__(self, node_name='coverage_mission'):
        super().__init__(node_name=node_name)

        # ---------- Paramètres de la zone ----------
        # Sommets du polygone, à plat : [x1, y1, x2, y2, ...], en mètres (x Est, y Nord),
        # par rapport au point de départ, dans l'ordre du contour
        self.declare_parameter('polygon', [0.0, 0.0, 35.0, 10.0, 30.0, 35.0, -5.0, 25.0])
        self.declare_parameter('altitude', 10.0)          # m
        # Écart entre passages : donné directement, ou calculé à partir de la caméra
        self.declare_parameter('spacing', 0.0)            # 0 = calcul automatique
        self.declare_parameter('camera_fov_deg', 70.0)
        self.declare_parameter('overlap', 0.2)
        # Orientation des passages : -1 = choix automatique du parcours le plus court
        self.declare_parameter('sweep_angle_deg', -1.0)
        # True : le drone ne sort jamais de la forme (quitte à rater quelques coins)
        self.declare_parameter('stay_inside', False)

        p = lambda name: self.get_parameter(name).value
        flat = list(p('polygon'))
        if len(flat) % 2 != 0 or len(flat) < 6:
            raise ValueError('polygon doit contenir au moins 3 sommets x, y')
        polygon = [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]
        self.zone = polygon                 # affichée par la carte 2D

        spacing = p('spacing')
        if spacing <= 0.0:
            spacing = lane_spacing(p('altitude'), math.radians(p('camera_fov_deg')), p('overlap'))
        angle = None if p('sweep_angle_deg') < 0 else math.radians(p('sweep_angle_deg'))

        # La seule différence avec WaypointMission : la liste des waypoints
        self.waypoints, infos = plan_coverage(polygon, p('altitude'), spacing,
                                              angle, p('stay_inside'))

        self.get_logger().info(
            f'Balayage : polygone de {len(polygon)} sommets à {p("altitude")} m, '
            f'passages tous les {spacing:.1f} m orientés à {infos["angle_deg"]:.0f}°, '
            f'{infos["cells"]} zone(s), {len(self.waypoints)} waypoints, '
            f'{infos["length"]:.0f} m de parcours')


def main(args=None):
    rclpy.init(args=args)
    node = CoverageMission()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
