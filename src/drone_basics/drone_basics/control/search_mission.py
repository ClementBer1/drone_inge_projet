"""Mission de recherche : balayer une zone, éviter les obstacles, lister les personnes trouvées.

Héritage (chaque étage ajoute une compétence) :
  WaypointMission  : armement, offboard, machine à états, atterrissage, suivi (carte 2D)
  CoverageMission  : calcul des passages de balayage dans un polygone
  SearchMission    : (ici)
      1. évitement d'obstacles, délégué à un Avoider (composition, voir avoidance.py) ;
      2. consigne "carotte" quelques mètres devant : vitesse modérée, réévaluée sans cesse ;
      3. cap tourné vers la direction de vol : la caméra regarde là où va le drone ;
      4. bilan des personnes et objets trouvés (object_locator) à l'atterrissage.
"""

import math
from collections import Counter

from vision_msgs.msg import Detection3DArray

from drone_basics.control.avoidance import BLOQUE, BUT_DANS_OBSTACLE, Avoider
from drone_basics.control.coverage_mission import CoverageMission
from drone_basics.control.waypoint_mission import State, run_mission


class SearchMission(CoverageMission):
    def __init__(self):
        super().__init__(node_name='search_mission')
        P = lambda name, default: self.declare_parameter(name, default).value
        self.lookahead = P('lookahead', 3.0)              # m : distance de la carotte
        self.stuck_timeout = P('stuck_timeout', 10.0)     # s bloqué avant d'abandonner un waypoint

        # L'évitement d'obstacles est un objet à part, partagé avec d'autres missions
        self.avoider = Avoider(self, self.avoidance_reference)
        self.found = []
        self.create_subscription(Detection3DArray, '/drone/objects', self.on_objects, 10)

    def avoidance_reference(self):
        """Centre de la grille et altitude de vol, dès que le point de départ est connu."""
        if self.home is None:
            return None
        return self.home[:2], self.home[2] + self.get_parameter('altitude').value

    # ---------- Consigne avec contournement ----------
    def publish_target(self):
        if self.state != State.MISSION:
            super().publish_target()         # avant la mission : rester au départ
            return
        pos, goal = self.position, self.current_target()
        state, target = self.avoider.compute(pos[:2], goal[:2])

        if state == BUT_DANS_OBSTACLE:
            self.get_logger().warning(
                f'Waypoint {self.wp_index + 1} dans un obstacle : on passe au suivant')
            self.skip_waypoint()
            return
        if state == BLOQUE:
            if self.avoider.stuck_for() > self.stuck_timeout:
                self.get_logger().warning(f'Bloqué depuis {self.stuck_timeout:.0f} s : '
                                          f'waypoint {self.wp_index + 1} abandonné')
                self.skip_waypoint()
                return
            sp = (pos[0], pos[1])            # aucun chemin : on reste sur place
        else:
            sp = Avoider.carrot(pos, target, self.lookahead)

        # Le cap suit la direction de vol : la caméra voit les obstacles devant
        dx, dy = sp[0] - pos[0], sp[1] - pos[1]
        if math.hypot(dx, dy) > 0.8:
            self.yaw_ned = self.yaw_ned_towards(dx, dy)
        # 2,5D : on monte avant un obstacle survolable et on redescend après
        z = max(goal[2], self.avoider.altitude_ahead(pos, goal[:2]))
        self.send_setpoint((sp[0], sp[1], z), self.yaw_ned)

    def skip_waypoint(self):
        self.avoider.reset()
        self.reached_since = None
        self.wp_index += 1
        self.publish_status()
        if self.wp_index >= len(self.waypoints):
            self.land()

    def mission_path(self):
        """Chemin affiché par la carte 2D : drone -> points de détour -> waypoint."""
        return self.avoider.path(self.position, self.current_target())

    # ---------- Bilan de la recherche ----------
    def on_objects(self, msg):
        self.found = [(d.results[0].hypothesis.class_id, d.id,
                       d.bbox.center.position.x, d.bbox.center.position.y)
                      for d in msg.detections if d.results]

    def land(self):
        if self.state not in (State.LANDING, State.DONE):
            counts = Counter(c for c, *_ in self.found)
            resume = ', '.join(f'{n} {c}' for c, n in counts.items()) or 'rien'
            self.get_logger().info(f'===== Fin de la recherche : {resume} =====')
            for cls, ident, x, y in self.found:
                self.get_logger().info(f'   {ident:12s} en x={x:6.1f}  y={y:6.1f}')
            # La carte des obstacles est gardée pour les missions suivantes (trajet rapide...)
            saved = self.avoider.save_map()
            if saved:
                self.get_logger().info(f'Carte des obstacles enregistrée : {saved}')
        super().land()


def main(args=None):
    run_mission(SearchMission, args)


if __name__ == '__main__':
    main()
