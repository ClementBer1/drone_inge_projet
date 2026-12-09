"""Navigateur : aller d'un point à un autre en choisissant SEUL la bonne façon de voler.

  MODE RAPIDE  : le trajet passe par une zone déjà vue (carte connue). A* + virages arrondis
                 + profil de vitesse (fast_path.Trajectory), position + vitesse + accélération
                 envoyées à PX4 : le drone vole vite et en douceur.
  MODE PRUDENT : le trajet traverse de l'inconnu. Consigne « carotte » quelques mètres devant,
                 évitement en direct (Avoider), caméra vers l'avant : le drone cartographie
                 en avançant.

Passages automatiques :
  - trajet en partie inconnu : RAPIDE jusqu'au bord de la zone connue, puis PRUDENT ;
  - obstacle imprévu sur la trajectoire rapide : freinage et passage en PRUDENT ;
  - en PRUDENT, si la suite du trajet est connue et assez longue : retour en RAPIDE.

Utilisé par toutes les missions du gestionnaire (aller à un point, transits, retour...).
"""

import math

import numpy as np

from drone_basics.control.avoidance import BLOQUE, BUT_DANS_OBSTACLE, Avoider
from drone_basics.control.fast_path import Trajectory, plan_route

EN_ROUTE, ARRIVE, ECHEC = 'en route', 'arrivé', 'échec'


class Navigator:
    def __init__(self, m, v_max=8.0, a_max=4.0, a_lat=4.0, max_radius=6.0, lookahead=3.0,
                 stuck_timeout=10.0, min_fast_length=10.0, max_error=2.0, max_slope=0.6):
        self.m = m                    # le gestionnaire de missions (position, consignes...)
        self.v_max, self.a_max, self.a_lat = v_max, a_max, a_lat
        self.max_radius, self.lookahead = max_radius, lookahead
        self.stuck_timeout, self.min_fast = stuck_timeout, min_fast_length
        self.max_error, self.max_slope = max_error, max_slope
        self.goal = None
        self.z = None
        self.mode = 'prudent'
        self.traj = None
        self.traj_to_goal = False     # la trajectoire rapide va-t-elle jusqu'au but ?
        self.t_ref = 0.0
        self.known_version = -1
        self.next_check = 0.0
        self.next_try_fast = 0.0
        self.radius = 1.0
        self.fast_allowed = True
        self.yaw_target = None        # point à regarder (sinon : devant soi)

    # ---------- Commande ----------
    def set_goal(self, goal, z, radius=1.0, fast=True, look_at=None):
        """Nouveau but (x, y) absolu, à l'altitude absolue z."""
        new = self.goal is None or math.dist(goal, self.goal) > 0.5
        self.goal, self.z, self.radius = (float(goal[0]), float(goal[1])), z, radius
        self.fast_allowed, self.yaw_target = fast, look_at
        if new:
            self.m.avoider.reset()
            self.traj = None
            self.mode = 'prudent'
            self.next_try_fast = 0.0      # essayer le mode rapide tout de suite

    def stop(self):
        self.goal, self.traj = None, None

    # ---------- Une étape (20 fois par seconde) ----------
    def step(self, now, dt):
        m, pos = self.m, self.m.position
        if self.goal is None:
            return ARRIVE
        if math.dist(pos[:2], self.goal) < self.radius:
            return ARRIVE
        if self.mode == 'prudent' and self.fast_allowed and now >= self.next_try_fast:
            self.next_try_fast = now + 2.0
            self.try_fast(pos)
        if self.mode == 'rapide':
            return self.step_fast(now, dt, pos)
        return self.step_careful(now, pos)

    # ---------- Mode rapide ----------
    def try_fast(self, pos):
        """Passe en mode rapide si la partie CONNUE du trajet est assez longue."""
        g, e = self.m.avoider.grid, self.m.emap
        if g is None or e is None:
            return
        route = plan_route(g, pos[:2], [self.goal])
        if route is None or len(route) < 2:
            return
        # Un détour par la zone CONNUE est souvent plus rapide qu'un raccourci par l'inconnu :
        # on cherche aussi un chemin qui ne passe que par des cases déjà vues
        known_route = self.known_only_route(g, e, pos)
        if known_route is not None and self.length(known_route) <= 1.6 * self.length(route):
            route = known_route
        # Jusqu'où le trajet reste-t-il dans la zone déjà vue ?
        pts, known, total, to_goal = [route[0]], 0.0, 0.0, True
        for a, b in zip(route, route[1:]):
            d = math.dist(a, b)
            n = max(1, int(d / 0.5))
            stop = False
            for k in range(1, n + 1):
                x, y = a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n
                ix, iy = e.to_cell(x, y)
                if not (0 <= ix < e.n and 0 <= iy < e.n and e.seen[iy, ix]):
                    stop, to_goal = True, False
                    break
                known += d / n
            if stop:
                break
            pts.append(b)
        if not to_goal:                    # on s'arrête 3 m avant l'inconnu
            known -= 3.0
            if known < self.min_fast:
                return
            pts = self.cut(route, known)
        elif known < self.min_fast:
            return
        self.traj = Trajectory(pts, g, self.v_max, self.a_max, self.a_lat, self.max_radius,
                               cruise=self.z, max_slope=self.max_slope)
        self.traj_to_goal = to_goal
        self.t_ref, self.known_version, self.mode = 0.0, g.version, 'rapide'
        self.m.get_logger().info(
            f'Mode RAPIDE : {self.traj.length:.0f} m '
            + ('jusqu\'au but' if to_goal else 'jusqu\'au bord de la zone connue')
            + f', {self.traj.duration:.0f} s prévues')

    def known_only_route(self, g, e, pos):
        """Chemin A* interdit aux cases jamais vues (None s'il n'y en a pas)."""
        if e.seen.shape != g.blocked.shape:
            return None
        saved = g.blocked
        try:
            g.blocked = saved | ~e.seen
            ix, iy = g.to_cell(*pos[:2])
            if not (0 <= ix < g.n and 0 <= iy < g.n) or g.blocked[iy, ix]:
                return None
            return plan_route(g, pos[:2], [self.goal])
        finally:
            g.blocked = saved

    @staticmethod
    def length(route):
        return sum(math.dist(a, b) for a, b in zip(route, route[1:]))

    @staticmethod
    def cut(route, length):
        """Le début du trajet, sur `length` mètres."""
        out, left = [route[0]], length
        for a, b in zip(route, route[1:]):
            d = math.dist(a, b)
            if d >= left:
                out.append((a[0] + (b[0] - a[0]) * left / d, a[1] + (b[1] - a[1]) * left / d))
                return out
            out.append(b)
            left -= d
        return out

    def path_ahead_blocked(self):
        g = self.m.avoider.grid
        if g is None or g.version == self.known_version:
            return False
        self.known_version = g.version
        i = int(np.searchsorted(self.traj.t, self.t_ref)) + 10       # 2 m devant
        for (x, y), z in zip(self.traj.p[i:i + 75:2], self.traj.z[i:i + 75:2]):   # 15 m
            if g.is_blocked(x, y):
                return True
            if g.req is not None and g.required_altitude(x, y) > z + 0.3:
                return True
        return False

    def step_fast(self, now, dt, pos):
        m = self.m
        if now >= self.next_check:
            self.next_check = now + 0.2
            if self.path_ahead_blocked():
                m.get_logger().warning('Obstacle imprévu sur la trajectoire : mode PRUDENT')
                self.to_careful(now)
                m.send_setpoint((pos[0], pos[1], max(pos[2], self.z)), m.yaw_ned)   # freinage
                return EN_ROUTE
        p, v, a = self.traj.sample3(self.t_ref)
        if math.dist(pos, p) < self.max_error:
            self.t_ref += dt
        else:                                          # trop de retard : la trajectoire attend
            v, a = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        if self.yaw_target is not None:
            m.yaw_ned = m.yaw_ned_towards(self.yaw_target[0] - pos[0],
                                          self.yaw_target[1] - pos[1])
        elif math.hypot(v[0], v[1]) > 0.5:
            m.yaw_ned = m.yaw_ned_towards(v[0], v[1])  # la caméra regarde devant
        m.send_full(p, v, a, m.yaw_ned)
        end = self.traj.p[-1]
        if self.t_ref >= self.traj.duration and math.dist(pos[:2], end) < 1.0:
            if self.traj_to_goal:
                return ARRIVE
            m.get_logger().info('Bord de la zone connue : mode PRUDENT')
            self.to_careful(now)
        return EN_ROUTE

    def to_careful(self, now):
        self.mode, self.traj = 'prudent', None
        self.m.avoider.reset()
        self.next_try_fast = now + 5.0

    # ---------- Mode prudent ----------
    def step_careful(self, now, pos):
        m = self.m
        state, target = m.avoider.compute(pos[:2], self.goal)
        if state == BUT_DANS_OBSTACLE:
            free = m.avoider.grid.nearest_free(*self.goal, max_radius=5.0)
            if free is None:
                m.get_logger().warning('Destination dans un obstacle : abandon')
                return ECHEC
            m.get_logger().info(f'Destination dans un obstacle : déplacée en '
                                f'({free[0]:.1f}, {free[1]:.1f})')
            self.goal = free
            return EN_ROUTE
        if state == BLOQUE:
            if m.avoider.stuck_for() > self.stuck_timeout:
                m.get_logger().warning(f'Aucun chemin depuis {self.stuck_timeout:.0f} s : abandon')
                return ECHEC
            sp = (pos[0], pos[1])
        else:
            sp = Avoider.carrot(pos, target, self.lookahead)
        if self.yaw_target is not None:
            m.yaw_ned = m.yaw_ned_towards(self.yaw_target[0] - pos[0],
                                          self.yaw_target[1] - pos[1])
        elif math.hypot(sp[0] - pos[0], sp[1] - pos[1]) > 0.8:
            m.yaw_ned = m.yaw_ned_towards(sp[0] - pos[0], sp[1] - pos[1])
        z = m.avoider.altitude_ahead(pos, self.goal, floor=self.z)
        m.send_setpoint((sp[0], sp[1], z), m.yaw_ned)
        return EN_ROUTE

    # ---------- Affichage ----------
    def path(self):
        pos = self.m.position
        if self.goal is None:
            return [tuple(pos[:2])]
        if self.mode == 'rapide' and self.traj is not None:
            pts = [tuple(pos[:2])] + self.traj.remaining(self.t_ref)
            return pts if self.traj_to_goal else pts + [self.goal]
        return self.m.avoider.path(pos, self.goal)
