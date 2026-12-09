"""Outils communs aux capteurs PX4.

Repères :
  PX4 : monde NED (Nord, Est, Bas)   / drone FRD (Avant, Droite, Bas)
  ROS : monde ENU (Est, Nord, Haut)  / drone FLU (Avant, Gauche, Haut)
Les quaternions sont écrits (w, x, y, z), comme dans les messages PX4.
"""

import math

from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

# Réglages de communication imposés par PX4 pour les topics /fmu/out/...
PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

_S = math.sqrt(0.5)
Q_NED_TO_ENU = (0.0, _S, _S, 0.0)   # 180° autour de l'axe (1, 1, 0)
Q_FRD_TO_FLU = (0.0, 1.0, 0.0, 0.0)  # 180° autour de l'axe x


def q_mul(a, b):
    """Produit de deux quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def q_conj(q):
    w, x, y, z = q
    return (w, -x, -y, -z)


def q_rotate(q, v):
    """Applique la rotation q au vecteur v."""
    r = q_mul(q_mul(q, (0.0, v[0], v[1], v[2])), q_conj(q))
    return (r[1], r[2], r[3])


def ned_to_enu(v):
    """Vecteur dans le monde NED -> monde ENU."""
    return (v[1], v[0], -v[2])


def frd_to_flu(v):
    """Vecteur dans le repère drone FRD -> repère drone FLU."""
    return (v[0], -v[1], -v[2])


def attitude_px4_to_ros(q_ned_frd):
    """Orientation PX4 (FRD dans NED) -> orientation ROS (FLU dans ENU)."""
    q = q_mul(q_mul(Q_NED_TO_ENU, tuple(q_ned_frd)), Q_FRD_TO_FLU)
    if q[0] < 0.0:
        q = tuple(-c for c in q)
    return q


def set_quaternion(ros_quaternion, q):
    """Copie un quaternion (w, x, y, z) dans un geometry_msgs/Quaternion."""
    ros_quaternion.w = float(q[0])
    ros_quaternion.x = float(q[1])
    ros_quaternion.y = float(q[2])
    ros_quaternion.z = float(q[3])


def is_valid(values):
    """Vrai si toutes les valeurs sont des nombres (PX4 met NaN si invalide)."""
    return all(math.isfinite(v) for v in values)
