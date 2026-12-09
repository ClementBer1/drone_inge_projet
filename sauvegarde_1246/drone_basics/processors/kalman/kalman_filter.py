"""Filtre de Kalman position-vitesse, sans ROS.

État estimé (repère ENU local, en mètres et m/s) :
    x = [px, py, pz, vx, vy, vz]

Prédiction : avec l'accélération mesurée par l'IMU, ramenée dans le monde.
Correction : avec la position donnée par le GPS.
"""

import numpy as np


class KalmanFilter:
    def __init__(self, sigma_accel=0.5, sigma_pos0=10.0, sigma_vel0=1.0):
        # sigma_accel : bruit de l'accéléromètre (m/s²), règle la confiance dans la prédiction
        self.sigma_accel = sigma_accel
        self.x = np.zeros(6)                                   # état : position + vitesse
        self.P = np.diag([sigma_pos0**2] * 3 + [sigma_vel0**2] * 3)   # incertitude sur l'état
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])      # le GPS mesure la position

    def predict(self, accel_world, dt):
        """Étape 1 : faire avancer l'état avec l'accélération, pendant dt secondes."""
        I3 = np.eye(3)
        F = np.block([[I3, dt * I3],
                      [np.zeros((3, 3)), I3]])                 # p += v·dt ;  v reste v
        B = np.vstack([0.5 * dt**2 * I3, dt * I3])             # effet de l'accélération
        Q = B @ B.T * self.sigma_accel**2                      # incertitude ajoutée

        self.x = F @ self.x + B @ np.asarray(accel_world)
        self.P = F @ self.P @ F.T + Q

    def update(self, pos_measured, R):
        """Étape 2 : corriger l'état avec une mesure de position (covariance R, 3x3)."""
        z = np.asarray(pos_measured)
        y = z - self.H @ self.x                                # innovation : écart mesure / prédiction
        S = self.H @ self.P @ self.H.T + R                     # incertitude de cet écart
        K = self.P @ self.H.T @ np.linalg.inv(S)               # gain de Kalman
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return y

    @property
    def position(self):
        return self.x[:3]

    @property
    def velocity(self):
        return self.x[3:]


# ---------- Outils de conversion ----------

EARTH_RADIUS = 6378137.0  # rayon équatorial WGS84, en mètres


def gps_to_enu(lat, lon, alt, lat0, lon0, alt0):
    """Latitude/longitude/altitude -> position locale (Est, Nord, Haut) en mètres,
    par rapport au point d'origine (lat0, lon0, alt0). Valable sur quelques km."""
    d_lat = np.radians(lat - lat0)
    d_lon = np.radians(lon - lon0)
    east = d_lon * EARTH_RADIUS * np.cos(np.radians(lat0))
    north = d_lat * EARTH_RADIUS
    up = alt - alt0
    return np.array([east, north, up])


def rotate_body_to_world(q, v):
    """Fait tourner le vecteur v (repère du drone) dans le repère du monde,
    avec le quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return R @ np.asarray(v)


GRAVITY = np.array([0.0, 0.0, 9.81])


def accel_world_from_imu(q, specific_force):
    """L'accéléromètre mesure la « force spécifique » : au repos, il lit +9,81 vers le haut.
    On la passe dans le repère du monde, puis on retire la gravité."""
    return rotate_body_to_world(q, specific_force) - GRAVITY
