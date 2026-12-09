"""Test du filtre de Kalman sur un vol simulé, sans ROS ni Gazebo.

Le drone est posé 2 s, monte à 1 m/s pendant 5 s, puis reste en stationnaire.
On fabrique des mesures bruitées (IMU à 100 Hz, GPS à 5 Hz) et on vérifie que
le filtre retrouve la vraie trajectoire mieux que le GPS seul.
"""

import numpy as np

from kalman_filter import KalmanFilter, accel_world_from_imu

rng = np.random.default_rng(0)
DT = 0.01                 # IMU à 100 Hz
GPS_EVERY = 20            # GPS à 5 Hz
SIGMA_GPS = 1.0           # bruit du GPS : 1 m
SIGMA_ACC = 0.2           # bruit de l'accéléromètre : 0,2 m/s²
Q_LEVEL = (1.0, 0.0, 0.0, 0.0)   # drone à plat (quaternion identité)


def true_state(t):
    """Vraie altitude, vitesse verticale et accélération verticale à l'instant t."""
    if t < 2.0:
        return 0.0, 0.0, 0.0
    if t < 2.5:                       # accélère vers le haut à 2 m/s²
        return (t - 2) ** 2, 2 * (t - 2), 2.0
    if t < 7.0:                       # monte à 1 m/s
        return 0.25 + (t - 2.5), 1.0, 0.0
    if t < 7.5:                       # freine à -2 m/s²
        s = t - 7.0
        return 4.75 + s - s**2, 1 - 2 * s, -2.0
    return 5.0, 0.0, 0.0              # stationnaire à 5 m


kf = KalmanFilter(sigma_accel=0.5)
err_kf, err_gps = [], []

for k in range(int(12 / DT)):
    t = k * DT
    z, vz, az = true_state(t)

    # Mesure IMU : accélération vraie + gravité (force spécifique) + bruit
    f = np.array([0.0, 0.0, az + 9.81]) + rng.normal(0, SIGMA_ACC, 3)
    kf.predict(accel_world_from_imu(Q_LEVEL, f), DT)

    if k % GPS_EVERY == 0:
        gps = np.array([0.0, 0.0, z]) + rng.normal(0, SIGMA_GPS, 3)
        kf.update(gps, np.eye(3) * SIGMA_GPS**2)
        if t > 3:  # on laisse le filtre converger
            err_kf.append(abs(kf.position[2] - z))
            err_gps.append(abs(gps[2] - z))

print(f'Altitude finale estimée : {kf.position[2]:.2f} m (vraie : 5.00 m)')
print(f'Vitesse verticale finale : {kf.velocity[2]:.2f} m/s (vraie : 0.00 m/s)')
print(f'Erreur moyenne du GPS seul : {np.mean(err_gps):.2f} m')
print(f'Erreur moyenne du filtre   : {np.mean(err_kf):.2f} m')

assert abs(kf.position[2] - 5.0) < 0.5, 'Altitude finale trop éloignée'
assert np.mean(err_kf) < np.mean(err_gps), 'Le filtre devrait faire mieux que le GPS seul'
print('Test réussi : le filtre fait mieux que le GPS seul.')
