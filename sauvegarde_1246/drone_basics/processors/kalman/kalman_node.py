"""Nœud ROS 2 : filtre de Kalman qui fusionne l'IMU et le GPS.

Entrées : /drone/imu   (sensor_msgs/Imu)        -> prédiction, à chaque mesure
          /drone/gps   (sensor_msgs/NavSatFix)  -> correction, à chaque position
Sortie  : /kalman/odom (nav_msgs/Odometry)      -> position et vitesse estimées

Repère de sortie : ENU local, dont l'origine est la première position GPS reçue.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from nav_msgs.msg import Odometry

from drone_basics.processors.kalman.kalman_filter import (
    KalmanFilter, gps_to_enu, accel_world_from_imu, rotate_body_to_world,
)


class KalmanNode(Node):
    def __init__(self):
        super().__init__('kalman_node')

        # Réglages du filtre, modifiables au lancement
        self.declare_parameter('sigma_accel', 0.5)   # confiance dans l'IMU (m/s²)
        self.declare_parameter('sigma_gps', 1.0)     # bruit du GPS si non fourni (m)
        self.declare_parameter('publish_rate', 50.0) # fréquence de publication (Hz)

        self.kf = KalmanFilter(sigma_accel=self.get_parameter('sigma_accel').value)
        self.sigma_gps = self.get_parameter('sigma_gps').value

        # Mémoire du nœud
        self.origin = None       # (lat0, lon0, alt0) : première position GPS
        self.last_imu_time = None
        self.last_q = None       # dernière orientation reçue de l'IMU

        self.create_subscription(Imu, '/drone/imu', self.on_imu, 10)
        self.create_subscription(NavSatFix, '/drone/gps', self.on_gps, 10)
        self.pub = self.create_publisher(Odometry, '/kalman/odom', 10)
        self.create_timer(1.0 / self.get_parameter('publish_rate').value, self.publish)

        self.get_logger().info('kalman_node : en attente du premier fix GPS...')

    # ---------- Prédiction : à chaque mesure de l'IMU ----------
    def on_imu(self, msg):
        if msg.orientation_covariance[0] == -1.0:
            return  # orientation pas encore connue

        o = msg.orientation
        self.last_q = (o.w, o.x, o.y, o.z)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self.origin is None or self.last_imu_time is None:
            self.last_imu_time = t   # on attend l'origine GPS avant de prédire
            return

        dt = t - self.last_imu_time
        self.last_imu_time = t
        if dt <= 0.0 or dt > 0.1:
            return  # pas de temps aberrant (message en retard, pause...) : on l'ignore

        a = msg.linear_acceleration
        accel_world = accel_world_from_imu(self.last_q, (a.x, a.y, a.z))
        self.kf.predict(accel_world, dt)

    # ---------- Correction : à chaque mesure du GPS ----------
    def on_gps(self, msg):
        if msg.status.status < NavSatStatus.STATUS_FIX:
            return  # pas de fix : position non fiable

        if self.origin is None:
            # La première position devient l'origine du repère local
            self.origin = (msg.latitude, msg.longitude, msg.altitude)
            self.get_logger().info(
                f'Origine fixée : lat {msg.latitude:.6f}, lon {msg.longitude:.6f}')

        pos = gps_to_enu(msg.latitude, msg.longitude, msg.altitude, *self.origin)

        # Incertitude du GPS : celle qu'il fournit, sinon la valeur par défaut
        if msg.position_covariance_type != NavSatFix.COVARIANCE_TYPE_UNKNOWN:
            R = np.array(msg.position_covariance).reshape(3, 3)
        else:
            R = np.eye(3) * self.sigma_gps**2

        self.kf.update(pos, R)

    # ---------- Publication de l'état estimé ----------
    def publish(self):
        if self.origin is None or self.last_q is None:
            return

        out = Odometry()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = 'odom'
        out.child_frame_id = 'base_link'

        px, py, pz = self.kf.position
        out.pose.pose.position.x = float(px)
        out.pose.pose.position.y = float(py)
        out.pose.pose.position.z = float(pz)
        w, x, y, z = self.last_q
        out.pose.pose.orientation.w = w
        out.pose.pose.orientation.x = x
        out.pose.pose.orientation.y = y
        out.pose.pose.orientation.z = z

        # Incertitude sur la position : le bloc 3x3 en haut à gauche de P
        cov = np.zeros((6, 6))
        cov[:3, :3] = self.kf.P[:3, :3]
        out.pose.covariance = cov.flatten().tolist()

        # Convention ROS : vitesse exprimée dans le repère du drone
        q_inverse = (w, -x, -y, -z)
        vx, vy, vz = rotate_body_to_world(q_inverse, self.kf.velocity)
        out.twist.twist.linear.x = float(vx)
        out.twist.twist.linear.y = float(vy)
        out.twist.twist.linear.z = float(vz)

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = KalmanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
