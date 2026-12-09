"""Capteur : IMU (accéléromètre + gyroscope), avec l'orientation estimée.

Entrées : /fmu/out/sensor_combined   (gyroscope et accéléromètre, repère FRD)
          /fmu/out/vehicle_attitude  (orientation, FRD dans NED)
Sortie  : /drone/imu                 (sensor_msgs/Imu, repère FLU)
"""

import rclpy
from rclpy.node import Node
from px4_msgs.msg import SensorCombined, VehicleAttitude
from sensor_msgs.msg import Imu

from drone_basics.common.px4_utils import (
    PX4_QOS, attitude_px4_to_ros, frd_to_flu, set_quaternion, is_valid,
)


class ImuReader(Node):
    def __init__(self):
        super().__init__('imu_reader')
        # Noms des topics PX4, modifiables au lancement si besoin
        self.declare_parameter('sensor_topic', '/fmu/out/sensor_combined')
        self.declare_parameter('attitude_topic', '/fmu/out/vehicle_attitude')
        self.declare_parameter('body_frame', 'base_link')
        self.body_frame = self.get_parameter('body_frame').value

        self.last_q = None  # dernière orientation reçue

        self.create_subscription(
            VehicleAttitude, self.get_parameter('attitude_topic').value,
            self.on_attitude, PX4_QOS)
        self.create_subscription(
            SensorCombined, self.get_parameter('sensor_topic').value,
            self.on_sensors, PX4_QOS)
        self.pub = self.create_publisher(Imu, '/drone/imu', 10)
        self.get_logger().info('imu_reader : publication sur /drone/imu')

    def on_attitude(self, msg):
        # On mémorise l'orientation, pour l'ajouter au prochain message IMU
        if is_valid(msg.q):
            self.last_q = attitude_px4_to_ros(msg.q)

    def on_sensors(self, msg):
        out = Imu()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.body_frame

        # Repère drone FRD (PX4) -> FLU (ROS)
        gx, gy, gz = frd_to_flu(msg.gyro_rad)
        ax, ay, az = frd_to_flu(msg.accelerometer_m_s2)
        out.angular_velocity.x = float(gx)
        out.angular_velocity.y = float(gy)
        out.angular_velocity.z = float(gz)
        out.linear_acceleration.x = float(ax)
        out.linear_acceleration.y = float(ay)
        out.linear_acceleration.z = float(az)

        if self.last_q is not None:
            set_quaternion(out.orientation, self.last_q)
        else:
            out.orientation_covariance[0] = -1.0  # convention ROS : orientation inconnue

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ImuReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
