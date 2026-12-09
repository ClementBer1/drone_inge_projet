"""Capteur : odométrie (position, orientation, vitesses estimées par l'EKF2 de PX4).

Entrée : /fmu/out/vehicle_odometry   (px4_msgs/VehicleOdometry, repères NED/FRD)
Sortie : /drone/odom                 (nav_msgs/Odometry, repères ENU/FLU)
"""

import rclpy
from rclpy.node import Node
from px4_msgs.msg import VehicleOdometry
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

from drone_basics.common.px4_utils import (
    PX4_QOS, attitude_px4_to_ros, ned_to_enu, frd_to_flu,
    q_rotate, q_conj, set_quaternion, is_valid,
)


class OdometryReader(Node):
    def __init__(self):
        super().__init__('odometry_reader')
        self.declare_parameter('px4_topic', '/fmu/out/vehicle_odometry')
        self.declare_parameter('world_frame', 'odom')
        self.declare_parameter('body_frame', 'base_link')
        self.world_frame = self.get_parameter('world_frame').value
        self.body_frame = self.get_parameter('body_frame').value

        self.create_subscription(
            VehicleOdometry, self.get_parameter('px4_topic').value, self.callback, PX4_QOS)
        self.pub = self.create_publisher(Odometry, '/drone/odom', 10)
        # Diffusion de la position du drone dans l'arbre des repères (TF)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.get_logger().info('odometry_reader : publication sur /drone/odom')

    def callback(self, msg):
        # PX4 met NaN tant que l'estimation n'est pas prête : on ne publie rien
        if not (is_valid(msg.position) and is_valid(msg.q)):
            return

        q = attitude_px4_to_ros(msg.q)

        out = Odometry()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.world_frame    # la position est dans le repère du monde
        out.child_frame_id = self.body_frame       # les vitesses sont dans le repère du drone

        # Position : NED -> ENU (z positif vers le haut)
        x, y, z = ned_to_enu(msg.position)
        out.pose.pose.position.x = float(x)
        out.pose.pose.position.y = float(y)
        out.pose.pose.position.z = float(z)
        set_quaternion(out.pose.pose.orientation, q)

        # Vitesse linéaire, exprimée dans le repère du drone (convention ROS)
        if is_valid(msg.velocity):
            if msg.velocity_frame == VehicleOdometry.VELOCITY_FRAME_BODY_FRD:
                vx, vy, vz = frd_to_flu(msg.velocity)
            else:
                # Cas habituel : vitesse dans le monde NED -> ENU -> repère du drone
                vx, vy, vz = q_rotate(q_conj(q), ned_to_enu(msg.velocity))
            out.twist.twist.linear.x = float(vx)
            out.twist.twist.linear.y = float(vy)
            out.twist.twist.linear.z = float(vz)

        # Vitesse angulaire : FRD -> FLU
        if is_valid(msg.angular_velocity):
            wx, wy, wz = frd_to_flu(msg.angular_velocity)
            out.twist.twist.angular.x = float(wx)
            out.twist.twist.angular.y = float(wy)
            out.twist.twist.angular.z = float(wz)

        self.pub.publish(out)

        # Même information, sous forme de transformation odom -> base_link
        tf = TransformStamped()
        tf.header = out.header
        tf.child_frame_id = out.child_frame_id
        tf.transform.translation.x = out.pose.pose.position.x
        tf.transform.translation.y = out.pose.pose.position.y
        tf.transform.translation.z = out.pose.pose.position.z
        tf.transform.rotation = out.pose.pose.orientation
        self.tf_broadcaster.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = OdometryReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
