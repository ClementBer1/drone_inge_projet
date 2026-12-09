"""Capteur : GPS (GNSS).

Entrée : /fmu/out/vehicle_gnss   (px4_msgs/VehicleGnss)
Sortie : /drone/gps              (sensor_msgs/NavSatFix)
"""

import rclpy
from rclpy.node import Node
from px4_msgs.msg import VehicleGnss, SensorGnss
from sensor_msgs.msg import NavSatFix, NavSatStatus

from drone_basics.common.px4_utils import PX4_QOS, is_valid


class GpsReader(Node):
    def __init__(self):
        super().__init__('gps_reader')
        self.declare_parameter('px4_topic', '/fmu/out/vehicle_gnss')
        self.declare_parameter('frame', 'gps_link')
        self.frame = self.get_parameter('frame').value

        self.create_subscription(
            VehicleGnss, self.get_parameter('px4_topic').value, self.callback, PX4_QOS)
        self.pub = self.create_publisher(NavSatFix, '/drone/gps', 10)
        self.get_logger().info('gps_reader : publication sur /drone/gps')

    def callback(self, msg):
        gnss = msg.receiver  # la mesure du récepteur GPS choisi par PX4

        # On ne publie pas de position invalide
        if not is_valid((gnss.latitude, gnss.longitude, gnss.altitude_ellipsoid)):
            return

        out = NavSatFix()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.frame

        # Le "fix" : le GPS capte-t-il assez de satellites pour se positionner ?
        has_fix = gnss.fix_type >= SensorGnss.FIX_TYPE_2D and msg.usable
        out.status.status = NavSatStatus.STATUS_FIX if has_fix else NavSatStatus.STATUS_NO_FIX
        out.status.service = NavSatStatus.SERVICE_GPS

        out.latitude = float(gnss.latitude)
        out.longitude = float(gnss.longitude)
        # Convention ROS : altitude au-dessus de l'ellipsoïde WGS84
        out.altitude = float(gnss.altitude_ellipsoid)

        # Précision : écarts-types horizontal (eph) et vertical (epv), en mètres.
        # La covariance est le carré de l'écart-type.
        if is_valid((gnss.eph, gnss.epv)):
            out.position_covariance[0] = float(gnss.eph) ** 2   # Est
            out.position_covariance[4] = float(gnss.eph) ** 2   # Nord
            out.position_covariance[8] = float(gnss.epv) ** 2   # Haut
            out.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = GpsReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
