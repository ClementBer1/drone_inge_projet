"""Capteur : batterie.

Entrée : /fmu/out/battery_status_v1  (px4_msgs/BatteryStatus, version 1 du message)
Sortie : /drone/battery              (sensor_msgs/BatteryState)
"""

import math

import rclpy
from rclpy.node import Node
from px4_msgs.msg import BatteryStatus
from sensor_msgs.msg import BatteryState

from drone_basics.common.px4_utils import PX4_QOS


class BatteryReader(Node):
    def __init__(self):
        super().__init__('battery_reader')
        # Le message BatteryStatus est en version 1 : PX4 ajoute _v1 au nom du topic
        self.declare_parameter('px4_topic', '/fmu/out/battery_status_v1')

        self.create_subscription(
            BatteryStatus, self.get_parameter('px4_topic').value, self.callback, PX4_QOS)
        self.pub = self.create_publisher(BatteryState, '/drone/battery', 10)
        self.get_logger().info('battery_reader : publication sur /drone/battery')

    def callback(self, msg):
        out = BatteryState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.present = bool(msg.connected)
        out.voltage = float(msg.voltage_v)
        # Convention ROS : courant négatif quand la batterie se décharge.
        # PX4 met une valeur négative quand il ne connaît pas le courant : on met NaN.
        out.current = -float(msg.current_a) if msg.current_a >= 0.0 else math.nan
        # PX4 : remaining entre 0 et 1, ou négatif si inconnu
        out.percentage = float(msg.remaining) if msg.remaining >= 0.0 else math.nan
        out.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
        out.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LIPO
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = BatteryReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
