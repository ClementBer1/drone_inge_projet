"""Poste de pilotage : gestionnaire de missions + interface Qt.

À lancer APRÈS drone.launch.py (avec with_gui:=false) :
    ros2 launch drone_basics pilotage.launch.py
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CONFIG = os.path.expanduser('~/drone_inge_projet/src/drone_basics/config/mission_manager.yaml')


def generate_launch_description():
    sim = {'use_sim_time': True}
    return LaunchDescription([
        DeclareLaunchArgument('with_station', default_value='true',
                              description='ouvrir la fenêtre du poste de pilotage'),
        Node(package='drone_basics', executable='mission_manager', name='mission_manager',
             parameters=[CONFIG, sim], output='screen'),
        Node(package='drone_basics', executable='ground_station', name='ground_station',
             parameters=[sim], output='screen',
             condition=IfCondition(LaunchConfiguration('with_station'))),
    ])
