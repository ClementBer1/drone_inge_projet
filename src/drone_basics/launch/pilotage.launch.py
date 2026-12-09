"""Poste de pilotage : gestionnaire de missions + interface Qt.

Un drone, à lancer APRÈS drone.launch.py (avec with_gui:=false) :
    ros2 launch drone_basics pilotage.launch.py
Essaim : NE PAS utiliser ce fichier. Les gestionnaires de missions tournent à bord
(swarm.launch.py) et la station au sol passe par la radio simulée :
    ros2 launch drone_basics sol.launch.py nb_drones:=3
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration

from drone_basics.launch_drone import pilot_actions

CONFIG = os.path.expanduser('~/drone_inge_projet/src/drone_basics/config/mission_manager.yaml')


def pilots(context):
    n = int(LaunchConfiguration('nb_drones').perform(context))
    station = LaunchConfiguration('with_station').perform(context).lower() in ('true', '1')
    if n == 0:                          # un seul drone, sans espace de noms (comme avant)
        return pilot_actions(0, CONFIG, station=station)
    return [LogInfo(msg='Essaim : utiliser sol.launch.py (station au sol + radio). '
                        'Les gestionnaires de missions tournent déjà à bord (swarm.launch.py).')]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('with_station', default_value='true',
                              description='ouvrir la fenêtre du poste de pilotage'),
        DeclareLaunchArgument('nb_drones', default_value='0',
                              description='0 = un seul drone ; essaim : sol.launch.py'),
        OpaqueFunction(function=pilots),
    ])
