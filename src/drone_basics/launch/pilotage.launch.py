"""Poste de pilotage : gestionnaire de missions + interface Qt.

Un drone, à lancer APRÈS drone.launch.py (avec with_gui:=false) :
    ros2 launch drone_basics pilotage.launch.py
Essaim, à lancer APRÈS swarm.launch.py :
    ros2 launch drone_basics pilotage.launch.py nb_drones:=3
    -> un gestionnaire de missions et un poste de pilotage PAR drone (/uav_1, /uav_2...).
       Altitudes par défaut décalées (4 m, 6 m, 8 m...) pour que les drones, qui ne se
       connaissent pas encore, ne se croisent pas à la même hauteur.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

from drone_basics.launch_drone import pilot_actions

CONFIG = os.path.expanduser('~/drone_inge_projet/src/drone_basics/config/mission_manager.yaml')
ALTITUDE_STEP = 2.0   # m entre les altitudes par défaut de deux drones


def pilots(context):
    n = int(LaunchConfiguration('nb_drones').perform(context))
    station = LaunchConfiguration('with_station').perform(context).lower() in ('true', '1')
    if n == 0:                          # un seul drone, sans espace de noms (comme avant)
        return pilot_actions(0, CONFIG, station=station)
    actions = []
    for i in range(1, n + 1):
        actions += pilot_actions(i, CONFIG, station=station,
                                 altitude=4.0 + ALTITUDE_STEP * (i - 1))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('with_station', default_value='true',
                              description='ouvrir la fenêtre du poste de pilotage'),
        DeclareLaunchArgument('nb_drones', default_value='0',
                              description='0 = un seul drone (drone.launch.py), '
                                          'n = essaim de n drones (swarm.launch.py)'),
        OpaqueFunction(function=pilots),
    ])
