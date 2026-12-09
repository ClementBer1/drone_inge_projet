"""STATION AU SOL de l'essaim : radio simulée + fusion des cartes + poste de flotte.

À lancer avec swarm.launch.py (qui lance tout ce qui est À BORD des drones) :
    ros2 launch drone_basics sol.launch.py nb_drones:=3

  radio         (comm/radio_link.py)  seul passage entre les drones (/uav_n) et le sol (/sol)
  fusion_carte  (comm/fusion_carte.py) une seule carte à partir des cartes des drones
  poste_flotte  (ui/poste_flotte.py)  la fenêtre de pilotage de toute la flotte
Réglages de la radio (portée, pertes, débit...) : config/radio.yaml.

Options :
    nb_drones:=3          drones uav_1 .. uav_n
    with_station:=false   sans la fenêtre (radio et fusion seulement)
    use_sim_time:=false   la station suit l'heure réelle (pas /clock)
    map_size:=300.0       côté (m) de la carte fusionnée, centrée sur le départ du drone 1
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from drone_basics.launch_drone import namespace


def ground(context):
    n = int(LaunchConfiguration('nb_drones').perform(context))
    drones = ','.join(namespace(i) for i in range(1, n + 1))
    station = LaunchConfiguration('with_station').perform(context).lower() in ('true', '1')
    # La station au sol vit en temps réel (comme une vraie) : elle ne dépend pas de /clock,
    # donc elle marche même si la simulation est en pause ou lancée après elle.
    sim = {'use_sim_time': LaunchConfiguration('use_sim_time').perform(context).lower()
           in ('true', '1')}
    radio_cfg = os.path.join(get_package_share_directory('drone_basics'), 'config', 'radio.yaml')
    actions = [
        Node(package='drone_basics', executable='radio_link', name='radio',
             parameters=[radio_cfg, {'drones': drones}, sim], output='screen'),
        Node(package='drone_basics', executable='fusion_carte', name='fusion_carte',
             namespace='sol', output='screen',
             parameters=[{'drones': drones,
                          'size_m': float(LaunchConfiguration('map_size').perform(context))},
                         sim]),
    ]
    if station:
        actions.append(Node(package='drone_basics', executable='poste_flotte',
                            name='poste_flotte', namespace='sol', output='screen',
                            parameters=[{'drones': drones}, sim]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('nb_drones', default_value='3', description='Nombre de drones'),
        DeclareLaunchArgument('with_station', default_value='true',
                              description='Ouvrir le poste de pilotage de la flotte'),
        DeclareLaunchArgument('map_size', default_value='300.0',
                              description='Côté (m) de la carte fusionnée'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='Station à l\'heure de la simulation (/clock)'),
        OpaqueFunction(function=ground),
    ])
