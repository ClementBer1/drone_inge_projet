from glob import glob
from setuptools import setup, find_packages

package_name = 'drone_basics'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Clement',
    maintainer_email='clement@example.com',
    description='Projet drone ingé : capteurs, traitement et estimation',
    license='MIT',
    entry_points={
        'console_scripts': [
            # Capteurs
            'imu_reader = drone_basics.sensors.sensor_imu.imu_reader:main',
            'face_detector = drone_basics.processors.face.face_detector:main',
            'gesture_node = drone_basics.processors.gesture.gesture_node:main',
            'webcam_reader = drone_basics.sensors.sensor_webcam.webcam_reader:main',
            'gps_reader = drone_basics.sensors.sensor_gps.gps_reader:main',
            'battery_reader = drone_basics.sensors.sensor_battery.battery_reader:main',
            'odometry_reader = drone_basics.sensors.sensor_odom.odometry_reader:main',
            # Traitement
            'kalman_node = drone_basics.processors.kalman.kalman_node:main',
            # Contrôle
            'waypoint_mission = drone_basics.control.waypoint_mission:main',
            'coverage_mission = drone_basics.control.coverage_mission:main',
            'search_mission = drone_basics.control.search_mission:main',
            'goto_mission = drone_basics.control.goto_mission:main',
            'fast_mission = drone_basics.control.fast_mission:main',
            'follow_person = drone_basics.control.follow_person:main',
            'mission_manager = drone_basics.control.mission_manager:main',
            'ground_station = drone_basics.ui.ground_station:main',
            'explore_mission = drone_basics.control.explore_mission:main',
            'dashboard = drone_basics.ui.dashboard:main',
            'person_identifier = drone_basics.processors.identity.person_identifier:main',
            'identify_mission = drone_basics.control.identify_mission:main',
            'mission_map = drone_basics.ui.mission_map:main',
            'fpv_view = drone_basics.ui.fpv_view:main',
            'cloud_filter = drone_basics.processors.cloud_filter.cloud_filter_node:main',
            'yolo_detector = drone_basics.processors.detector.yolo_detector:main',
            'object_locator = drone_basics.processors.object_locator.object_locator_node:main',
            'target_tracker = drone_basics.processors.target.target_tracker:main',
            # Essaim : radio simulée et station au sol
            'radio_link = drone_basics.comm.radio_link:main',
            'fusion_carte = drone_basics.comm.fusion_carte:main',
            'poste_flotte = drone_basics.ui.poste_flotte:main',
        ],
    },
)
