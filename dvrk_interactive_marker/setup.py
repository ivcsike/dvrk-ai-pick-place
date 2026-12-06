from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'dvrk_interactive_marker'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'models'), glob('models/*.npz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Plajner Ivan',
    maintainer_email='ivan.plajner@gmail.com',
    description='Megfoghato, mozgathato interaktiv marker es pick & place a dVRK szimulatorhoz',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'marker_server = dvrk_interactive_marker.marker_server:main',
            'psm_pick_place = dvrk_interactive_marker.psm_pick_place:main',
            'fake_psm = dvrk_interactive_marker.fake_psm:main',
            'train_grasp_model = dvrk_interactive_marker.train_grasp_model:main',
            'nl_command_node = dvrk_interactive_marker.nl_command_node:main',
            'nl_chat = dvrk_interactive_marker.nl_chat:main',
            'rl_pilot = dvrk_interactive_marker.rl_pilot:main',
            'train_rl = dvrk_interactive_marker.train_rl:main',
        ],
    },
)
