from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'qcar2_lane_following'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hackbrian',
    maintainer_email='hackbrian@todo.todo',
    description='Lane following controller for QCar2 with Stanley controller and Ackermann kinematics',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'lane_detector = lane_following.lane_detector:main',
            'lane_follower = lane_following.lane_follower_controller:main',
        ],
    },
)
