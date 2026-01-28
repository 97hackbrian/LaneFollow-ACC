#!/usr/bin/env python3
"""
Launch file for QCar2 Lane Following system.

Launches both the lane detector and lane following controller nodes.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Declare launch arguments
    camera_topic_arg = DeclareLaunchArgument(
        'camera_topic',
        default_value='/camera/color_image',
        description='Camera image topic to subscribe to'
    )

    use_compressed_arg = DeclareLaunchArgument(
        'use_compressed',
        default_value='false',
        description='Whether to use compressed image topic'
    )

    cruise_speed_arg = DeclareLaunchArgument(
        'cruise_speed',
        default_value='0.1',
        description='Cruise speed when lane is detected (m/s)'
    )

    stanley_gain_arg = DeclareLaunchArgument(
        'stanley_gain',
        default_value='0.5',
        description='Stanley controller gain for crosstrack error'
    )

    publish_debug_arg = DeclareLaunchArgument(
        'publish_debug',
        default_value='true',
        description='Publish debug visualization images'
    )

    # Lane Detector Node
    lane_detector_node = Node(
        package='qcar2_lane_following',
        executable='lane_detector',
        name='lane_detector',
        output='screen',
        parameters=[{
            'camera_topic': LaunchConfiguration('camera_topic'),
            'use_compressed': LaunchConfiguration('use_compressed'),
            'publish_debug_image': LaunchConfiguration('publish_debug'),
            'roi_top_percent': 0.4,
            'roi_bottom_percent': 1.0,
            'canny_low': 50,
            'canny_high': 150,
            'hough_threshold': 50,
            'hough_min_line_length': 50,
            'hough_max_line_gap': 100,
        }]
    )

    # Lane Follower Controller Node
    lane_follower_node = Node(
        package='qcar2_lane_following',
        executable='lane_follower',
        name='lane_follower',
        output='screen',
        parameters=[{
            'wheelbase': 2.6,  # Simulated QCar2
            'max_steering_angle': 0.5,
            'min_steering_angle': -0.5,
            'cruise_speed': LaunchConfiguration('cruise_speed'),
            'reduced_speed': 0.05,
            'stop_speed': 0.0,
            'stanley_gain': LaunchConfiguration('stanley_gain'),
            'heading_gain': 1.0,
            'softening_constant': 0.1,
            'control_rate': 20.0,
            'stop_on_no_lane': True,
        }]
    )

    return LaunchDescription([
        # Launch arguments
        camera_topic_arg,
        use_compressed_arg,
        cruise_speed_arg,
        stanley_gain_arg,
        publish_debug_arg,
        # Nodes
        lane_detector_node,
        lane_follower_node,
    ])
