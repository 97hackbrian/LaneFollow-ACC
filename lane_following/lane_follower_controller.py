#!/usr/bin/env python3
"""
Lane Following Controller for QCar2

Implements a Stanley controller with Ackermann kinematics for lane following.
Subscribes to lane detection errors and publishes motor commands.

QCar2 Specifications (Simulated at scale 1):
- Wheelbase: 2.6m (front axle at 1.30m, rear at -1.30m from body frame)
- Front axle height: 0.31m
- Steering via Ackermann geometry
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from qcar2_interfaces.msg import MotorCommands
import math


class LaneFollowerController(Node):
    """
    Stanley Controller for lane following with Ackermann kinematics.
    
    The Stanley controller computes steering angle as:
        δ = heading_error + arctan(k * crosstrack_error / velocity)
    
    Where:
        - heading_error: Angle between vehicle heading and lane direction
        - crosstrack_error: Lateral distance from lane center
        - k: Gain for crosstrack error
        - velocity: Current vehicle speed
    """

    def __init__(self):
        super().__init__('lane_follower_controller')

        # QCar2 parameters for simulated robot (scale 1)
        self.declare_parameter('wheelbase', 2.6)  # meters
        self.declare_parameter('max_steering_angle', 0.5)  # radians (~28.6 degrees)
        self.declare_parameter('min_steering_angle', -0.5)  # radians
        
        # Speed parameters (conservative values for safety)
        self.declare_parameter('cruise_speed', 0.1)  # m/s when lane detected
        self.declare_parameter('reduced_speed', 0.05)  # m/s when lane partially detected
        self.declare_parameter('stop_speed', 0.0)  # m/s when no lane detected

        # Stanley controller gains (tuned for slow speeds)
        self.declare_parameter('stanley_gain', 0.5)  # k for crosstrack error (reduced for stability)
        self.declare_parameter('heading_gain', 0.3)  # Gain for heading error
        self.declare_parameter('softening_constant', 0.1)  # Prevent division by zero

        # Control behavior
        self.declare_parameter('control_rate', 20.0)  # Hz
        self.declare_parameter('stop_on_no_lane', True)  # Stop if no lane detected

        # Get parameters
        self.wheelbase = self.get_parameter('wheelbase').value
        self.max_steering = self.get_parameter('max_steering_angle').value
        self.min_steering = self.get_parameter('min_steering_angle').value
        self.cruise_speed = self.get_parameter('cruise_speed').value
        self.reduced_speed = self.get_parameter('reduced_speed').value
        self.stop_speed = self.get_parameter('stop_speed').value
        self.stanley_gain = self.get_parameter('stanley_gain').value
        self.heading_gain = self.get_parameter('heading_gain').value
        self.softening = self.get_parameter('softening_constant').value
        self.control_rate = self.get_parameter('control_rate').value
        self.stop_on_no_lane = self.get_parameter('stop_on_no_lane').value

        # State variables
        self.lateral_offset = 0.0
        self.heading_error = 0.0
        self.lane_detected = 0.0
        self.current_speed = 0.0
        self.last_lane_time = self.get_clock().now()

        # Subscribe to lane error
        self.lane_error_sub = self.create_subscription(
            Float32MultiArray,
            '/lane/error',
            self.lane_error_callback,
            10
        )

        # Publisher for motor commands
        self.motor_cmd_pub = self.create_publisher(
            MotorCommands,
            '/qcar2_motor_speed_cmd',
            10
        )

        # Control loop timer
        self.control_timer = self.create_timer(
            1.0 / self.control_rate,
            self.control_loop
        )

        self.get_logger().info(
            f'Lane Follower Controller started\n'
            f'  Wheelbase: {self.wheelbase}m\n'
            f'  Stanley Gain: {self.stanley_gain}\n'
            f'  Cruise Speed: {self.cruise_speed} m/s'
        )

    def lane_error_callback(self, msg: Float32MultiArray):
        """
        Receive lane detection results.
        
        Data format: [lateral_offset, heading_error, lane_detected]
        - lateral_offset: Normalized (-1 to 1) lateral offset from lane center
        - heading_error: Heading error in radians
        - lane_detected: Confidence (0.0 = none, 0.5 = partial, 1.0 = full)
        """
        if len(msg.data) >= 3:
            self.lateral_offset = msg.data[0]
            self.heading_error = msg.data[1]
            self.lane_detected = msg.data[2]
            self.last_lane_time = self.get_clock().now()

    def control_loop(self):
        """
        Main control loop implementing Stanley controller.
        """
        # Check if lane data is stale (> 0.5 seconds)
        time_since_lane = (self.get_clock().now() - self.last_lane_time).nanoseconds / 1e9
        
        if time_since_lane > 0.5:
            # Stale data - use stopping behavior
            lane_confidence = 0.0
        else:
            lane_confidence = self.lane_detected

        # Determine target speed based on lane detection confidence
        if lane_confidence >= 0.9:
            target_speed = self.cruise_speed
        elif lane_confidence >= 0.4:
            target_speed = self.reduced_speed
        else:
            target_speed = self.stop_speed if self.stop_on_no_lane else self.reduced_speed

        # IMPORTANT: Ensure speed is always non-negative (no reverse)
        target_speed = max(0.0, target_speed)

        # Calculate Stanley steering angle
        steering_angle = self._calculate_stanley_steering(target_speed)

        # Clamp steering angle
        steering_angle = max(self.min_steering, min(self.max_steering, steering_angle))

        # Debug logging (throttled to avoid spam)
        self.get_logger().debug(
            f'Lane conf: {lane_confidence:.2f}, Speed: {target_speed:.3f}, '
            f'Steer: {steering_angle:.3f}, Offset: {self.lateral_offset:.3f}',
            throttle_duration_sec=0.5
        )

        # Publish motor command
        self._publish_motor_command(steering_angle, target_speed)

        # Update current speed for next iteration
        self.current_speed = target_speed

    def _calculate_stanley_steering(self, velocity: float) -> float:
        """
        Calculate steering angle using Stanley controller.
        
        Stanley control law:
            δ = heading_error + arctan(k * crosstrack_error / (v + softening))
        
        Args:
            velocity: Current vehicle velocity (m/s)
            
        Returns:
            Steering angle in radians
        """
        # Convert normalized lateral offset to meters
        # Assuming lane width ~3.5m, offset of 1.0 means ~1.75m from center
        crosstrack_error = self.lateral_offset * 1.75  # meters

        # Heading error term (already in radians)
        heading_term = self.heading_gain * self.heading_error

        # Crosstrack error term
        # Use softening constant to prevent division by zero at low speeds
        crosstrack_term = math.atan2(
            self.stanley_gain * crosstrack_error,
            velocity + self.softening
        )

        # Total steering angle
        steering_angle = heading_term + crosstrack_term

        return steering_angle

    def _publish_motor_command(self, steering_angle: float, speed: float):
        """
        Publish motor commands in QCar2 format.
        
        IMPORTANT: Matching fast_teleop.py exactly:
        - motor_names = ['motor_throttle', 'steering_angle']
        - values = [angle_value, speed_value]  <-- Order is INVERTED from names!
        
        This is how fast_teleop.py works, so we follow the same pattern.
        
        Args:
            steering_angle: Steering angle in radians
            speed: Target speed in m/s (always positive for forward)
        """
        motor_cmd = MotorCommands()
        
        # Match fast_teleop.py EXACTLY: values = [angle, speed]
        motor_cmd.motor_names = ['motor_throttle', 'steering_angle']
        motor_cmd.values = [float(-steering_angle), float(speed)]

        self.motor_cmd_pub.publish(motor_cmd)


def main(args=None):
    rclpy.init(args=args)
    node = LaneFollowerController()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Send stop command before shutting down
        stop_cmd = MotorCommands()
        stop_cmd.motor_names = ['steering_angle', 'motor_throttle']
        stop_cmd.values = [0.0, 0.0]
        node.motor_cmd_pub.publish(stop_cmd)
        
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
