#!/usr/bin/env python3
"""
Lane Detection Node for QCar2

Enhanced lane detection using multiple techniques:
- Yellow line detection (HSV color filtering) for dashed lane markers
- Road segmentation (gray road vs white non-drivable areas)
- Edge detection for road boundaries

Publishes lane error (lateral offset and heading error) for the controller.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
import cv2
import numpy as np
import math


class LaneDetector(Node):
    """ROS2 Node for lane detection using OpenCV with color-based detection."""

    def __init__(self):
        super().__init__('lane_detector')

        # Declare parameters
        self.declare_parameter('camera_topic', '/camera/color_image')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('roi_top_percent', 0.78)
        self.declare_parameter('roi_bottom_percent', 0.8)
        self.declare_parameter('roi_left_percent', 0.1)   # Crop left side (0.0 = no crop)
        self.declare_parameter('roi_right_percent', 0.9)  # Crop right side (1.0 = no crop)
        self.declare_parameter('publish_debug_image', True)
        
        # Yellow line detection parameters (HSV)
        self.declare_parameter('yellow_h_low', 15)
        self.declare_parameter('yellow_h_high', 35)
        self.declare_parameter('yellow_s_low', 80)
        self.declare_parameter('yellow_s_high', 255)
        self.declare_parameter('yellow_v_low', 80)
        self.declare_parameter('yellow_v_high', 255)
        
        # Road color parameters (gray asphalt in HSV)
        self.declare_parameter('road_s_max', 50)  # Low saturation for gray
        self.declare_parameter('road_v_low', 60)
        self.declare_parameter('road_v_high', 180)
        
        # White boundary detection
        self.declare_parameter('white_v_threshold', 200)

        # Get parameters
        camera_topic = self.get_parameter('camera_topic').value
        use_compressed = self.get_parameter('use_compressed').value
        self.roi_top = self.get_parameter('roi_top_percent').value
        self.roi_bottom = self.get_parameter('roi_bottom_percent').value
        self.roi_left = self.get_parameter('roi_left_percent').value
        self.roi_right = self.get_parameter('roi_right_percent').value
        self.publish_debug = self.get_parameter('publish_debug_image').value
        
        # Yellow thresholds
        self.yellow_lower = np.array([
            self.get_parameter('yellow_h_low').value,
            self.get_parameter('yellow_s_low').value,
            self.get_parameter('yellow_v_low').value
        ])
        self.yellow_upper = np.array([
            self.get_parameter('yellow_h_high').value,
            self.get_parameter('yellow_s_high').value,
            self.get_parameter('yellow_v_high').value
        ])
        
        # Road (gray) thresholds
        self.road_s_max = self.get_parameter('road_s_max').value
        self.road_v_low = self.get_parameter('road_v_low').value
        self.road_v_high = self.get_parameter('road_v_high').value
        
        # White threshold
        self.white_v_threshold = self.get_parameter('white_v_threshold').value

        # CV Bridge
        self.bridge = CvBridge()

        # Subscribe to camera topic
        if use_compressed:
            self.subscription = self.create_subscription(
                CompressedImage,
                camera_topic,
                self.compressed_image_callback,
                10
            )
        else:
            self.subscription = self.create_subscription(
                Image,
                camera_topic,
                self.image_callback,
                10
            )

        # Publishers
        self.lane_error_pub = self.create_publisher(
            Float32MultiArray,
            '/lane/error',
            10
        )

        if self.publish_debug:
            self.debug_image_pub = self.create_publisher(
                Image,
                '/lane/debug_image',
                10
            )

        self.get_logger().info(f'Lane Detector started, subscribing to: {camera_topic}')

    def compressed_image_callback(self, msg: CompressedImage):
        """Handle compressed image messages."""
        try:
            if msg.data is None or len(msg.data) == 0:
                self.get_logger().warn('Received empty compressed image', throttle_duration_sec=5.0)
                return
            np_arr = np.frombuffer(msg.data, np.uint8)
            cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if cv_image is None:
                self.get_logger().warn('Failed to decode compressed image', throttle_duration_sec=5.0)
                return
            self.process_image(cv_image)
        except Exception as e:
            self.get_logger().error(f'Error processing compressed image: {e}')

    def image_callback(self, msg: Image):
        """Handle raw image messages."""
        try:
            if msg.data is None or len(msg.data) == 0:
                self.get_logger().warn('Received empty image', throttle_duration_sec=5.0)
                return
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if cv_image is None:
                self.get_logger().warn('Failed to convert image', throttle_duration_sec=5.0)
                return
            self.process_image(cv_image)
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def process_image(self, image: np.ndarray):
        """
        Main image processing pipeline for lane detection.
        Uses color-based detection for yellow lines and road boundaries.
        """
        height, width = image.shape[:2]

        # Convert to HSV for color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Create ROI mask
        roi_mask = self._create_roi_mask(height, width)

        # Method 1: Detect yellow lane markers
        yellow_mask = self._detect_yellow_lines(hsv)
        yellow_masked = cv2.bitwise_and(yellow_mask, roi_mask)

        # Method 2: Detect road boundaries (gray road vs white areas)
        road_mask, boundary_mask = self._detect_road_boundaries(hsv)
        boundary_masked = cv2.bitwise_and(boundary_mask, roi_mask)

        # Combine both detection methods
        combined_mask = cv2.bitwise_or(yellow_masked, boundary_masked)

        # Find lane center using the combined mask
        lateral_offset, heading_error, lane_detected, lane_info = self._calculate_lane_center(
            combined_mask, yellow_masked, boundary_masked, width, height
        )

        # Publish lane error
        error_msg = Float32MultiArray()
        error_msg.data = [float(lateral_offset), float(heading_error), float(lane_detected)]
        self.lane_error_pub.publish(error_msg)

        # Publish debug image if enabled
        if self.publish_debug:
            debug_image = self._create_debug_image(
                image, yellow_masked, boundary_masked, road_mask,
                lateral_offset, heading_error, lane_detected, lane_info
            )
            debug_msg = self.bridge.cv2_to_imgmsg(debug_image, encoding='bgr8')
            self.debug_image_pub.publish(debug_msg)

    def _create_roi_mask(self, height: int, width: int) -> np.ndarray:
        """Create a trapezoidal region of interest mask with horizontal crop."""
        mask = np.zeros((height, width), dtype=np.uint8)

        top_y = int(height * self.roi_top)
        bottom_y = int(height * self.roi_bottom)
        
        # Horizontal crop boundaries
        left_x = int(width * self.roi_left)
        right_x = int(width * self.roi_right)
        
        # Trapezoid vertices (narrower to focus on current lane)
        # The trapezoid narrows at the top to follow perspective
        crop_width = right_x - left_x
        vertices = np.array([[
            (left_x, bottom_y),
            (left_x + int(crop_width * 0.25), top_y),
            (left_x + int(crop_width * 0.75), top_y),
            (right_x, bottom_y)
        ]], dtype=np.int32)
        
        cv2.fillPoly(mask, vertices, 255)
        return mask

    def _detect_yellow_lines(self, hsv: np.ndarray) -> np.ndarray:
        """
        Detect yellow lane markers using HSV color filtering.
        """
        # Create mask for yellow color
        yellow_mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        
        # Clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
        
        return yellow_mask

    def _detect_road_boundaries(self, hsv: np.ndarray) -> tuple:
        """
        Detect road (gray asphalt) and find boundaries with white areas.
        
        Returns:
            tuple: (road_mask, boundary_mask)
        """
        h, s, v = cv2.split(hsv)
        
        # Road mask: low saturation (gray), medium value
        road_mask = cv2.inRange(hsv, 
            np.array([0, 0, self.road_v_low]),
            np.array([180, self.road_s_max, self.road_v_high])
        )
        
        # White areas: very high value, low saturation
        white_mask = cv2.inRange(hsv,
            np.array([0, 0, self.white_v_threshold]),
            np.array([180, 50, 255])
        )
        
        # Find edges between road and white (boundaries)
        # Dilate road mask and find intersection with white areas
        kernel = np.ones((5, 5), np.uint8)
        road_dilated = cv2.dilate(road_mask, kernel, iterations=2)
        
        # Boundary is where dilated road meets white
        boundary_mask = cv2.bitwise_and(road_dilated, white_mask)
        
        # Also detect edges at road boundaries using Canny
        road_blurred = cv2.GaussianBlur(road_mask, (5, 5), 0)
        road_edges = cv2.Canny(road_blurred, 50, 150)
        
        # Combine boundary detection methods
        boundary_mask = cv2.bitwise_or(boundary_mask, road_edges)
        
        return road_mask, boundary_mask

    def _calculate_lane_center(
        self,
        combined_mask: np.ndarray,
        yellow_mask: np.ndarray,
        boundary_mask: np.ndarray,
        width: int,
        height: int
    ) -> tuple:
        """
        Calculate lane center using horizontal scanning.
        
        Scans multiple horizontal lines to find lane boundaries and calculates
        the center of the drivable area.
        """
        center_x = width / 2
        
        # Scan at multiple heights
        scan_heights = [
            int(height * 0.9),  # Bottom (closest)
            int(height * 0.75),
            int(height * 0.6),
        ]
        
        left_boundaries = []
        right_boundaries = []
        
        for scan_y in scan_heights:
            # Get the row of pixels
            row = combined_mask[scan_y, :]
            
            # Find all non-zero positions (detected lane/boundary)
            nonzero = np.nonzero(row)[0]
            
            if len(nonzero) > 0:
                # Find leftmost and rightmost detections
                left_positions = nonzero[nonzero < center_x]
                right_positions = nonzero[nonzero >= center_x]
                
                if len(left_positions) > 0:
                    # Take the rightmost point on the left side (closest to center)
                    left_boundaries.append((left_positions[-1], scan_y))
                
                if len(right_positions) > 0:
                    # Take the leftmost point on the right side (closest to center)
                    right_boundaries.append((right_positions[0], scan_y))
        
        # Calculate lane center and errors
        lane_info = {
            'left': left_boundaries,
            'right': right_boundaries,
            'scan_heights': scan_heights
        }
        
        if len(left_boundaries) > 0 and len(right_boundaries) > 0:
            # Both sides detected - calculate center
            left_x_avg = np.mean([p[0] for p in left_boundaries])
            right_x_avg = np.mean([p[0] for p in right_boundaries])
            
            lane_center = (left_x_avg + right_x_avg) / 2
            lateral_offset = (lane_center - center_x) / (width / 2)
            
            # Calculate heading from position changes
            heading_error = self._calculate_heading(left_boundaries, right_boundaries)
            
            return lateral_offset, heading_error, 1.0, lane_info
            
        elif len(left_boundaries) > 0:
            # Only left boundary - stay to center-right of it
            left_x_avg = np.mean([p[0] for p in left_boundaries])
            target_x = left_x_avg + (width * 0.15)  # Offset to right
            lateral_offset = (target_x - center_x) / (width / 2)
            heading_error = self._calculate_heading_single(left_boundaries, is_left=True)
            
            return lateral_offset, heading_error, 0.6, lane_info
            
        elif len(right_boundaries) > 0:
            # Only right boundary - stay to center-left of it
            right_x_avg = np.mean([p[0] for p in right_boundaries])
            target_x = right_x_avg - (width * 0.15)  # Offset to left
            lateral_offset = (target_x - center_x) / (width / 2)
            heading_error = self._calculate_heading_single(right_boundaries, is_left=False)
            
            return lateral_offset, heading_error, 0.6, lane_info

        return 0.0, 0.0, 0.0, lane_info

    def _calculate_heading(self, left_boundaries: list, right_boundaries: list) -> float:
        """Calculate heading error from lane boundaries."""
        if len(left_boundaries) < 2 and len(right_boundaries) < 2:
            return 0.0
        
        # Use the lane center at different heights to determine heading
        centers = []
        all_heights = set([p[1] for p in left_boundaries] + [p[1] for p in right_boundaries])
        
        for h in sorted(all_heights):
            left_at_h = [p[0] for p in left_boundaries if p[1] == h]
            right_at_h = [p[0] for p in right_boundaries if p[1] == h]
            
            if left_at_h and right_at_h:
                centers.append((np.mean(left_at_h) + np.mean(right_at_h)) / 2)
        
        if len(centers) >= 2:
            # Positive heading = lane curves right (need to steer right)
            dx = centers[0] - centers[-1]  # Bottom - Top
            dy = sorted(all_heights)[0] - sorted(all_heights)[-1]
            if abs(dy) > 10:
                return math.atan2(dx, abs(dy)) * 0.5  # Reduced gain
        
        return 0.0

    def _calculate_heading_single(self, boundaries: list, is_left: bool) -> float:
        """Calculate heading from a single boundary line."""
        if len(boundaries) < 2:
            return 0.0
        
        # Sort by y (height)
        sorted_bounds = sorted(boundaries, key=lambda p: p[1])
        
        # Calculate slope
        dx = sorted_bounds[-1][0] - sorted_bounds[0][0]
        dy = sorted_bounds[-1][1] - sorted_bounds[0][1]
        
        if abs(dy) > 10:
            angle = math.atan2(dx, abs(dy))
            # Adjust based on which side
            return angle * 0.3  # Reduced influence
        
        return 0.0

    def _create_debug_image(
        self,
        image: np.ndarray,
        yellow_mask: np.ndarray,
        boundary_mask: np.ndarray,
        road_mask: np.ndarray,
        lateral_offset: float,
        heading_error: float,
        lane_detected: float,
        lane_info: dict
    ) -> np.ndarray:
        """Create a debug visualization image."""
        height, width = image.shape[:2]
        
        # Create color overlays
        debug_img = image.copy()
        
        # Overlay road detection in semi-transparent blue
        road_overlay = np.zeros_like(debug_img)
        road_overlay[:, :, 0] = road_mask  # Blue channel
        debug_img = cv2.addWeighted(debug_img, 0.8, road_overlay, 0.2, 0)
        
        # Draw yellow detections in yellow
        debug_img[yellow_mask > 0] = (0, 255, 255)
        
        # Draw boundary detections in magenta
        debug_img[boundary_mask > 0] = (255, 0, 255)
        
        # Draw detected boundary points
        for x, y in lane_info.get('left', []):
            cv2.circle(debug_img, (int(x), int(y)), 5, (0, 255, 0), -1)
        for x, y in lane_info.get('right', []):
            cv2.circle(debug_img, (int(x), int(y)), 5, (0, 0, 255), -1)
        
        # Draw scan lines
        for scan_y in lane_info.get('scan_heights', []):
            cv2.line(debug_img, (0, scan_y), (width, scan_y), (100, 100, 100), 1)
        
        # Draw center and offset
        center_x = width // 2
        cv2.line(debug_img, (center_x, height), (center_x, int(height * 0.4)), (255, 255, 0), 2)
        
        offset_x = int(center_x + lateral_offset * (width / 2))
        cv2.line(debug_img, (offset_x, height), (offset_x, int(height * 0.4)), (0, 255, 255), 2)
        
        # Text overlay
        status = "FULL" if lane_detected >= 0.9 else ("PARTIAL" if lane_detected > 0.3 else "NONE")
        color = (0, 255, 0) if lane_detected >= 0.5 else (0, 0, 255)
        
        cv2.putText(debug_img, f"Lane: {status}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(debug_img, f"Offset: {lateral_offset:.3f}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(debug_img, f"Heading: {math.degrees(heading_error):.1f} deg", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(debug_img, f"L:{len(lane_info.get('left',[]))} R:{len(lane_info.get('right',[]))}", 
                    (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return debug_img


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetector()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
