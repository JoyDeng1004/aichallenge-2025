#!/usr/bin/env python3
import time
import numpy as np
import cv2
from cv_bridge import CvBridge

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import LaserScan, Image, CameraInfo
from autoware_auto_control_msgs.msg import AckermannControlCommand
import message_filters
from tf2_ros import Buffer, TransformListener

from tiny_lidar_net_controller_core import TinyLidarNetCore


class TinyLidarNetNode(Node):
    """ROS 2 Node for TinyLidarNet autonomous driving control.

    This node subscribes to LaserScan messages, processes them using the
    TinyLidarNetCore logic, and publishes AckermannControlCommand messages.
    """

    def __init__(self):
        super().__init__('tiny_lidar_net_node')

        # --- Parameter Declaration ---
        self.declare_parameter('log_interval_sec', 5.0)
        self.declare_parameter('model.input_dim', 1080)
        self.declare_parameter('model.output_dim', 2)
        self.declare_parameter('model.architecture', 'TinyLidarImageNet')  # Default updated
        self.declare_parameter('model.ckpt_path', '')
        self.declare_parameter('max_range', 30.0)
        self.declare_parameter('acceleration', 0.1)
        self.declare_parameter('control_mode', 'ai')
        self.declare_parameter('debug', False)

        # --- Initialization ---
        input_dim = self.get_parameter('model.input_dim').value
        output_dim = self.get_parameter('model.output_dim').value
        architecture = self.get_parameter('model.architecture').value
        ckpt_path = self.get_parameter('model.ckpt_path').value
        max_range = self.get_parameter('max_range').value
        acceleration = self.get_parameter('acceleration').value
        control_mode = self.get_parameter('control_mode').value
        
        self.debug = self.get_parameter('debug').value
        self.log_interval = self.get_parameter('log_interval_sec').value
        self.bridge = CvBridge()

        try:
            self.core = TinyLidarNetCore(
                input_dim=input_dim,
                output_dim=output_dim,
                architecture=architecture,
                ckpt_path=ckpt_path,
                acceleration=acceleration,
                control_mode=control_mode,
                max_range=max_range
            )
            self.get_logger().info(
                f"Core initialized. Arch: {architecture}, MaxRange: {max_range}"
            )
        except Exception as e:
            self.get_logger().error(f"Failed to initialize core logic: {e}")
            raise e

        # --- TF & Camera Info ---
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.K = None
        self.T_cam_lidar = None

        # --- Communication Setup ---
        self.inference_times = []
        self.last_log_time = self.get_clock().now()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # --- Subscribers ---
        # Camera Info (One-shot)
        self.create_subscription(CameraInfo, "/sensing/camera/camera_info", self.info_callback, qos)

        # Synced Subscribers
        self.scan_sub = message_filters.Subscriber(self, LaserScan, "/sensing/lidar/scan", qos_profile=qos)
        self.image_sub = message_filters.Subscriber(self, Image, "/sensing/camera/image_raw", qos_profile=qos)

        self.ts = message_filters.ApproximateTimeSynchronizer([self.scan_sub, self.image_sub], 10, 0.1)
        self.ts.registerCallback(self.callback)

        self.pub_control = self.create_publisher(
            AckermannControlCommand, "/awsim/control_cmd", 1
        )

        self.get_logger().info("TinyLidarNetNode (Image+LiDAR) ready.")

    def info_callback(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.get_logger().info("Camera Info received.")

    def get_transform(self):
        if self.T_cam_lidar is not None:
            return self.T_cam_lidar

        try:
            # Look up transform from LiDAR to Camera
            # Adjust frame names based on your actual TF tree!
            t = self.tf_buffer.lookup_transform(
                'camera_optical_link', 'laser', rclpy.time.Time())

            from scipy.spatial.transform import Rotation as R
            trans = [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z]
            rot = [t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w]

            mat = np.eye(4)
            mat[:3, 3] = trans
            mat[:3, :3] = R.from_quat(rot).as_matrix()

            self.T_cam_lidar = mat
            self.get_logger().info("TF Transform received.")
            return mat
        except Exception as e:
            # self.get_logger().warn(f"TF lookup failed: {e}")
            return None

    def callback(self, scan_msg, img_msg):
        if self.K is None:
            return

        T = self.get_transform()
        if T is None:
            return

        start_time = time.monotonic()

        # Convert Data
        ranges = np.array(scan_msg.ranges, dtype=np.float32)
        try:
            cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='rgb8')
        except Exception as e:
            self.get_logger().error(f"CV Bridge error: {e}")
            return

        # Process
        accel, steer = self.core.process(ranges, cv_image, self.K, T)

        # Publish
        cmd = AckermannControlCommand()
        cmd.stamp = self.get_clock().now().to_msg()
        cmd.longitudinal.acceleration = float(accel)
        cmd.lateral.steering_tire_angle = float(steer)
        self.pub_control.publish(cmd)

        # 4. Debug Logging
        if self.debug:
            duration_ms = (time.monotonic() - start_time) * 1000.0
            self.inference_times.append(duration_ms)
            self._log_performance_metrics()

    def _log_performance_metrics(self):
        """Logs internal performance metrics at fixed intervals."""
        now = self.get_clock().now()
        elapsed_sec = (now - self.last_log_time).nanoseconds / 1e9

        if elapsed_sec > self.log_interval:
            if self.inference_times:
                avg_time = np.mean(self.inference_times)
                max_time = np.max(self.inference_times)
                fps = 1000.0 / avg_time if avg_time > 0 else 0.0

                self.get_logger().info(
                    f"DEBUG: Avg Inference: {avg_time:.2f}ms ({fps:.2f}Hz) | "
                    f"Max: {max_time:.2f}ms"
                )
                self.inference_times.clear()

            self.last_log_time = now


def main(args=None):
    rclpy.init(args=args)
    node = TinyLidarNetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
