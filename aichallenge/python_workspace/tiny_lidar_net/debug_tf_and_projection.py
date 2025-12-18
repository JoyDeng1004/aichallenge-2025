import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer, TransformListener
import numpy as np
from scipy.spatial.transform import Rotation as R
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy # Import QoS modules

class ProjectionDebugger(Node):
    def __init__(self):
        super().__init__('projection_debugger')
        
        # 1. Initialize TF Buffer and Listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # 2. Subscribe to Camera Info with Compatible QoS (Best Effort)
        # Sensor data is often sent with Best Effort reliability.
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        self.camera_info_topic = '/sensing/camera/camera_info'
        self.sub_info = self.create_subscription(
            CameraInfo, 
            self.camera_info_topic, 
            self.camera_info_callback, 
            qos_profile # Use the compatible QoS profile
        )
        
        # Target frames
        self.lidar_frame = 'laser'  
        self.camera_frame = None    
        
        self.get_logger().info(f"Waiting for CameraInfo on {self.camera_info_topic} (Best Effort)...")

    def camera_info_callback(self, msg):
        self.camera_frame = msg.header.frame_id
        self.get_logger().info(f"Received CameraInfo. Camera Frame: '{self.camera_frame}'")
        
        # Extract Intrinsic Matrix K (3x3)
        K = np.array(msg.k).reshape(3, 3)
        D = np.array(msg.d)
        
        print("\n" + "="*50)
        print("1. Camera Intrinsic Matrix (K)")
        print("="*50)
        print(f"K =\n{K}")
        print(f"Distortion D = {D}")
        
        # Once we have the camera frame, let's look up the transform
        self.lookup_and_calculate(K)
        
        # Unsubscribe to avoid spamming
        self.destroy_subscription(self.sub_info)

    def lookup_and_calculate(self, K):
        try:
            # Wait a bit for TF buffer to fill
            # When using use_sim_time, Time() returns time 0 which means "latest available"
            # But we need to ensure the buffer has received data from the bag.
            if not self.tf_buffer.can_transform(self.camera_frame, self.lidar_frame, Time()):
                self.get_logger().warn(f"Waiting for TF {self.lidar_frame} -> {self.camera_frame}...")
                return

            # Lookup Transform
            t = self.tf_buffer.lookup_transform(
                target_frame=self.camera_frame,
                source_frame=self.lidar_frame,
                time=Time()
            )
            
            # Convert ROS Transform to Matrix (4x4)
            trans = t.transform.translation
            rot = t.transform.rotation
            
            T_cam_lidar = np.eye(4)
            T_cam_lidar[:3, 3] = [trans.x, trans.y, trans.z]
            r = R.from_quat([rot.x, rot.y, rot.z, rot.w])
            T_cam_lidar[:3, :3] = r.as_matrix()
            
            print("\n" + "="*50)
            print(f"2. Transform Matrix: {self.lidar_frame} -> {self.camera_frame}")
            print("   (P_cam = T * P_lidar)")
            print("="*50)
            print(f"T_cam_lidar =\n{T_cam_lidar}")
            
            # Also print the inverse for convenience (Camera -> LiDAR)
            T_lidar_cam = np.linalg.inv(T_cam_lidar)
            print("\n" + "-"*30)
            print(f"Inverse: {self.camera_frame} -> {self.lidar_frame}")
            print("   (P_lidar = T_inv * P_cam)")
            print(f"T_lidar_cam =\n{T_lidar_cam}")

            # --- Mathematical Demonstration ---
            self.demonstrate_math(K, T_cam_lidar, T_lidar_cam)

        except Exception as e:
            self.get_logger().error(f"TF Lookup failed: {e}")

    def demonstrate_math(self, K, T_cam_lidar, T_lidar_cam):
        print("\n" + "="*50)
        print("3. Mathematical Verification (2D <-> 3D)")
        print("="*50)
        
        # --- A. 2D Pixel to 3D Ray (Camera Frame) ---
        # Let's pick the center pixel
        u = K[0, 2] # cx
        v = K[1, 2] # cy
        print(f"Test Pixel (Center): (u={u:.1f}, v={v:.1f})")
        
        # Formula: P_cam = z * K_inv * [u, v, 1]
        # Since we don't know z, we assume z=1 to get a normalized direction vector
        pixel_homo = np.array([u, v, 1.0])
        K_inv = np.linalg.inv(K)
        
        ray_cam = K_inv @ pixel_homo
        print(f"-> Ray Direction in Camera Frame: {ray_cam}")
        
        # --- B. 2D Pixel to 3D Ray (LiDAR Frame) ---
        # Transform the direction vector (Rotation only) and the origin (Translation)
        # Ray_lidar_origin = T_lidar_cam * [0,0,0,1]
        # Ray_lidar_dir    = R_lidar_cam * ray_cam
        
        origin_cam = np.array([0, 0, 0, 1])
        origin_lidar = T_lidar_cam @ origin_cam
        
        # For direction, we can just rotate it (w=0 for vectors)
        ray_cam_homo = np.append(ray_cam, 0) 
        ray_lidar = T_lidar_cam @ ray_cam_homo
        
        print(f"-> Ray Origin in LiDAR Frame: {origin_lidar[:3]}")
        print(f"-> Ray Direction in LiDAR Frame: {ray_lidar[:3]}")
        print("(This ray represents all possible 3D points for that pixel)")

        # --- C. 3D LiDAR Point to 2D Pixel (Projection) ---
        # Let's simulate a point 10 meters in front of the LiDAR (x=10, y=0, z=0)
        # Note: LiDAR frame is usually X-forward.
        pt_lidar = np.array([10.0, 0.0, 0.0, 1.0]) 
        print(f"\nTest 3D Point (LiDAR): {pt_lidar[:3]}")
        
        # 1. Transform to Camera Frame
        pt_cam = T_cam_lidar @ pt_lidar
        print(f"-> Point in Camera Frame: {pt_cam[:3]}")
        
        # 2. Project to Image Plane
        # P_img = K * P_cam
        if pt_cam[2] > 0: # Only if in front of camera
            pt_img_homo = K @ pt_cam[:3]
            u_proj = pt_img_homo[0] / pt_img_homo[2]
            v_proj = pt_img_homo[1] / pt_img_homo[2]
            print(f"-> Projected Pixel: (u={u_proj:.1f}, v={v_proj:.1f})")
        else:
            print("-> Point is behind the camera!")

def main(args=None):
    rclpy.init(args=args)
    node = ProjectionDebugger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()