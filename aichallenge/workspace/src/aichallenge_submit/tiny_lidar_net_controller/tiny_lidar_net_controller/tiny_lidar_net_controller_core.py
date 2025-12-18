import logging
import numpy as np
import cv2
from typing import Tuple, Optional

from model.tinylidarnet import TinyLidarNetNp, TinyLidarNetSmallNp
from model.tinylidarimagenet import TinyLidarImageNetNp  # Import the new model


class TinyLidarNetCore:
    """Core logic for the TinyLidarNet autonomous driving controller.

    This class manages the neural network model lifecycle, including initialization,
    weight loading, input preprocessing (cleaning, resizing, normalizing), and
    inference execution. It is designed to be framework-agnostic.

    Attributes:
        input_dim (int): Dimension of the input vector expected by the model.
        output_dim (int): Dimension of the output vector (acceleration, steering).
        architecture (str): Model architecture type ('large' or 'small').
        acceleration (float): Fixed acceleration value used in 'fixed' control mode.
        control_mode (str): Control strategy ('ai' or 'fixed').
        max_range (float): Maximum LiDAR range used for normalization and clipping.
        model (object): The instantiated neural network model.
        logger (logging.Logger): Logger instance.
    """

    def __init__(
        self,
        input_dim: int = 1080,
        output_dim: int = 2,
        architecture: str = 'large',
        ckpt_path: str = '',
        acceleration: float = 0.1,
        control_mode: str = 'ai',
        max_range: float = 30.0
    ):
        """Initializes the TinyLidarNetCore with specified parameters.

        Args:
            input_dim (int, optional): The number of LiDAR points expected by the model.
                Defaults to 1080.
            output_dim (int, optional): The number of output control values.
                Defaults to 2.
            architecture (str, optional): The model architecture to use ('large' or 'small').
                Defaults to 'large'.
            ckpt_path (str, optional): Path to the numpy weight file (.npy or .npz).
                Defaults to ''.
            acceleration (float, optional): The constant acceleration value to apply
                when control_mode is set to 'fixed'. Defaults to 0.1.
            control_mode (str, optional): The control mode to determine output behavior.
                'ai' uses model output for both acceleration and steering.
                'fixed' uses the fixed acceleration value and model output for steering.
                Defaults to 'ai'.
            max_range (float, optional): The maximum range value for normalization.
                Values exceeding this will be clipped, and infinity will be replaced
                by this value. Defaults to 30.0.
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.architecture = architecture
        self.acceleration = acceleration
        self.control_mode = control_mode.lower()
        self.max_range = max_range
        self.logger = logging.getLogger(__name__)

        # Initialize Model
        if self.architecture == 'small':
            self.model = TinyLidarNetSmallNp(input_dim=self.input_dim, output_dim=self.output_dim)
        elif self.architecture == 'TinyLidarImageNet':
            self.model = TinyLidarImageNetNp(input_dim=self.input_dim, output_dim=self.output_dim)
        else:
            self.model = TinyLidarNetNp(input_dim=self.input_dim, output_dim=self.output_dim)

        if ckpt_path:
            self._load_weights(ckpt_path)
        else:
            self.logger.warning("No weight file provided.")

        # Pre-compute angles for projection
        # Assuming standard LiDAR FOV (e.g., -135 to +135 degrees or similar)
        # TODO: might need to adjust these based on specific LiDAR config
        self.angle_min = -2.35619449615  # Example: -135 deg
        self.angle_max = 2.35619449615   # Example: +135 deg
        self.angles = np.linspace(self.angle_min, self.angle_max, self.input_dim)
        self.cos_angles = np.cos(self.angles)
        self.sin_angles = np.sin(self.angles)

    def process(self, ranges: np.ndarray, image: Optional[np.ndarray] = None, 
                K: Optional[np.ndarray] = None, T_cam_lidar: Optional[np.ndarray] = None) -> Tuple[float, float]:
        
        # 1. Preprocess LiDAR
        processed_ranges = self._preprocess_ranges(ranges)

        # 2. Prepare Input
        if self.architecture == 'TinyLidarImageNet':
            if image is None or K is None or T_cam_lidar is None:
                self.logger.error("TinyLidarImageNet requires image, K, and T_cam_lidar")
                return 0.0, 0.0
            
            # Project and get RGB features
            rgb_features = self._project_scan_to_rgb(ranges, image, K, T_cam_lidar)
            
            # Concatenate: (1, 1080) + (3, 1080) -> (4, 1080)
            # Note: processed_ranges is (1080,) -> expand to (1, 1080)
            lidar_input = np.expand_dims(processed_ranges, axis=0)
            x = np.concatenate([lidar_input, rgb_features], axis=0)
            
            # Add batch dim: (1, 4, 1080)
            x = np.expand_dims(x, axis=0)
        else:
            # Standard LiDAR-only
            x = np.expand_dims(np.expand_dims(processed_ranges, axis=0), axis=1)

        # 3. Inference
        outputs = self.model(x)
        if isinstance(outputs, np.ndarray) and outputs.ndim > 1:
             outputs = outputs[0]

        # 4. Post-process
        if self.control_mode == "ai":
            accel = float(np.clip(outputs[0], -1.0, 1.0))
        else:
            accel = self.acceleration

        steer = float(np.clip(outputs[1], -1.0, 1.0))

        return accel, steer

    def _project_scan_to_rgb(self, raw_ranges, image, K, T_cam_lidar):
        # Resize raw ranges to match input_dim for angle mapping
        if len(raw_ranges) != self.input_dim:
             raw_ranges = np.interp(
                np.linspace(0, len(raw_ranges)-1, self.input_dim),
                np.arange(len(raw_ranges)),
                raw_ranges
            )

        # Polar to Cartesian (LiDAR frame)
        x = raw_ranges * self.cos_angles
        y = raw_ranges * self.sin_angles
        z = np.zeros_like(x)
        ones = np.ones_like(x)
        pts_lidar = np.stack([x, y, z, ones])

        # Transform to Camera Frame
        pts_cam = T_cam_lidar @ pts_lidar

        # Project to Pixel
        z_cam = pts_cam[2, :]
        valid_z = z_cam > 0.1
        
        u = np.zeros_like(z_cam)
        v = np.zeros_like(z_cam)
        
        pts_img_homo = K @ pts_cam[:3, :]
        # Avoid division by zero
        safe_z = np.where(valid_z, pts_img_homo[2, :], 1.0)
        
        u = pts_img_homo[0, :] / safe_z
        v = pts_img_homo[1, :] / safe_z
        
        u_int = np.round(u).astype(np.int32)
        v_int = np.round(v).astype(np.int32)
        
        H, W = image.shape[:2]
        valid_u = (u_int >= 0) & (u_int < W)
        valid_v = (v_int >= 0) & (v_int < H)
        valid_mask = valid_z & valid_u & valid_v
        
        # Sample RGB
        rgb_features = np.zeros((3, self.input_dim), dtype=np.float32)
        
        if np.any(valid_mask):
            u_idx = u_int[valid_mask]
            v_idx = v_int[valid_mask]
            # model expects RGB
            sampled = image[v_idx, u_idx] # (N_valid, 3)
            rgb_features[:, valid_mask] = sampled.T / 255.0 # Normalize 0-1

        return rgb_features

    def _load_weights(self, path: str) -> None:
        """Loads model weights from a file into the model parameters.

        Args:
            path (str): Path to the .npy or .npz weight file.

        Raises:
            ValueError: If the weight file format is unsupported.
            IOError: If the file cannot be read.
        """
        try:
            weights = np.load(path, allow_pickle=True)
            if isinstance(weights, np.lib.npyio.NpzFile):
                weight_dict = dict(weights.items())
            elif isinstance(weights, np.ndarray) and weights.dtype == object:
                weight_dict = weights.item()
            elif isinstance(weights, dict):
                weight_dict = weights
            else:
                # Fallback for direct dict save
                weight_dict = weights.item()

            loaded_count = 0
            for key, value in weight_dict.items():
                key_norm = key.replace('.', '_')
                self.model.params[key_norm] = value
                loaded_count += 1
            self.logger.info(f"Loaded {loaded_count} params.")
        except Exception as e:
            self.logger.error(f"Load weights failed: {e}")
            raise e

    def _preprocess_ranges(self, ranges: np.ndarray) -> np.ndarray:
        """Cleans, resizes, and normalizes LiDAR ranges.

        This method performs the following operations:
        1. Replaces NaNs with 0.0.
        2. Replaces infinite values with `self.max_range`.
        3. Clips all values to the range [0.0, `self.max_range`].
        4. Resizes the array to match `self.input_dim` via interpolation or padding.
        5. Normalizes the data by dividing by `self.max_range`.

        Args:
            ranges (np.ndarray): Source LiDAR range data.

        Returns:
            np.ndarray: Processed data array of shape (self.input_dim,).
        """
        # Work on a copy to avoid side effects on the input array
        ranges = ranges.copy()
        ranges[np.isnan(ranges)] = 0.0
        ranges[np.isinf(ranges)] = self.max_range
        ranges = np.clip(ranges, 0.0, self.max_range)
        
        current_len = len(ranges)
        if current_len > self.input_dim:
            idx = np.linspace(0, current_len - 1, self.input_dim, dtype=int)
            ranges = ranges[idx]
        elif current_len < self.input_dim:
            ranges = np.pad(ranges, (0, self.input_dim - current_len), 'constant')
            
        return ranges / self.max_range
