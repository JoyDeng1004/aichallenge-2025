import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset, ConcatDataset

logger = logging.getLogger(__name__)

def get_transform_from_list(tf_list, target_frame, source_frame):
    """
    Robust TF lookup using BFS graph search.
    Returns 4x4 matrix: T_target_source (Point in Target = T * Point in Source)
    """
    # Helper to build matrix from dict
    def to_mat(t_dict):
        trans = t_dict['translation']
        rot = t_dict['rotation']
        mat = np.eye(4)
        mat[:3, 3] = [trans['x'], trans['y'], trans['z']]
        r = R.from_quat([rot['x'], rot['y'], rot['z'], rot['w']])
        mat[:3, :3] = r.as_matrix()
        return mat

    # 1. Build the TF Graph (Adjacency List)
    adj = {}
    transforms = {} # Key: (parent, child), Value: T_parent_child
    
    for t in tf_list:
        parent = t['header_frame_id'].lstrip('/')
        child = t['child_frame_id'].lstrip('/')
        
        # T_parent_child (transforms point FROM child TO parent)
        mat = to_mat(t)
        
        # Store forward: child -> parent (T_parent_child)
        transforms[(parent, child)] = mat
        # Store inverse: parent -> child (T_child_parent)
        transforms[(child, parent)] = np.linalg.inv(mat)
        
        if parent not in adj: adj[parent] = []
        if child not in adj: adj[child] = []
        adj[parent].append(child)
        adj[child].append(parent)

    # Clean input frames
    target_frame = target_frame.lstrip('/')
    source_frame = source_frame.lstrip('/')

    if source_frame == target_frame:
        return np.eye(4)

    # Debug: Print available frames
    all_frames = set(adj.keys())
    logger.info(f"TF Tree frames: {all_frames}")
    logger.info(f"Looking for: {source_frame} -> {target_frame}")

    # 2. BFS to find path from source to target
    queue = [(source_frame, np.eye(4))]
    visited = {source_frame}
    
    while queue:
        curr_frame, T_curr_source = queue.pop(0)
        
        if curr_frame == target_frame:
            logger.info(f"Found transform path {source_frame} -> {target_frame}")
            return T_curr_source
            
        if curr_frame in adj:
            for neighbor in adj[curr_frame]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    T_neighbor_curr = transforms[(neighbor, curr_frame)]
                    T_neighbor_source = T_neighbor_curr @ T_curr_source
                    queue.append((neighbor, T_neighbor_source))

    # Fallback: Identity (This is BAD - means projection will fail!)
    logger.error(f"CRITICAL: Could not find transform path {source_frame} -> {target_frame}!")
    logger.error(f"Available frames: {all_frames}")
    logger.error(f"This will cause projection to fail. Check your TF tree!")
    return np.eye(4)


class ScanControlSequenceDataset(Dataset):
    """
    Dataset with support for:
    1. Method A: Projected Image Features (project_images=True)
    2. Method B: Full Image (load_images=True)
    """

    def __init__(
        self, 
        seq_dir: Union[str, Path], 
        max_range: float = 30.0,
        load_images: bool = False,
        project_images: bool = True,
        image_size: Tuple[int, int] = (224, 224),
        subset_indices: Optional[np.ndarray] = None
    ):
        self.seq_dir = Path(seq_dir)
        self.max_range = max_range
        self.load_images = load_images
        self.project_images = project_images
        self.image_size = image_size

        # Load basic data
        try:
            self.scans = np.load(self.seq_dir / "scans.npy")
            self.steers = np.load(self.seq_dir / "steers.npy")
            self.accels = np.load(self.seq_dir / "accelerations.npy")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Missing .npy files in {self.seq_dir}: {e}")

        # Handle Image Data
        self.image_indices = None
        if self.load_images or self.project_images:
            self.images_dir = self.seq_dir / "images"
            mask_path = self.seq_dir / "image_valid_mask.npy"
            indices_path = self.seq_dir / "image_indices.npy"
            
            if not (self.images_dir.exists() and mask_path.exists() and indices_path.exists()):
                raise FileNotFoundError(f"Image data missing in {self.seq_dir}")

            valid_mask = np.load(mask_path)
            self.image_indices = np.load(indices_path)
            
            self.scans = self.scans[valid_mask]
            self.steers = self.steers[valid_mask]
            self.accels = self.accels[valid_mask]
            self.image_indices = self.image_indices[valid_mask]

        # Apply subset indices (for train/val split)
        if subset_indices is not None:
            self.scans = self.scans[subset_indices]
            self.steers = self.steers[subset_indices]
            self.accels = self.accels[subset_indices]
            if self.image_indices is not None:
                self.image_indices = self.image_indices[subset_indices]

        # Setup Projection for Method A
        if self.project_images:
            self._setup_projection()
            self._debug_projection()

        # Normalize Scans
        self.scans_norm = np.clip(self.scans, 0.0, self.max_range) / self.max_range

    def _setup_projection(self):
        """Pre-compute projection mapping or load calibration."""
        calib_path = self.seq_dir / "calibration.json"
        if not calib_path.exists():
            raise FileNotFoundError(f"Calibration data missing for projection in {self.seq_dir}")
            
        with open(calib_path, 'r') as f:
            calib = json.load(f)
            
        self.scan_meta = calib['scan_meta']
        self.cam_meta = calib['camera_meta']
        
        # 1. Build Intrinsic Matrix K
        self.K = np.array(self.cam_meta['k']).reshape(3, 3)
        
        # 2. Get frame IDs
        lidar_frame = self.scan_meta.get('frame_id', 'laser')
        cam_frame = self.cam_meta.get('frame_id', 'camera_optical_link')
        
        lidar_frame = lidar_frame.lstrip('/')
        cam_frame = cam_frame.lstrip('/')
        
        logger.info(f"Setting up projection: {lidar_frame} -> {cam_frame}")
        
        # Parse TF list
        tf_list = []
        for t in calib.get('tf_static', []):
            tf_list.append({
                'header_frame_id': t['frame_id'].lstrip('/'),
                'child_frame_id': t['child_frame_id'].lstrip('/'),
                'translation': t['translation'],
                'rotation': t['rotation']
            })
        
        # Debug: print all TF entries
        logger.info("Available TF transforms:")
        for t in tf_list:
            logger.info(f"  {t['header_frame_id']} -> {t['child_frame_id']}")
            
        self.T_cam_lidar = get_transform_from_list(tf_list, cam_frame, lidar_frame)
        
        logger.info(f"T_cam_lidar:\n{self.T_cam_lidar}")
        
        # Pre-compute angles
        num_points = self.scans.shape[1]
        self.angles = np.linspace(
            self.scan_meta['angle_min'],
            self.scan_meta['angle_max'],
            num_points
        )
        self.cos_angles = np.cos(self.angles)
        self.sin_angles = np.sin(self.angles)

    def _debug_projection(self):
        """Debug: Check if projection produces valid results."""
        if len(self.scans) == 0:
            return
            
        # Test projection with first scan
        test_scan = self.scans[0]
        test_img_idx = self.image_indices[0]
        test_img_path = self.images_dir / f"img_{test_img_idx:06d}.jpg"
        
        if test_img_path.exists():
            test_img = cv2.imread(str(test_img_path))
            test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
            
            rgb_features = self.project_scan_to_rgb(test_scan, test_img / 255.0)
            
            # Count how many points have valid (non-zero) RGB
            valid_rgb = np.any(rgb_features > 0, axis=0)
            valid_count = np.sum(valid_rgb)
            total_count = rgb_features.shape[1]
            
            logger.info(f"Projection debug: {valid_count}/{total_count} points have valid RGB ({100*valid_count/total_count:.1f}%)")
            
            if valid_count == 0:
                logger.error("CRITICAL: No points project onto the image! Check TF and camera calibration!")
            elif valid_count < total_count * 0.1:
                logger.warning(f"Only {100*valid_count/total_count:.1f}% of points project onto image. This may be too few.")

    def project_scan_to_rgb(self, scan_ranges, image):
        """
        Project 1D LiDAR scan to Image and sample RGB values.
        Returns: (3, N) array of RGB values (normalized 0-1).
        """
        # 1. Polar to Cartesian (in Lidar Frame)
        # For a 2D LiDAR, the scan is in the XY plane (z=0)
        x = scan_ranges * self.cos_angles
        y = scan_ranges * self.sin_angles
        z = np.zeros_like(x)
        ones = np.ones_like(x)
        
        # (4, N)
        pts_lidar = np.stack([x, y, z, ones])
        
        # 2. Transform to Camera Frame
        pts_cam = self.T_cam_lidar @ pts_lidar
        
        # 3. Project to Pixel Coordinates
        # In camera optical frame: Z is forward, X is right, Y is down
        z_cam = pts_cam[2, :]
        valid_z = z_cam > 0.1
        
        # Initialize with invalid values
        u = np.full_like(z_cam, -1.0)
        v = np.full_like(z_cam, -1.0)
        
        # Pinhole projection
        pts_cam_3d = pts_cam[:3, :]
        pts_img_homo = self.K @ pts_cam_3d
        
        u[valid_z] = pts_img_homo[0, valid_z] / pts_img_homo[2, valid_z]
        v[valid_z] = pts_img_homo[1, valid_z] / pts_img_homo[2, valid_z]
        
        # Round to integer FIRST
        u_int = np.round(u).astype(np.int32)
        v_int = np.round(v).astype(np.int32)
        
        # Check bounds AFTER rounding
        H, W = image.shape[:2]
        valid_u = (u_int >= 0) & (u_int < W)
        valid_v = (v_int >= 0) & (v_int < H)
        valid_mask = valid_z & valid_u & valid_v
        
        # Output
        rgb_features = np.zeros((3, len(scan_ranges)), dtype=np.float32)
        
        u_idx = u_int[valid_mask]
        v_idx = v_int[valid_mask]
        
        sampled_colors = image[v_idx, u_idx]
        rgb_features[:, valid_mask] = sampled_colors.T
        
        return rgb_features

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, idx):
        scan_norm = self.scans_norm[idx].astype(np.float32)
        target = np.array([self.accels[idx], self.steers[idx]], dtype=np.float32)
        
        img = None
        if self.load_images or self.project_images:
            img_idx = self.image_indices[idx]
            img_path = self.images_dir / f"img_{img_idx:06d}.jpg"
            img = cv2.imread(str(img_path))
            if img is None:
                img = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.project_images:
            raw_scan = self.scans[idx]
            rgb_features = self.project_scan_to_rgb(raw_scan, img / 255.0)
            return scan_norm, rgb_features.astype(np.float32), target

        if self.load_images:
            img = cv2.resize(img, (self.image_size[1], self.image_size[0]))
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))
            return scan_norm, img, target

        return scan_norm, target


class MultiSeqConcatDataset(ConcatDataset):
    """
    A PyTorch ConcatDataset that aggregates multiple SequenceDatasets.
    """

    def __init__(
        self, 
        dataset_root: Union[str, Path], 
        max_range: float = 30.0, 
        include: Optional[List[str]] = None, 
        exclude: Optional[List[str]] = None,
        load_images: bool = False,
        project_images: bool = False,
        image_size: Tuple[int, int] = (224, 224)
    ):
        dataset_root = Path(dataset_root)
        
        all_seq_dirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()])
        target_seq_dirs = []

        for p in all_seq_dirs:
            name = p.name
            if include and not any(inc in name for inc in include):
                continue
            if exclude and any(exc in name for exc in exclude):
                continue
            target_seq_dirs.append(p)

        datasets = []
        for seq_dir in target_seq_dirs:
            required_files = ["scans.npy", "steers.npy", "accelerations.npy"]
            
            if load_images or project_images:
                required_files.extend(["image_indices.npy", "image_valid_mask.npy"])

            if all((seq_dir / f).exists() for f in required_files):
                if (load_images or project_images) and not (seq_dir / "images").is_dir():
                    logger.debug(f"Skipping {seq_dir.name}: 'images' directory missing.")
                    continue

                try:
                    ds = ScanControlSequenceDataset(
                        seq_dir, 
                        max_range=max_range,
                        load_images=load_images,
                        project_images=project_images,
                        image_size=image_size
                    )
                    if len(ds) > 0:
                        datasets.append(ds)
                    else:
                        logger.warning(f"Skipping {seq_dir.name}: No valid samples after filtering.")
                except Exception as e:
                    logger.warning(f"Failed to load sequence {seq_dir}: {e}")
            else:
                missing = [f for f in required_files if not (seq_dir / f).exists()]
                if load_images or project_images:
                    logger.info(f"Skipping {seq_dir.name}: Missing data {missing}")
                else:
                    logger.debug(f"Skipping {seq_dir.name}: Missing files {missing}")

        if not datasets:
            raise RuntimeError(f"No valid sequences found in {dataset_root}")

        super().__init__(datasets)
        logger.info(f"Loaded {len(datasets)} sequences from {dataset_root}. Total samples: {len(self)}")
