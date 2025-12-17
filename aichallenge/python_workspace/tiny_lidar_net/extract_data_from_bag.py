import argparse
import logging
import multiprocessing
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
import cv2
from rosbags.highlevel import AnyReader


@dataclass
class ExtractionConfig:
    """Configuration parameters for data extraction."""
    control_topic: str
    scan_topic: str
    image_topic: str
    control_msg_type: str = 'autoware_auto_control_msgs/msg/AckermannControlCommand'
    scan_msg_type: str = 'sensor_msgs/msg/LaserScan'
    image_msg_type: str = 'sensor_msgs/msg/Image'
    max_scan_range: float = 30.0
    max_sync_delta_ns: int = 100_000_000  # 100ms max sync delta for images


def worker_init(debug_mode: bool) -> None:
    """
    Initializes the logging configuration for worker processes.

    Args:
        debug_mode: If True, sets logging level to DEBUG.
    """
    level = logging.DEBUG if debug_mode else logging.INFO
    logging.basicConfig(
        level=level,
        format='[%(levelname)s] [PID:%(process)d] %(message)s',
        force=True
    )


def setup_logger(debug: bool = False) -> logging.Logger:
    """
    Sets up the main process logger.

    Args:
        debug: If True, enables debug logging.

    Returns:
        Configured Logger instance.
    """
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format='[%(levelname)s] [PID:%(process)d] %(message)s',
        handlers=[logging.StreamHandler()]
    )
    return logging.getLogger(__name__)


def clean_scan_array(scan_array: np.ndarray, max_range: float) -> np.ndarray:
    """
    Sanitizes LiDAR scan data by handling non-finite values.

    Operations:
        - NaN -> 0.0
        - Positive Inf -> max_range
        - Negative Inf -> 0.0
        - Values > max_range -> clipped to max_range

    Args:
        scan_array: Raw input array from LaserScan message.
        max_range: The maximum valid range distance.

    Returns:
        A float32 numpy array with cleaned values.
    """
    if not isinstance(scan_array, np.ndarray):
        scan_array = np.array(scan_array, dtype=np.float32)

    # Replace NaN with 0.0 and positive infinity with max_range
    cleaned = np.nan_to_num(scan_array, nan=0.0, posinf=max_range, neginf=0.0)
    
    # Clip values to ensure they fall within the valid range [0.0, max_range]
    cleaned = np.clip(cleaned, 0.0, max_range)
    
    return cleaned.astype(np.float32)


def synchronize_data(src_times: np.ndarray, target_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synchronizes two time series using Nearest Neighbor search.
    Optimized with np.searchsorted for O(N log M) complexity.

    Args:
        src_times: Timestamps of the source data (e.g., Scan times).
        target_times: Reference timestamps to match against (e.g., Control times).

    Returns:
        A tuple containing:
            - indices: Indices of target_times that are closest to src_times.
            - deltas: Absolute time differences between matched timestamps.
    """
    if len(target_times) == 0:
        return np.array([]), np.array([])
        
    # Find insertion points for source times in target times
    idx_sorted = np.searchsorted(target_times, src_times)
    
    # Clip indices to stay within valid bounds
    idx_sorted = np.clip(idx_sorted, 0, len(target_times) - 1)
    prev_idx = np.clip(idx_sorted - 1, 0, len(target_times) - 1)
    
    # Calculate time differences for current and previous indices
    time_diff_curr = np.abs(target_times[idx_sorted] - src_times)
    time_diff_prev = np.abs(target_times[prev_idx] - src_times)
    
    # Select the index with the smaller time difference
    use_prev = time_diff_prev < time_diff_curr
    final_indices = np.where(use_prev, prev_idx, idx_sorted)
    final_deltas = np.where(use_prev, time_diff_prev, time_diff_curr)
    
    return final_indices, final_deltas


def decode_ros_image(msg) -> Optional[np.ndarray]:
    """
    Decodes a ROS Image message to a numpy array.
    
    Supports common encodings: rgb8, bgr8, mono8, 8UC1, 8UC3.
    
    Args:
        msg: ROS Image message with fields: data, height, width, encoding.
        
    Returns:
        Decoded image as numpy array (BGR format for color), or None if failed.
    """
    try:
        encoding = msg.encoding.lower()
        height = msg.height
        width = msg.width
        
        if encoding in ('rgb8', 'bgr8', '8uc3'):
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape((height, width, 3))
            if encoding == 'rgb8':
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif encoding in ('mono8', '8uc1'):
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape((height, width))
        elif encoding == 'bgra8':
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape((height, width, 4))
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif encoding == 'rgba8':
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape((height, width, 4))
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        else:
            # Attempt generic decode for unknown encodings
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape((height, width, -1))
            
        return img
    except Exception:
        return None


def process_bag(
    bag_path: Path, 
    output_root: Path, 
    config: ExtractionConfig, 
    debug: bool = False,
    save_images: bool = True
) -> None:
    """
    Worker function to process a single ROS bag file.
    Reads, cleans, synchronizes, and saves the data including images.
    """
    logger = logging.getLogger(__name__)
    bag_name = bag_path.name
    out_dir = output_root / bag_name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Create images subdirectory
    images_dir = out_dir / 'images'
    if save_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    t_start_total = time.perf_counter()

    cmd_data: List[List[float]] = []
    cmd_times: List[int] = []
    scan_data: List[np.ndarray] = []
    scan_times: List[int] = []
    image_data: List[np.ndarray] = []
    image_times: List[int] = []

    # --- 1. Read Bag File ---
    t_start_read = time.perf_counter()
    try:
        with AnyReader([bag_path]) as reader:
            target_topics = [config.control_topic, config.scan_topic, config.image_topic]
            connections = [c for c in reader.connections if c.topic in target_topics]
            
            if not connections:
                if debug: logger.warning(f"{bag_name}: No relevant topics found.")
                return

            for conn, timestamp, raw in reader.messages(connections=connections):
                try:
                    msg = reader.deserialize(raw, conn.msgtype)
                    
                    # Extract Control Command
                    if conn.topic == config.control_topic:
                        if conn.msgtype == config.control_msg_type:
                            accel = msg.longitudinal.acceleration
                            steer = msg.lateral.steering_tire_angle
                            cmd_data.append([steer, accel])
                            cmd_times.append(timestamp)
                    
                    # Extract LiDAR Scan
                    elif conn.topic == config.scan_topic:
                        if conn.msgtype == config.scan_msg_type:
                            ranges = np.array(msg.ranges, dtype=np.float32)
                            scan_vec = clean_scan_array(ranges, config.max_scan_range)
                            scan_data.append(scan_vec)
                            scan_times.append(timestamp)
                    
                    # Extract Image Data
                    elif conn.topic == config.image_topic:
                        if conn.msgtype == config.image_msg_type:
                            img = decode_ros_image(msg)
                            if img is not None:
                                image_data.append(img)
                                image_times.append(timestamp)
                            
                except Exception as e:
                    if debug:
                        logger.debug(f"Error processing message: {e}")
                    continue
    except Exception as e:
        logger.error(f"Failed to read {bag_name}: {e}")
        return

    t_end_read = time.perf_counter()

    if not cmd_data or not scan_data:
        if debug: logger.warning(f"Skipping {bag_name}: Insufficient data (cmd={len(cmd_data)}, scan={len(scan_data)}).")
        return

    # Convert lists to NumPy arrays for efficient processing
    np_cmd_data = np.array(cmd_data, dtype=np.float32)
    np_cmd_times = np.array(cmd_times, dtype=np.int64)
    np_scan_data = np.array(scan_data, dtype=np.float32)
    np_scan_times = np.array(scan_times, dtype=np.int64)
    np_image_times = np.array(image_times, dtype=np.int64)

    # --- 2. Synchronize Data ---
    t_start_sync = time.perf_counter()
    
    # searchsorted requires the target array to be sorted
    sort_idx = np.argsort(np_cmd_times)
    np_cmd_times = np_cmd_times[sort_idx]
    np_cmd_data = np_cmd_data[sort_idx]

    # Sync scan -> control
    indices, deltas = synchronize_data(np_scan_times, np_cmd_times)
    synced_cmds = np_cmd_data[indices]
    synced_steers = synced_cmds[:, 0]
    synced_accels = synced_cmds[:, 1]
    
    # Sync scan -> image (image is lower frequency, so we sync scans to nearest image)
    synced_image_indices = None
    synced_image_deltas = None
    valid_image_mask = None
    
    if len(np_image_times) > 0 and save_images:
        # Sort image times for searchsorted
        img_sort_idx = np.argsort(np_image_times)
        sorted_image_times = np_image_times[img_sort_idx]
        
        # For each scan, find the nearest image
        img_indices, img_deltas = synchronize_data(np_scan_times, sorted_image_times)
        
        # Map back to original image indices
        synced_image_indices = img_sort_idx[img_indices]
        synced_image_deltas = img_deltas
        
        # Filter out samples with too large time delta
        valid_image_mask = img_deltas <= config.max_sync_delta_ns
        
    t_end_sync = time.perf_counter()

    # --- 3. Save Results ---
    t_start_save = time.perf_counter()
    
    np.save(out_dir / 'scans.npy', np_scan_data)
    np.save(out_dir / 'steers.npy', synced_steers)
    np.save(out_dir / 'accelerations.npy', synced_accels)
    np.save(out_dir / 'scan_times.npy', np_scan_times)
    
    # Save images if available
    image_index_map = {}  # Maps scan index to saved image filename
    
    if len(image_data) > 0 and save_images and synced_image_indices is not None:
        # Track which images we've already saved to avoid duplicates
        saved_images = {}
        
        for scan_idx in range(len(np_scan_data)):
            if valid_image_mask is not None and valid_image_mask[scan_idx]:
                img_idx = synced_image_indices[scan_idx]
                
                # Save image if not already saved
                if img_idx not in saved_images:
                    img = image_data[img_idx]
                    img_filename = f"img_{img_idx:06d}.jpg"
                    img_path = images_dir / img_filename
                    cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    saved_images[img_idx] = img_filename
                
                image_index_map[scan_idx] = saved_images[img_idx]
        
        # Save the mapping from scan index to image filename
        np.save(out_dir / 'image_indices.npy', synced_image_indices)
        np.save(out_dir / 'image_valid_mask.npy', valid_image_mask)
        
        # Save mapping as a simple text file for easy inspection
        with open(out_dir / 'scan_to_image_map.txt', 'w') as f:
            f.write("# scan_idx, image_filename, delta_ms\n")
            for scan_idx, img_fname in image_index_map.items():
                delta_ms = synced_image_deltas[scan_idx] / 1e6
                f.write(f"{scan_idx}, {img_fname}, {delta_ms:.2f}\n")
    
    # Save delta times only when debugging to save disk space/IO
    if debug:
        delta_seconds = deltas / 1e9
        np.save(out_dir / 'delta_times.npy', delta_seconds)
        if synced_image_deltas is not None:
            np.save(out_dir / 'image_delta_times.npy', synced_image_deltas / 1e9)
    
    t_end_save = time.perf_counter()
    duration_total = t_end_save - t_start_total

    # Log successful processing
    valid_img_count = np.sum(valid_image_mask) if valid_image_mask is not None else 0
    logger.info(
        f"Saved {bag_name}: {len(np_scan_data)} scans, {len(image_data)} images "
        f"({valid_img_count} synced) (Total: {duration_total:.2f}s)"
    )

    if debug:
        duration_read = t_end_read - t_start_read
        duration_sync = t_end_sync - t_start_sync
        duration_save = t_end_save - t_start_save
        delta_seconds = deltas / 1e9
        
        debug_msg = (
            f"  [Performance {bag_name}]\n"
            f"    - Read : {duration_read:.4f}s\n"
            f"    - Sync : {duration_sync:.4f}s\n"
            f"    - Save : {duration_save:.4f}s\n"
            f"  [Sync Stats - Control]\n"
            f"    - Δt Mean: {delta_seconds.mean():.6f}s\n"
            f"    - Δt Max : {delta_seconds.max():.6f}s"
        )
        
        if synced_image_deltas is not None and len(synced_image_deltas) > 0:
            img_delta_seconds = synced_image_deltas / 1e9
            debug_msg += (
                f"\n  [Sync Stats - Image]\n"
                f"    - Images collected: {len(image_data)}\n"
                f"    - Valid synced pairs: {valid_img_count}\n"
                f"    - Δt Mean: {img_delta_seconds.mean():.6f}s\n"
                f"    - Δt Max : {img_delta_seconds.max():.6f}s"
            )
        
        logger.debug(debug_msg)


def main():
    parser = argparse.ArgumentParser(
        description='Extract and synchronize scan, control, and image data from ROS 2 bags.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Input/Output arguments
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--bags-dir', type=Path, help='Path to directory containing rosbag folders (recursive search).')
    group.add_argument('--seq-dirs', type=Path, nargs='+', help='List of specific sequence directories to process.')
    parser.add_argument('--outdir', type=Path, required=True, help='Root directory for output files.')
    
    # Topic configuration
    parser.add_argument('--control-topic', type=str, default='/awsim/control_cmd', help='Topic name for control commands.')
    parser.add_argument('--scan-topic', type=str, default='/sensing/lidar/scan', help='Topic name for LiDAR scans.')
    parser.add_argument('--image-topic', type=str, default='/sensing/camera/image_raw', help='Topic name for camera images.')
    # Sync configuration
    parser.add_argument('--max-image-sync-delta-ms', type=float, default=100.0, 
                        help='Maximum time delta (ms) for image-scan sync. Pairs with larger delta are marked invalid.')
    # Output options
    parser.add_argument('--no-images', action='store_true', help='Skip image extraction to save disk space.')
    
    # Performance arguments
    default_workers = min(os.cpu_count() or 1, 8)
    parser.add_argument('--workers', type=int, default=default_workers, help='Number of parallel workers.')
    parser.add_argument('--debug', action='store_true', help='Enable detailed performance and debug logging.')

    args = parser.parse_args()
    setup_logger(args.debug)
    logger = logging.getLogger(__name__)

    # --- Discovery Phase ---
    bag_dirs = []
    if args.bags_dir:
        p = args.bags_dir.expanduser().resolve()
        # Find directories containing metadata.yaml
        bag_dirs = [x.parent for x in p.rglob("metadata.yaml")]
        # Handle case where bags-dir itself is a bag
        if not bag_dirs and (p / "metadata.yaml").exists():
            bag_dirs = [p]
    elif args.seq_dirs:
        for p in args.seq_dirs:
            p = p.expanduser().resolve()
            if (p / "metadata.yaml").exists():
                bag_dirs.append(p)
    
    bag_dirs = sorted(list(set(bag_dirs)))
    if not bag_dirs:
        logger.error("No valid ROS 2 bag directories found.")
        return

    # Intelligent worker sizing: don't create more workers than tasks
    num_workers = min(max(1, args.workers), len(bag_dirs))
    logger.info(f"Found {len(bag_dirs)} bags. Starting processing with {num_workers} workers.")
    logger.info(f"Image extraction: {'DISABLED' if args.no_images else 'ENABLED'}")

    # --- Processing Phase ---
    config = ExtractionConfig(
        control_topic=args.control_topic, 
        scan_topic=args.scan_topic,
        image_topic=args.image_topic,
        max_sync_delta_ns=int(args.max_image_sync_delta_ms * 1e6)
    )
    
    save_images = not args.no_images
    tasks = [(p, args.outdir, config, args.debug, save_images) for p in bag_dirs]

    start_time = time.time()
    
    # Use 'spawn' method for compatibility with various environments (especially if CUDA is involved later)
    with multiprocessing.Pool(processes=num_workers, initializer=worker_init, initargs=(args.debug,)) as pool:
        pool.starmap(process_bag, tasks)
        
    logger.info(f"All processing finished in {time.time() - start_time:.2f} seconds.")


if __name__ == '__main__':
    # Ensure multiprocessing works correctly on all platforms
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
