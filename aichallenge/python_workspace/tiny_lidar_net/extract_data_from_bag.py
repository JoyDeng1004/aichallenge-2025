import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Tuple, List, Optional, Set

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation as R


@dataclass
class ExtractionConfig:
    control_topic: str
    scan_topic: str
    image_topic: str
    camera_info_topic: str
    max_image_sync_delta_ns: int


def worker_init(debug_mode: bool) -> None:
    """
    Initializes the logging configuration for worker processes.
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
    Sanitizes LiDAR scan data.
    """
    if not isinstance(scan_array, np.ndarray):
        scan_array = np.array(scan_array, dtype=np.float32)

    cleaned = np.nan_to_num(scan_array, nan=0.0, posinf=max_range, neginf=0.0)
    cleaned = np.clip(cleaned, 0.0, max_range)
    return cleaned.astype(np.float32)


def synchronize_data(src_times: np.ndarray, target_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synchronizes two time series using Nearest Neighbor search.
    """
    if len(target_times) == 0:
        return np.zeros(len(src_times), dtype=np.int64), np.full(len(src_times), np.inf)
        
    idx_sorted = np.searchsorted(target_times, src_times)
    idx_sorted = np.clip(idx_sorted, 0, len(target_times) - 1)
    prev_idx = np.clip(idx_sorted - 1, 0, len(target_times) - 1)
    
    time_diff_curr = np.abs(target_times[idx_sorted] - src_times)
    time_diff_prev = np.abs(target_times[prev_idx] - src_times)
    
    use_prev = time_diff_prev < time_diff_curr
    final_indices = np.where(use_prev, prev_idx, idx_sorted)
    final_deltas = np.where(use_prev, time_diff_prev, time_diff_curr)
    
    return final_indices, final_deltas


def decode_ros_image(msg) -> Optional[np.ndarray]:
    """
    Decodes a ROS Image message to a numpy array.
    """
    try:
        encoding = msg.encoding
        height = msg.height
        width = msg.width
        data = np.frombuffer(msg.data, dtype=np.uint8)
        
        if encoding in ['rgb8', 'bgr8']:
            img = data.reshape((height, width, 3))
            if encoding == 'rgb8':
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif encoding == 'rgba8':
            img = data.reshape((height, width, 4))
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif encoding == 'bgra8':
            img = data.reshape((height, width, 4))
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif encoding == 'mono8':
            img = data.reshape((height, width))
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            return None
        return img
    except Exception:
        return None


def find_topic_in_bag(target: str, bag_topics: Set[str]) -> Optional[str]:
    """
    Robustly finds a topic in the bag, handling leading slashes.
    """
    if target in bag_topics:
        return target
    # Try removing leading slash
    if target.lstrip('/') in bag_topics:
        return target.lstrip('/')
    # Try adding leading slash
    if '/' + target.lstrip('/') in bag_topics:
        return '/' + target.lstrip('/')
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
    """
    logger = logging.getLogger(__name__)
    bag_name = bag_path.name
    out_dir = output_root / bag_name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if save_images:
        (out_dir / "images").mkdir(exist_ok=True)

    t_start_total = time.perf_counter()

    cmd_data: List[List[float]] = []
    cmd_times: List[int] = []
    scan_data: List[np.ndarray] = []
    scan_times: List[int] = []
    image_data: List[np.ndarray] = []
    image_times: List[int] = []

    scan_meta = {}
    camera_meta = {}
    tf_static_list = []
    
    # --- 1. Read Bag File ---
    t_start_read = time.perf_counter()
    try:
        with AnyReader([bag_path]) as reader:
            bag_topics = set(reader.topics.keys())
            logger.debug(f"Available topics: {bag_topics}")
            
            # Find topics
            control_topic = find_topic_in_bag(config.control_topic, bag_topics)
            scan_topic = find_topic_in_bag(config.scan_topic, bag_topics)
            image_topic = find_topic_in_bag(config.image_topic, bag_topics) if save_images else None
            camera_info_topic = find_topic_in_bag(config.camera_info_topic, bag_topics) if save_images else None
            tf_static_topic = find_topic_in_bag('/tf_static', bag_topics)
            
            if not control_topic:
                logger.error(f"Control topic {config.control_topic} not found in bag.")
                return
            if not scan_topic:
                logger.error(f"Scan topic {config.scan_topic} not found in bag.")
                return
            
            logger.info(f"Using topics: control={control_topic}, scan={scan_topic}, image={image_topic}, camera_info={camera_info_topic}")
            
            # Build topic list
            topics_to_read = [control_topic, scan_topic]
            if tf_static_topic:
                topics_to_read.append(tf_static_topic)
            if image_topic and save_images:
                topics_to_read.append(image_topic)
            if camera_info_topic and save_images:
                topics_to_read.append(camera_info_topic)
            
            for conn, timestamp, rawdata in reader.messages(connections=[
                c for c in reader.connections if c.topic in topics_to_read
            ]):
                msg = reader.deserialize(rawdata, conn.msgtype)
                
                if conn.topic == control_topic:
                    steer = msg.lateral.steering_tire_angle
                    accel = msg.longitudinal.acceleration
                    cmd_data.append([steer, accel])
                    cmd_times.append(timestamp)
                    
                elif conn.topic == scan_topic:
                    ranges = np.array(msg.ranges, dtype=np.float32)
                    ranges = clean_scan_array(ranges, msg.range_max)
                    scan_data.append(ranges)
                    scan_times.append(timestamp)
                    
                    if not scan_meta:
                        scan_meta = {
                            'angle_min': float(msg.angle_min),
                            'angle_max': float(msg.angle_max),
                            'angle_increment': float(msg.angle_increment),
                            'range_min': float(msg.range_min),
                            'range_max': float(msg.range_max),
                            'frame_id': str(msg.header.frame_id)
                        }
                        
                elif conn.topic == image_topic and save_images:
                    img = decode_ros_image(msg)
                    if img is not None:
                        image_data.append(img)
                        image_times.append(timestamp)
                        
                elif conn.topic == camera_info_topic and save_images:
                    # Capture camera intrinsic parameters
                    if not camera_meta:
                        camera_meta = {
                            'height': int(msg.height),
                            'width': int(msg.width),
                            'k': list(msg.k),
                            'd': list(msg.d),
                            'frame_id': str(msg.header.frame_id)
                        }
                        logger.info(f"Captured camera_info: {camera_meta['width']}x{camera_meta['height']}, frame={camera_meta['frame_id']}")
                        
                elif conn.topic == tf_static_topic:
                    for tf in msg.transforms:
                        tf_static_list.append({
                            'frame_id': str(tf.header.frame_id),
                            'child_frame_id': str(tf.child_frame_id),
                            'translation': {
                                'x': float(tf.transform.translation.x),
                                'y': float(tf.transform.translation.y),
                                'z': float(tf.transform.translation.z)
                            },
                            'rotation': {
                                'x': float(tf.transform.rotation.x),
                                'y': float(tf.transform.rotation.y),
                                'z': float(tf.transform.rotation.z),
                                'w': float(tf.transform.rotation.w)
                            }
                        })
                    
    except Exception as e:
        logger.error(f"Error reading bag {bag_path}: {e}")
        return

    t_end_read = time.perf_counter()

    if not cmd_data or not scan_data:
        logger.warning(f"Bag {bag_name} has no valid control or scan data. Skipping.")
        return

    # Log camera_meta status
    if save_images:
        if camera_meta:
            logger.info(f"Camera intrinsics captured successfully: K={camera_meta['k'][:3]}...")
        else:
            logger.warning(f"No camera_info captured for {bag_name}! Check topic: {config.camera_info_topic}")

    # Convert to NumPy
    np_cmd_data = np.array(cmd_data, dtype=np.float32)
    np_cmd_times = np.array(cmd_times, dtype=np.int64)
    np_scan_data = np.array(scan_data, dtype=np.float32)
    np_scan_times = np.array(scan_times, dtype=np.int64)
    np_image_times = np.array(image_times, dtype=np.int64)

    # --- 2. Synchronize Data ---
    t_start_sync = time.perf_counter()
    
    sort_idx = np.argsort(np_cmd_times)
    np_cmd_times = np_cmd_times[sort_idx]
    np_cmd_data = np_cmd_data[sort_idx]

    indices, deltas = synchronize_data(np_scan_times, np_cmd_times)
    synced_cmds = np_cmd_data[indices]
    synced_steers = synced_cmds[:, 0]
    synced_accels = synced_cmds[:, 1]
    
    synced_image_indices = None
    synced_image_deltas = None
    valid_image_mask = None
    
    if len(np_image_times) > 0 and save_images:
        synced_image_indices, synced_image_deltas = synchronize_data(np_scan_times, np_image_times)
        valid_image_mask = synced_image_deltas < config.max_image_sync_delta_ns
        logger.info(f"Image sync: {np.sum(valid_image_mask)}/{len(valid_image_mask)} valid pairs")
        
    t_end_sync = time.perf_counter()

    # --- 3. Save Results ---
    t_start_save = time.perf_counter()
    
    np.save(out_dir / 'scans.npy', np_scan_data)
    np.save(out_dir / 'steers.npy', synced_steers)
    np.save(out_dir / 'accelerations.npy', synced_accels)
    
    # Save calibration data
    calib_data = {
        'scan_meta': scan_meta,
        'camera_meta': camera_meta,
        'tf_static': tf_static_list
    }
    with open(out_dir / 'calibration.json', 'w') as f:
        json.dump(calib_data, f, indent=2)
    
    # Save images
    if save_images and len(image_data) > 0:
        np.save(out_dir / 'image_indices.npy', synced_image_indices)
        np.save(out_dir / 'image_valid_mask.npy', valid_image_mask)
        
        for i, img in enumerate(image_data):
            img_path = out_dir / 'images' / f'img_{i:06d}.jpg'
            cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    
    t_end_save = time.perf_counter()
    
    logger.info(f"[{bag_name}] Done. Read: {t_end_read - t_start_read:.1f}s, "
                f"Sync: {t_end_sync - t_start_sync:.1f}s, Save: {t_end_save - t_start_save:.1f}s, "
                f"Scans: {len(np_scan_data)}, Images: {len(image_data)}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract and synchronize scan, control, and image data from ROS 2 bags.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--bags-dir', type=Path, help='Path to directory containing rosbag folders.')
    group.add_argument('--seq-dirs', type=Path, nargs='+', help='List of specific sequence directories.')
    parser.add_argument('--outdir', type=Path, required=True, help='Root directory for output files.')
    
    parser.add_argument('--control-topic', type=str, default='/awsim/control_cmd')
    parser.add_argument('--scan-topic', type=str, default='/sensing/lidar/scan')
    parser.add_argument('--image-topic', type=str, default='/sensing/camera/image_raw')
    parser.add_argument('--camera-info-topic', type=str, default='/sensing/camera/camera_info',
                        help='Camera info topic for intrinsic parameters.')
    parser.add_argument('--max-image-sync-delta-ms', type=float, default=100.0)
    parser.add_argument('--no-images', action='store_true')
    parser.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument('--debug', action='store_true')

    args = parser.parse_args()
    setup_logger(args.debug)
    logger = logging.getLogger(__name__)

    bag_dirs = []
    if args.bags_dir:
        p = args.bags_dir.expanduser().resolve()
        bag_dirs = [x.parent for x in p.rglob("metadata.yaml")]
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

    num_workers = min(max(1, args.workers), len(bag_dirs))
    logger.info(f"Found {len(bag_dirs)} bags. Processing with {num_workers} workers.")
    logger.info(f"Camera info topic: {args.camera_info_topic}")

    config = ExtractionConfig(
        control_topic=args.control_topic,
        scan_topic=args.scan_topic,
        image_topic=args.image_topic,
        camera_info_topic=args.camera_info_topic,
        max_image_sync_delta_ns=int(args.max_image_sync_delta_ms * 1e6)
    )
    
    output_root = args.outdir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    worker_fn = partial(
        process_bag, 
        output_root=output_root, 
        config=config, 
        debug=args.debug,
        save_images=not args.no_images
    )

    if num_workers == 1:
        for bag_path in bag_dirs:
            worker_fn(bag_path)
    else:
        with Pool(num_workers, initializer=worker_init, initargs=(args.debug,)) as pool:
            pool.map(worker_fn, bag_dirs)

    logger.info("All bags processed.")


if __name__ == '__main__':
    main()
