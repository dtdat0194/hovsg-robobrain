import math
import os
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
import argparse
import random

import habitat_sim
import numpy as np

from typing import Dict, List, Tuple

from habitat_utils import save_obs, make_cfg


def generate_random_poses(sim, num_frames=1000):
    """Generate poses by sampling random navigable points and orientations.
    
    Args:
        sim: habitat_sim.Simulator instance
        num_frames: Number of frames to generate
    
    Returns:
        List of pose vectors [x, y, z, qx, qy, qz, qw]
    """
    poses_list = []
    
    for i in range(num_frames):
        # Sample random navigable point
        random_pt = sim.pathfinder.get_random_navigable_point()
        
        # Sample random orientation (yaw rotation around vertical axis)
        yaw = random.uniform(0, 2 * math.pi)
        pitch = random.uniform(-math.pi / 6, math.pi / 6)  # Small pitch variation
        roll = 0  # Keep roll at 0
        
        # Convert to quaternion
        rot = R.from_euler('zyx', [yaw, pitch, roll], degrees=False)
        quat = rot.as_quat()  # Returns [x, y, z, w]
        
        # Create pose vector [x, y, z, qx, qy, qz, qw]
        pose = np.array([random_pt[0], random_pt[1], random_pt[2],
                        quat[0], quat[1], quat[2], quat[3]])
        poses_list.append(pose)
    
    return poses_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="the directory where hm3dsem dataset is stored. This directory should contain val and train subfolders",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="the directory where the generated data will be saved. This directory should contain val or train subfolders.",
    )
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--scene_id", type=str, required=True, help="Scene ID (e.g., 00018-as8Y8AYx6yW)")
    parser.add_argument("--num_frames", type=int, default=1000, help="Number of frames to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    split = args.split
    scene_dir = args.scene_id
    scene_name = scene_dir.split("-")[-1]
    
    root_dataset_dir = args.dataset_dir
    root_save_dir = args.save_dir
    
    scene_data_dir = f"{root_dataset_dir}/{split}/{scene_dir}/"
    save_dir = f"{root_save_dir}/{split}/{scene_dir}"
    
    # Check if scene file exists
    scene_mesh_basis = os.path.join(scene_data_dir, scene_name + ".basis.glb")
    if not os.path.exists(scene_mesh_basis):
        print(f"Error: Scene file not found at {scene_mesh_basis}")
        return
    
    print(f"Scene: {scene_mesh_basis}")
    os.makedirs(save_dir, exist_ok=True)

    sim_settings = {
        "scene": scene_mesh_basis,
        "default_agent": 0,
        "sensor_height": 1.5,
        "color_sensor": True,
        "depth_sensor": True,
        "semantic_sensor": True,
        "lidar_sensor": False,
        "move_forward": 0.25,
        "move_backward": 0.25,
        "turn_left": 10,
        "turn_right": 10,
        "look_up": 10,
        "look_down": 10,
        "look_left": 10,
        "look_right": 10,
        "width": 1080,
        "height": 720,
        "enable_physics": False,
        "seed": args.seed,
        "lidar_fov": 360,
        "depth_img_for_lidar_n": 20,
        "img_save_dir": save_dir,
    }
    os.environ["MAGNUM_LOG"] = "quiet"
    os.environ["HABITAT_SIM_LOG"] = "quiet"

    sim_cfg = make_cfg(sim_settings, root_dataset_dir, scene_data_dir, scene_name)
    sim = habitat_sim.Simulator(sim_cfg)
    scene = sim.semantic_scene
    print(f"Scene loaded: {len(scene.levels)} levels, {len(scene.regions)} regions, {len(scene.objects)} objects")

    # Generate poses by sampling random navigable points
    print(f"Generating {args.num_frames} poses by sampling random navigable points...")
    poses_list = generate_random_poses(sim, num_frames=args.num_frames)
    print(f"Generated {len(poses_list)} poses")

    # Save observations at each pose
    pbar = tqdm(poses_list, total=len(poses_list), desc="saving frames")
    steps = 0
    for pose in pbar:
        pbar.set_description(f"saving frame {steps}/{len(poses_list)}")
        agent = sim.get_agent(0)
        agent_state = agent.get_state()
        agent_state.sensor_states["color_sensor"].position = pose[:3]
        agent_state.sensor_states["color_sensor"].rotation = pose[3:]
        agent_state.sensor_states["depth_sensor"].position = pose[:3]
        agent_state.sensor_states["depth_sensor"].rotation = pose[3:]
        agent_state.sensor_states["semantic"].position = pose[:3]
        agent_state.sensor_states["semantic"].rotation = pose[3:]
        agent.set_state(agent_state, reset_sensors=True, infer_sensor_states=False)
        obs = sim.get_sensor_observations(0)
        save_obs(save_dir, sim_settings, obs, pose, steps)
        steps += 1
    
    print(f"Saved {steps} frames to {save_dir}")


if __name__ == "__main__":
    main()

