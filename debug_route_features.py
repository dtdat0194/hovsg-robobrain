#!/usr/bin/env python3
"""
Debug script for Milestone 2: Route feature extraction.
Tests feature extraction from full_pcd.ply and full_feats.pt along route positions.
"""

import sys
from pathlib import Path
import numpy as np

# Import the route feature extraction function from run.py
sys.path.insert(0, str(Path(__file__).parent))
from run import extract_route_features, create_episodes_from_scene_graphs


def debug_route_features(scene_dir=None, episode_idx=0):
    """
    Test route feature extraction on a single episode.
    
    Args:
        scene_dir: Path to scene directory (optional, will use first available if None)
        episode_idx: Index of episode to test (default: 0)
    """
    base_dir = Path(__file__).parent
    hovsg_base_path = base_dir / "HOV-SG" / "data" / "scene_graphs"
    
    # Create episodes to get route positions
    print("Creating episodes to get route positions...")
    episodes = create_episodes_from_scene_graphs(hovsg_base_path, num_episodes_per_scene=1)
    
    if not episodes:
        print("❌ No episodes found. Make sure scene graphs exist.")
        return
    
    if episode_idx >= len(episodes):
        print(f"❌ Episode index {episode_idx} out of range (have {len(episodes)} episodes)")
        return
    
    episode = episodes[episode_idx]
    print(f"\n📋 Episode: {episode['episode_id']}")
    print(f"   Scene: {episode['scene_id']}")
    print(f"   Route length: {len(episode['reference_path_positions'])} waypoints")
    
    # Get scene directory
    if scene_dir is None:
        scene_name = episode['scene_id'].split('/')[-1]
        scene_dir = hovsg_base_path / "hm3dsem" / scene_name
    else:
        scene_dir = Path(scene_dir)
    
    if not scene_dir.exists():
        print(f"❌ Scene directory not found: {scene_dir}")
        return
    
    # Extract route features
    print(f"\n🔍 Extracting route features from: {scene_dir}")
    route_positions = episode['reference_path_positions']
    
    try:
        route_features = extract_route_features(
            scene_dir=scene_dir,
            route_positions=route_positions,
            radius=0.5,
            max_points=2048
        )
        
        print(f"\n✅ Route features extracted successfully!")
        print(f"   Shape: {route_features.shape}")
        print(f"   Expected: [{len(route_positions)}, 1024]")
        print(f"   Feature stats:")
        print(f"     Mean: {np.mean(route_features):.4f}")
        print(f"     Std:  {np.std(route_features):.4f}")
        print(f"     Min:  {np.min(route_features):.4f}")
        print(f"     Max:  {np.max(route_features):.4f}")
        
        # Show first few waypoints
        print(f"\n   First 3 waypoint features (first 5 dims):")
        for i in range(min(3, len(route_features))):
            print(f"     Waypoint {i}: {route_features[i, :5]}")
        
    except Exception as e:
        print(f"❌ Error extracting route features: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    scene_dir = sys.argv[1] if len(sys.argv) > 1 else None
    episode_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    
    debug_route_features(scene_dir=scene_dir, episode_idx=episode_idx)

