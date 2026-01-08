#!/usr/bin/env python3
"""
Standalone test for route feature extraction - avoids problematic imports.
"""

import sys
from pathlib import Path
import numpy as np
import torch

# Direct imports (avoid importing from run.py which has problematic dependencies)
try:
    import open3d as o3d
    from scipy.spatial import cKDTree
    HAS_DEPS = True
except ImportError as e:
    print(f"❌ Missing dependencies: {e}")
    HAS_DEPS = False
    sys.exit(1)


def extract_route_features_standalone(scene_dir, route_positions, radius=0.5, max_points=2048):
    """Standalone version of route feature extraction."""
    scene_dir = Path(scene_dir)
    scene_id = scene_dir.name
    
    # Load point cloud and features
    pcd_file = scene_dir / "full_pcd.ply"
    feats_file = scene_dir / "full_feats.pt"
    
    if not pcd_file.exists():
        raise FileNotFoundError(f"Point cloud not found: {pcd_file}")
    if not feats_file.exists():
        raise FileNotFoundError(f"Features not found: {feats_file}")
    
    print(f"Loading point cloud from: {pcd_file}")
    pcd = o3d.io.read_point_cloud(str(pcd_file))
    points = np.asarray(pcd.points)
    print(f"  Loaded {len(points)} points")
    
    print(f"Loading features from: {feats_file}")
    feats = torch.load(str(feats_file), map_location='cpu')
    if isinstance(feats, torch.Tensor):
        feats = feats.numpy()
    print(f"  Loaded features shape: {feats.shape}")
    
    # Verify alignment
    if len(points) != feats.shape[0]:
        raise ValueError(
            f"Point cloud and features misaligned: "
            f"{len(points)} points vs {feats.shape[0]} features"
        )
    
    # Build KDTree for fast radius search
    print("Building KDTree...")
    kdtree = cKDTree(points)
    
    # Extract features for each route position
    print(f"Extracting features for {len(route_positions)} waypoints...")
    route_features = []
    route_positions = np.array(route_positions)
    
    for i, waypoint_pos in enumerate(route_positions):
        # Find nearby points within radius
        neighbor_indices = kdtree.query_ball_point(waypoint_pos, radius)
        
        if len(neighbor_indices) == 0:
            # Fallback: use nearest neighbor
            dist, nearest_idx = kdtree.query(waypoint_pos, k=1)
            neighbor_indices = [nearest_idx]
            print(f"  Waypoint {i}: No neighbors in radius, using nearest (dist={dist:.3f}m)")
        else:
            # Sample up to max_points if too many
            if len(neighbor_indices) > max_points:
                import random
                neighbor_indices = random.sample(neighbor_indices, max_points)
            if i < 3:  # Print first few for debugging
                print(f"  Waypoint {i}: Found {len(neighbor_indices)} neighbors")
        
        # Pool features: mean pooling of nearby point features
        neighbor_feats = feats[neighbor_indices]  # [N, 1024]
        pooled_feat = np.mean(neighbor_feats, axis=0)  # [1024]
        route_features.append(pooled_feat)
    
    route_features = np.array(route_features)  # [T, 1024]
    return route_features


def main():
    base_dir = Path(__file__).parent
    hovsg_base_path = base_dir / "HOV-SG" / "data" / "scene_graphs" / "hm3dsem"
    
    # Find first scene
    scene_dirs = [d for d in hovsg_base_path.iterdir() if d.is_dir()] if hovsg_base_path.exists() else []
    if not scene_dirs:
        print(f"❌ No scene directories found in {hovsg_base_path}")
        return
    
    scene_dir = scene_dirs[0]
    print(f"Testing with scene: {scene_dir.name}")
    
    # Create a simple test route (first few positions from nav graph)
    # We'll use a simple straight line for testing
    nav_graph_file = scene_dir / "graph" / "nav_graph" / "global_nav_graph_graph.json"
    
    if nav_graph_file.exists():
        import json
        with open(nav_graph_file, 'r') as f:
            nav_data = json.load(f)
        
        # Get first 10 node positions as test route
        nodes = nav_data.get('nodes', [])[:10]
        route_positions = [node['pos'] for node in nodes if 'pos' in node and len(node.get('pos', [])) == 3]
        
        if len(route_positions) < 2:
            print("❌ Not enough positions in nav graph")
            return
        
        print(f"Using {len(route_positions)} waypoints from nav graph")
    else:
        # Fallback: use dummy positions
        print("⚠️  Nav graph not found, using dummy route")
        route_positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ]
    
    try:
        route_features = extract_route_features_standalone(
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
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

