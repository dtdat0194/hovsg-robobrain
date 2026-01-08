#!/usr/bin/env python3
"""
Debug script for Milestone 1: Route computation on navigation graphs.
Tests route computation on a single scene's nav graph.
"""

import json
import sys
from pathlib import Path
import numpy as np
import networkx as nx

# Import the route computation functions from run.py
sys.path.insert(0, str(Path(__file__).parent))
from run import load_nav_graph_as_nx


def debug_route_computation(scene_dir, num_test_pairs=5):
    """
    Test route computation on a scene's navigation graph.
    
    Args:
        scene_dir: Path to scene directory (e.g., HOV-SG/data/scene_graphs/hm3dsem/00829-QaLdnwvtxbs)
        num_test_pairs: Number of random start/goal pairs to test
    """
    scene_dir = Path(scene_dir)
    nav_graph_file = scene_dir / "graph" / "nav_graph" / "global_nav_graph_graph.json"
    
    if not nav_graph_file.exists():
        print(f"❌ Navigation graph not found: {nav_graph_file}")
        return
    
    print(f"Loading navigation graph from: {nav_graph_file}")
    nav_graph, node_id_to_pos = load_nav_graph_as_nx(nav_graph_file)
    
    print(f"\n📊 Graph Statistics:")
    print(f"  Nodes: {len(nav_graph.nodes)}")
    print(f"  Edges: {len(nav_graph.edges)}")
    
    # Get all node IDs and positions
    node_ids = list(nav_graph.nodes)
    node_positions = np.array([node_id_to_pos[nid] for nid in node_ids])
    
    print(f"\n🧪 Testing {num_test_pairs} random start/goal pairs:")
    print("-" * 80)
    
    import random
    for i in range(num_test_pairs):
        # Sample random start/goal pairs
        start_node_id, goal_node_id = random.sample(node_ids, 2)
        start_pos = node_id_to_pos[start_node_id]
        goal_pos = node_id_to_pos[goal_node_id]
        
        # Compute shortest path
        try:
            route_node_ids = nx.shortest_path(nav_graph, start_node_id, goal_node_id, weight='dist')
            route_positions = [node_id_to_pos[nid] for nid in route_node_ids]
            
            # Compute geodesic distance
            geodesic_dist = 0.0
            for j in range(len(route_node_ids) - 1):
                edge_data = nav_graph.get_edge_data(route_node_ids[j], route_node_ids[j + 1])
                geodesic_dist += edge_data.get('dist', 0.0)
            
            # Compute Euclidean distance for comparison
            euclidean_dist = float(np.linalg.norm(np.array(start_pos) - np.array(goal_pos)))
            
            print(f"\nTest {i+1}:")
            print(f"  Start node: {start_node_id} at {start_pos}")
            print(f"  Goal node:  {goal_node_id} at {goal_pos}")
            print(f"  Route length: {len(route_node_ids)} nodes")
            print(f"  Geodesic distance: {geodesic_dist:.2f}m")
            print(f"  Euclidean distance: {euclidean_dist:.2f}m")
            print(f"  First position: {route_positions[0]}")
            print(f"  Last position: {route_positions[-1]}")
            
        except nx.NetworkXNoPath:
            print(f"\nTest {i+1}: ❌ No path found between nodes")
            print(f"  Start node: {start_node_id} at {start_pos}")
            print(f"  Goal node:  {goal_node_id} at {goal_pos}")
    
    print("\n" + "=" * 80)
    print("✅ Route computation test completed!")


if __name__ == "__main__":
    # Default to first available scene
    base_dir = Path(__file__).parent
    hovsg_base_path = base_dir / "HOV-SG" / "data" / "scene_graphs" / "hm3dsem"
    
    # Find first scene with nav graph
    scene_dirs = [d for d in hovsg_base_path.iterdir() if d.is_dir()] if hovsg_base_path.exists() else []
    
    if not scene_dirs:
        print(f"❌ No scene directories found in {hovsg_base_path}")
        sys.exit(1)
    
    # Use first scene or command line argument
    if len(sys.argv) > 1:
        scene_dir = Path(sys.argv[1])
    else:
        scene_dir = scene_dirs[0]
    
    num_pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    
    debug_route_computation(scene_dir, num_test_pairs=num_pairs)

