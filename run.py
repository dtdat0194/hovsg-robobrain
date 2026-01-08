#!/usr/bin/env python3
"""
Inference-only pipeline to test RoboBrain2.0-7B instruction generation 
on exactly 3 VLN-CE R2R episodes using HOV-SG 3D scene graphs.
"""

import json
import gzip
import re
import sys
import os
from pathlib import Path

# Set HuggingFace cache to shared location BEFORE importing anything
SHARED_CACHE = Path("/fs/nexus-scratch/dtdat/hf_cache")
SHARED_CACHE.mkdir(parents=True, exist_ok=True)
(SHARED_CACHE / "hub").mkdir(parents=True, exist_ok=True)

# Set ALL HuggingFace cache environment variables
os.environ["HF_HOME"] = str(SHARED_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(SHARED_CACHE / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(SHARED_CACHE / "hub")
os.environ["HF_DATASETS_CACHE"] = str(SHARED_CACHE / "datasets")

# Explicitly set HF_TOKEN from shared cache if it exists
token_file = SHARED_CACHE / "token"
if token_file.exists():
    try:
        with open(token_file, 'r') as f:
            token = f.read().strip()
            if token:
                os.environ["HF_TOKEN"] = token
                print(f"✅ Loaded HuggingFace token from shared cache")
    except Exception as e:
        print(f"⚠️  Could not read token from {token_file}: {e}")
elif "HF_TOKEN" not in os.environ:
    print("⚠️  Warning: No HF_TOKEN found. You may need to authenticate with: huggingface-cli login")

# Fix torch.compiler compatibility issue
try:
    import torch
    if hasattr(torch, 'compiler'):
        # Check if is_compiling exists and is callable
        if not hasattr(torch.compiler, 'is_compiling'):
            def is_compiling():
                return False
            torch.compiler.is_compiling = is_compiling
        elif not callable(getattr(torch.compiler, 'is_compiling', None)):
            # Function exists but not callable - replace it
            def is_compiling():
                return False
            torch.compiler.is_compiling = is_compiling
except Exception:
    pass

# Now import other modules
# from PIL import Image
import numpy as np
import networkx as nx
import torch

# Try to import open3d (may not be available in all environments)
try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    o3d = None

# Try to import scipy (for KDTree)
try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    cKDTree = None

# Add RoboBrain2.0 code to path
rb_path = Path(__file__).parent / "code" / "RoboBrain2.0"
sys.path.insert(0, str(rb_path))

from inference import UnifiedInference


def extract_json_from_text(text):
    """
    Extract the first valid JSON object from text.
    Handles cases where JSON is wrapped in markdown code blocks or has extra text.
    Also looks for "as follows:" pattern that RoboBrain uses.
    """
    if not text:
        return None
    
    # Check if text looks like coordinates (array of tuples) - skip these
    if re.match(r'^\s*\[(\s*\(\d+,\s*\d+\),?\s*)+\]\s*$', text.strip()):
        return None
    
    # Try to extract text after "as follows:" (RoboBrain often uses this pattern)
    as_follows_pattern = r'as follows[:\s]+(.*?)(?:\n\n|\Z)'
    as_follows_match = re.search(as_follows_pattern, text, re.DOTALL | re.IGNORECASE)
    if as_follows_match:
        extracted_text = as_follows_match.group(1).strip()
        # Try to parse this extracted text as JSON
        try:
            # First try direct JSON parse
            parsed = json.loads(extracted_text)
            if isinstance(parsed, dict) and 'instruction_text' in parsed:
                return parsed
        except json.JSONDecodeError:
            # If not valid JSON, try to find JSON object in the extracted text
            json_obj_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
            json_match = re.search(json_obj_pattern, extracted_text, re.DOTALL)
            if json_match:
                try:
                    parsed = json.loads(json_match.group(0))
                    if isinstance(parsed, dict) and 'instruction_text' in parsed:
                        return parsed
                except json.JSONDecodeError:
                    pass
    
    # Try to find JSON in markdown code blocks first
    json_block_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
    match = re.search(json_block_pattern, text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict) and 'instruction_text' in parsed:
                return parsed
        except json.JSONDecodeError:
            pass
    
    # Try to find JSON object directly (look for { ... })
    json_obj_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.finditer(json_obj_pattern, text, re.DOTALL)
    for match in matches:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict) and 'instruction_text' in parsed:
                return parsed
        except json.JSONDecodeError:
            continue
    
    # Handle malformed JSON like ["instruction_text": "..."] - convert to {"instruction_text": "..."}
    malformed_pattern = r'\["instruction_text"\s*:\s*"([^"]+)"\]'
    malformed_match = re.search(malformed_pattern, text, re.DOTALL)
    if malformed_match:
        instruction_text = malformed_match.group(1)
        # Unescape any escaped quotes
        instruction_text = instruction_text.replace('\\"', '"')
        return {'instruction_text': instruction_text}
    
    # Try to extract instruction_text value even if JSON is malformed
    # Look for patterns like "instruction_text": "..." or instruction_text: "..."
    instruction_patterns = [
        r'"instruction_text"\s*:\s*"([^"]+)"',  # Standard JSON
        r'instruction_text\s*:\s*"([^"]+)"',     # Without quotes around key
        r'"instruction_text"\s*:\s*([^,\]\}]+)', # Without quotes around value
    ]
    
    for pattern in instruction_patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            instruction_text = match.group(1).strip()
            # Remove surrounding quotes if present
            if instruction_text.startswith('"') and instruction_text.endswith('"'):
                instruction_text = instruction_text[1:-1]
            # Unescape any escaped characters
            instruction_text = instruction_text.replace('\\"', '"').replace('\\n', '\n')
            if instruction_text:
                return {'instruction_text': instruction_text}
    
    # Last resort: try parsing the entire text
    try:
        parsed = json.loads(text.strip())
        if isinstance(parsed, dict) and 'instruction_text' in parsed:
            return parsed
    except json.JSONDecodeError:
        pass
    
        return None


def load_hovsg_scene_graph(scene_graph_path):
    """
    Load HOV-SG scene graph data from the given path.
    
    Args:
        scene_graph_path: Path to scene graph directory (e.g., .../00829-QaLdnwvtxbs)
    
    Returns:
        dict with scene graph information: rooms, objects, nav_graph, top_down_image
    """
    scene_graph_path = Path(scene_graph_path)
    
    if not scene_graph_path.exists():
        print(f"  ⚠️  Scene graph path does not exist: {scene_graph_path}")
        return None
    
    print(f"  Loading HOV-SG scene graph from: {scene_graph_path}")
    
    result = {
        'rooms': [],
        'objects': [],
        'nav_graph': None,
        'top_down_image': None,
        'scene_id': scene_graph_path.name
    }
    
    # Load rooms
    rooms_dir = scene_graph_path / "graph" / "rooms"
    if rooms_dir.exists():
        room_files = sorted([f for f in rooms_dir.glob("*.json")])
        for room_file in room_files:
            try:
                with open(room_file, 'r') as f:
                    room_data = json.load(f)
                    # Extract key room information
                    room_info = {
                        'room_id': room_file.stem,
                        'label': room_data.get('label', 'unknown'),
                        'name': room_data.get('name', ''),
                    }
                    result['rooms'].append(room_info)
            except Exception as e:
                print(f"    ⚠️  Could not load room {room_file}: {e}")
        print(f"    Loaded {len(result['rooms'])} rooms")
    
    # Load objects (sample first 20 to avoid too much data)
    objects_dir = scene_graph_path / "graph" / "objects"
    if objects_dir.exists():
        object_files = sorted([f for f in objects_dir.glob("*.json")])[:20]  # Limit to 20 objects
        for obj_file in object_files:
            try:
                with open(obj_file, 'r') as f:
                    obj_data = json.load(f)
                    # Extract key object information
                    obj_info = {
                        'object_id': obj_file.stem,
                        'label': obj_data.get('label', 'unknown'),
                        'name': obj_data.get('name', ''),
                    }
                    result['objects'].append(obj_info)
            except Exception as e:
                print(f"    ⚠️  Could not load object {obj_file}: {e}")
        print(f"    Loaded {len(result['objects'])} objects (sampled)")
    
    # Load navigation graph (just metadata, not full graph)
    nav_graph_file = scene_graph_path / "graph" / "nav_graph" / "global_nav_graph_graph.json"
    if nav_graph_file.exists():
        try:
            with open(nav_graph_file, 'r') as f:
                nav_data = json.load(f)
                # Extract summary info (number of nodes, edges)
                result['nav_graph'] = {
                    'num_nodes': len(nav_data.get('nodes', [])),
                    'num_edges': len(nav_data.get('edges', [])),
                }
                print(f"    Navigation graph: {result['nav_graph']['num_nodes']} nodes, {result['nav_graph']['num_edges']} edges")
        except Exception as e:
            print(f"    ⚠️  Could not load nav graph: {e}")
    
    # Find top-down RGB image
    top_down_image = scene_graph_path / "graph" / "nav_graph" / "top_down_rgb.png"
    if top_down_image.exists():
        result['top_down_image'] = str(top_down_image)
        print(f"    ✅ Found top-down image: {top_down_image}")
    else:
        print(f"    ⚠️  Top-down image not found: {top_down_image}")
    
    return result


def construct_sg_v0_with_hovsg(episode, hovsg_data):
    """
    Construct enriched scene graph JSON (sg_v0) from episode data and HOV-SG scene graph.
    
    Args:
        episode: R2R episode data
        hovsg_data: HOV-SG scene graph data from load_hovsg_scene_graph()
    
    Returns:
        dict with enriched scene graph information
    """
    scene_id = episode.get('scene_id', '')
    scan = scene_id.split('/')[1] if '/' in scene_id else scene_id
    
    sg_v0 = {
        "scene_id": scene_id,
        "scan": scan,
        "start_position": episode.get('start_position'),
        "start_rotation": episode.get('start_rotation'),
        "goal_position": episode.get('goals', [{}])[0].get('position') if episode.get('goals') else None,
        "geodesic_distance": episode.get('info', {}).get('geodesic_distance'),
        "reference_path_length": len(episode.get('reference_path', []))
    }
    
    # Add HOV-SG scene graph information
    if hovsg_data:
        sg_v0['scene_graph'] = {
            'rooms': hovsg_data.get('rooms', []),
            'num_objects': len(hovsg_data.get('objects', [])),
            'object_labels': list(set([obj.get('label', '') for obj in hovsg_data.get('objects', [])]))[:10],  # Top 10 unique labels
            'nav_graph_nodes': hovsg_data.get('nav_graph', {}).get('num_nodes', 0),
            'nav_graph_edges': hovsg_data.get('nav_graph', {}).get('num_edges', 0),
        }
    
    return sg_v0


def build_prompt(sg_v0):
    """Build the prompt for instruction generation with HOV-SG scene graph context."""
    prompt = f"""You are an AI assistant tasked with generating detailed, context-rich indoor navigation instructions in the style of Room-to-Room (R2R).

Your task is to generate a comprehensive natural language instruction that guides a robot from a start position to a goal position in an indoor environment.

You have access to a 3D scene graph that provides rich spatial and semantic information about the environment, including:
- Room types and layouts
- Objects and landmarks in the scene
- Navigation graph structure

CRITICAL REQUIREMENTS FOR DETAILED INSTRUCTIONS:
- Provide DETAILED, step-by-step instructions with rich spatial context
- Use the scene graph information (rooms, objects) to create context-aware instructions
- Include specific landmarks, furniture, and environmental features from the scene graph
- Describe spatial relationships clearly (e.g., "on your left", "straight ahead", "to the right of")
- Mention room types, doorways, hallways, and transitions between spaces based on the scene graph
- Include directional cues with context (e.g., "turn left at the corner where you see the [object]", "walk straight past the [landmark]")
- Describe what the robot should see or encounter at each step
- Use natural, conversational language that provides spatial awareness
- Make the instruction detailed enough that a robot can follow it with confidence
- The instruction should be comprehensive, typically 3-4 sentences with multiple waypoints

OUTPUT FORMAT:
- You MUST output STRICT JSON format only (no markdown, no code blocks, no extra text)
- The JSON must have exactly one key: "instruction_text"
- Do NOT include coordinates or numerical positions in the instruction
- Use natural landmarks, directions, and spatial relationships from the scene graph

Here is the scene summary with 3D scene graph information:
{json.dumps(sg_v0, indent=2)}

Generate a DETAILED, context-rich navigation instruction with strong spatial awareness using the scene graph information. Output as STRICT JSON with only the "instruction_text" key."""
    
    return prompt


def find_hovsg_scene_path(scene_id, hovsg_base_path):
    """
    Find HOV-SG scene graph path for a given scene ID.
    
    Args:
        scene_id: Scene ID from R2R episode (e.g., "mp3d/zsNo4HB9uLZ/zsNo4HB9uLZ.glb" or "hm3d/00829-QaLdnwvtxbs")
        hovsg_base_path: Base path to HOV-SG scene graphs
    
    Returns:
        Path to scene graph directory or None if not found
    """
    hovsg_base_path = Path(hovsg_base_path)
    
    # Extract scene name from scene_id
    # Handle different formats: "mp3d/zsNo4HB9uLZ/..." or "hm3d/00829-QaLdnwvtxbs" or just "00829-QaLdnwvtxbs"
    if '/' in scene_id:
        parts = scene_id.split('/')
        # Try to find scene name (usually second part)
        scene_name = parts[1] if len(parts) > 1 else parts[0]
    else:
        scene_name = scene_id
    
    # Remove .glb extension if present
    scene_name = scene_name.replace('.glb', '')
    
    # Try to find scene graph directory
    # HOV-SG uses format like "00829-QaLdnwvtxbs" in hm3dsem folder
    scene_graph_path = hovsg_base_path / "hm3dsem" / scene_name
    
    if scene_graph_path.exists():
        return scene_graph_path
    
    # Try alternative: look for any directory matching scene name
    hm3dsem_path = hovsg_base_path / "hm3dsem"
    if hm3dsem_path.exists():
        for subdir in hm3dsem_path.iterdir():
            if subdir.is_dir() and scene_name in subdir.name:
                return subdir
    
    return None


def load_nav_graph_as_nx(nav_graph_file):
    """
    Load navigation graph from JSON file as NetworkX graph.
    
    Args:
        nav_graph_file: Path to global_nav_graph_graph.json
    
    Returns:
        NetworkX graph with nodes (using id as key) and edges with 'dist' weight
    """
    with open(nav_graph_file, 'r') as f:
        nav_graph_data = json.load(f)
    
    # Create NetworkX graph
    G = nx.Graph()
    
    # Add nodes - use node 'id' (list) as the node identifier (convert to tuple for hashability)
    node_id_to_pos = {}
    for node in nav_graph_data.get('nodes', []):
        node_id = tuple(node['id'])  # Convert list to tuple for hashability
        pos = node.get('pos', [])
        if len(pos) == 3:
            G.add_node(node_id, pos=pos, floor_id=node.get('floor_id', 0))
            node_id_to_pos[node_id] = pos
    
    # Add edges - check both 'links' and 'edges' keys
    edges = nav_graph_data.get('links', nav_graph_data.get('edges', []))
    for edge in edges:
        source_id = tuple(edge['source'])
        target_id = tuple(edge['target'])
        
        # Only add edge if both nodes exist
        if source_id in G and target_id in G:
            dist = edge.get('dist', None)
            # If 'dist' not in edge, compute Euclidean distance
            if dist is None:
                pos1 = np.array(node_id_to_pos[source_id])
                pos2 = np.array(node_id_to_pos[target_id])
                dist = float(np.linalg.norm(pos1 - pos2))
            G.add_edge(source_id, target_id, dist=dist)
    
    return G, node_id_to_pos


def create_episodes_from_scene_graphs(hovsg_base_path, num_episodes_per_scene=1):
    """
    Create synthetic episodes from available HOV-SG scene graphs.
    Computes shortest paths on navigation graph for each episode.
    
    Args:
        hovsg_base_path: Base path to HOV-SG scene graphs
        num_episodes_per_scene: Number of episodes to create per scene
    
    Returns:
        List of episode dictionaries with route information
    """
    hovsg_base_path = Path(hovsg_base_path)
    hm3dsem_path = hovsg_base_path / "hm3dsem"
    
    if not hm3dsem_path.exists():
        return []
    
    episodes = []
    
    # Find all scene graph directories
    scene_dirs = [d for d in hm3dsem_path.iterdir() if d.is_dir()]
    scene_dirs.sort()
    
    print(f"Found {len(scene_dirs)} scene graphs")
    
    for scene_dir in scene_dirs:
        scene_id = f"hm3d/{scene_dir.name}"
        nav_graph_file = scene_dir / "graph" / "nav_graph" / "global_nav_graph_graph.json"
        
        if not nav_graph_file.exists():
            print(f"  ⚠️  No navigation graph found for {scene_dir.name}, skipping")
            continue
        
        # Load navigation graph as NetworkX
        try:
            nav_graph, node_id_to_pos = load_nav_graph_as_nx(nav_graph_file)
            
            if len(nav_graph.nodes) < 2:
                print(f"  ⚠️  Not enough nodes in navigation graph for {scene_dir.name}, skipping")
                continue
        
            # Get all node IDs
            node_ids = list(nav_graph.nodes)
            
            # Create episodes by selecting start/goal pairs
            import random
            for ep_idx in range(num_episodes_per_scene):
                # Select start and goal positions from graph nodes
                if len(node_ids) >= 2:
                    # If only one episode, use first and last nodes
                    # If multiple, sample different pairs
                    if num_episodes_per_scene == 1:
                        start_node_id = node_ids[0]
                        goal_node_id = node_ids[-1]
                    else:
                        sampled = random.sample(node_ids, 2)
                        start_node_id = sampled[0]
                        goal_node_id = sampled[1]
                    
                    start_pos = node_id_to_pos[start_node_id]
                    goal_pos = node_id_to_pos[goal_node_id]
                    
                    # Compute shortest path on navigation graph
                    try:
                        route_node_ids = nx.shortest_path(nav_graph, start_node_id, goal_node_id, weight='dist')
                        route_positions = [node_id_to_pos[nid] for nid in route_node_ids]
                        
                        # Compute geodesic distance (sum of edge distances along path)
                        geodesic_dist = 0.0
                        for i in range(len(route_node_ids) - 1):
                            edge_data = nav_graph.get_edge_data(route_node_ids[i], route_node_ids[i + 1])
                            geodesic_dist += edge_data.get('dist', 0.0)
                        
                    except nx.NetworkXNoPath:
                        # If no path exists, fall back to direct connection
                        print(f"  ⚠️  No path found for episode {ep_idx + 1} in {scene_dir.name}, using direct connection")
                        route_node_ids = [start_node_id, goal_node_id]
                        route_positions = [start_pos, goal_pos]
                        # Compute Euclidean distance as fallback
                        geodesic_dist = float(np.linalg.norm(np.array(start_pos) - np.array(goal_pos)))
                    
                    episode = {
                        'episode_id': f"{scene_dir.name}_{ep_idx + 1}",
                        'scene_id': scene_id,
                        'start_position': start_pos,
                        'start_rotation': [0.0, 0.0, 0.0, 1.0],  # Default rotation (no rotation)
                        'goals': [{'position': goal_pos, 'radius': 3.0}],
                        'info': {'geodesic_distance': float(geodesic_dist)},
                        # New route fields
                        'reference_path_node_ids': [list(nid) for nid in route_node_ids],  # Convert tuple to list for JSON
                        'reference_path_positions': route_positions,
                        'start_node_id': list(start_node_id),  # Convert tuple to list for JSON
                        'goal_node_id': list(goal_node_id),  # Convert tuple to list for JSON
                        # Backward-compatible field
                        'reference_path': [start_pos, goal_pos],  # Keep for compatibility
                        'instruction': {'instruction_text': '', 'instruction_tokens': []}
                    }
                    episodes.append(episode)
                    print(f"  ✅ Created episode {episode['episode_id']} for {scene_dir.name} "
                          f"(route length: {len(route_node_ids)} nodes, geodesic: {geodesic_dist:.2f}m)")
        
        except Exception as e:
            print(f"  ⚠️  Error loading navigation graph for {scene_dir.name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    return episodes


# Cache for loaded point clouds and features per scene
_scene_cache = {}


def extract_route_features(scene_dir, route_positions, radius=0.5, max_points=2048):
    """
    Extract features from full_pcd.ply and full_feats.pt along a route.
    
    For each position in route_positions, finds nearby points using radius search,
    then pools their features to create a route feature vector.
    
    Args:
        scene_dir: Path to scene directory (e.g., Path("HOV-SG/data/scene_graphs/hm3dsem/00829-QaLdnwvtxbs"))
        route_positions: List of [x, y, z] positions along the route
        radius: Search radius in meters for finding nearby points
        max_points: Maximum number of points to sample per waypoint
    
    Returns:
        route_features: numpy array of shape [T, 1024] where T = len(route_positions)
    """
    if not HAS_OPEN3D:
        raise ImportError("open3d is required for route feature extraction")
    if not HAS_SCIPY:
        raise ImportError("scipy is required for route feature extraction")
    
    scene_dir = Path(scene_dir)
    scene_id = scene_dir.name
    
    # Load point cloud and features (with caching)
    if scene_id not in _scene_cache:
        pcd_file = scene_dir / "full_pcd.ply"
        feats_file = scene_dir / "full_feats.pt"
        
        if not pcd_file.exists():
            raise FileNotFoundError(f"Point cloud not found: {pcd_file}")
        if not feats_file.exists():
            raise FileNotFoundError(f"Features not found: {feats_file}")
        
        # Load point cloud
        pcd = o3d.io.read_point_cloud(str(pcd_file))
        points = np.asarray(pcd.points)
        
        # Load features
        feats = torch.load(str(feats_file), map_location='cpu')
        if isinstance(feats, torch.Tensor):
            feats = feats.numpy()
        
        # Verify alignment
        if len(points) != feats.shape[0]:
            raise ValueError(
                f"Point cloud and features misaligned: "
                f"{len(points)} points vs {feats.shape[0]} features"
            )
        
        # Build KDTree for fast radius search
        kdtree = cKDTree(points)
        
        # Cache everything
        _scene_cache[scene_id] = {
            'points': points,
            'feats': feats,
            'kdtree': kdtree
        }
        print(f"Loaded point cloud ({len(points)} points) and features ({feats.shape}) for scene {scene_id}")
    else:
        points = _scene_cache[scene_id]['points']
        feats = _scene_cache[scene_id]['feats']
        kdtree = _scene_cache[scene_id]['kdtree']
    
    # Extract features for each route position
    route_features = []
    route_positions = np.array(route_positions)
    
    for waypoint_pos in route_positions:
        # Find nearby points within radius
        neighbor_indices = kdtree.query_ball_point(waypoint_pos, radius)
        
        if len(neighbor_indices) == 0:
            # Fallback: use nearest neighbor
            dist, nearest_idx = kdtree.query(waypoint_pos, k=1)
            neighbor_indices = [nearest_idx]
        
        # Sample up to max_points if too many
        if len(neighbor_indices) > max_points:
            import random
            neighbor_indices = random.sample(neighbor_indices, max_points)
        
        # Pool features: mean pooling of nearby point features
        neighbor_feats = feats[neighbor_indices]  # [N, 1024]
        pooled_feat = np.mean(neighbor_feats, axis=0)  # [1024]
        route_features.append(pooled_feat)
    
    route_features = np.array(route_features)  # [T, 1024]
    return route_features


def route_to_prompt_tokens(route_features, Nq, model_hidden_size, dtype=None):
    """
    Convert route features to prompt tokens.
    
    Args:
        route_features: numpy array of shape [T, 1024] where T = number of waypoints
        Nq: Number of query tokens to generate (target prompt token length)
        model_hidden_size: Model hidden size (De) - should be read from model.config.hidden_size
        dtype: Target dtype (e.g., torch.bfloat16). If None, uses float32.
    
    Returns:
        prompt_tokens: numpy array of shape [1, Nq, De] (batch_size=1 for single route)
    """
    import torch
    import torch.nn as nn
    
    T, feat_dim = route_features.shape  # [T, 1024]
    
    # Step 1: Downsample/pool route_features [T, 1024] to [Nq, 1024]
    if T > Nq:
        # Downsample: use linear interpolation or average pooling
        # Simple approach: evenly sample Nq points
        indices = np.linspace(0, T - 1, Nq, dtype=int)
        downsampled = route_features[indices]  # [Nq, 1024]
    elif T < Nq:
        # Upsample: repeat last feature or interpolate
        # Simple approach: repeat the last feature
        padding = np.tile(route_features[-1:], (Nq - T, 1))  # [Nq-T, 1024]
        downsampled = np.concatenate([route_features, padding], axis=0)  # [Nq, 1024]
    else:
        downsampled = route_features  # [Nq, 1024]
    
    # Step 2: Linear project 1024 -> De (model hidden size)
    # Create a simple linear projection layer
    projection = nn.Linear(feat_dim, model_hidden_size, bias=False)
    
    # Convert to torch and project
    # Use the specified dtype or default to float32
    if dtype is None:
        dtype = torch.float32
    
    downsampled_torch = torch.from_numpy(downsampled).to(dtype=dtype)  # [Nq, 1024]
    
    # Ensure projection layer weights match dtype
    projection = projection.to(dtype=dtype)
    
    prompt_tokens = projection(downsampled_torch)  # [Nq, De]
    
    # Add batch dimension: [1, Nq, De]
    prompt_tokens = prompt_tokens.unsqueeze(0)
    
    # Detach from computation graph before converting to numpy
    # Convert back to float32 for numpy compatibility
    return prompt_tokens.detach().float().numpy()  # Return as numpy for consistency


def generate_with_prompt_tokens(model, processor, messages, prompt_tokens, 
                                max_new_tokens=768, do_sample=True, temperature=0.7,
                                enable_thinking=True):
    """
    Generate text with prompt tokens injected into the model.
    
    CRITICAL: Safely injects prompt_tokens without breaking vision-merge mechanism.
    
    Args:
        model: Qwen2_5_VLForConditionalGeneration model
        processor: AutoProcessor
        messages: List of messages (same format as UnifiedInference.inference)
        prompt_tokens: numpy array of shape [1, Nq, De] - prompt tokens to inject
        max_new_tokens: Maximum number of new tokens to generate
        do_sample: Whether to use sampling
        temperature: Temperature for sampling
        enable_thinking: Whether to enable thinking mode (default: True)
    
    Returns:
        Dictionary with 'thinking' and 'answer' keys, or just 'answer' if thinking disabled
    """
    import torch
    
    # Convert prompt_tokens to torch tensor and match model dtype
    model_dtype = next(model.parameters()).dtype
    if isinstance(prompt_tokens, np.ndarray):
        prompt_tokens = torch.from_numpy(prompt_tokens).to(dtype=model_dtype)
    else:
        prompt_tokens = prompt_tokens.to(dtype=model_dtype)
    prompt_tokens = prompt_tokens.to(model.device)  # [1, Nq, De]
    Nq = prompt_tokens.shape[1]
    
    # Process messages same way as UnifiedInference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # Add thinking tokens if enabled (same as UnifiedInference)
    if enable_thinking:
        print("Thinking enabled.")
        text = f"{text}<think>"
    else:
        print("Thinking disabled (but supported).")
        text = f"{text}<think></think><answer>"
    
    # Process vision inputs
    from qwen_vl_utils import process_vision_info
    image_inputs, video_inputs = process_vision_info(messages)
    
    # Get base inputs from processor
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)
    
    # Get input embeddings from model
    # Qwen2.5-VL uses get_input_embeddings() method
    input_embeddings = model.get_input_embeddings()(inputs.input_ids)  # [batch, seq_len, hidden_size]
    
    # Ensure input_embeddings are in the correct dtype (should already be, but just in case)
    input_embeddings = input_embeddings.to(dtype=model_dtype)
    
    # Get vision embeddings if images are present
    # The processor already handles vision, but we need to check if vision embeddings are merged
    # For Qwen2.5-VL, vision embeddings are merged into the input_ids sequence
    # We need to inject prompt_tokens AFTER vision embeddings but BEFORE text embeddings
    
    # Strategy: Inject prompt_tokens at the beginning of the sequence
    # This is safe because we're prepending before any text tokens
    batch_size = input_embeddings.shape[0]
    seq_len = input_embeddings.shape[1]
    
    # Expand prompt_tokens to match batch size
    prompt_tokens_expanded = prompt_tokens.expand(batch_size, -1, -1)  # [batch, Nq, De]
    
    # Concatenate prompt_tokens with input_embeddings
    # [batch, Nq, De] + [batch, seq_len, De] -> [batch, Nq+seq_len, De]
    combined_embeddings = torch.cat([prompt_tokens_expanded, input_embeddings], dim=1)
    
    # Update attention_mask: add ones for prompt tokens
    original_attention_mask = inputs.attention_mask  # [batch, seq_len]
    prompt_attention_mask = torch.ones(batch_size, Nq, dtype=torch.long, device=model.device)
    combined_attention_mask = torch.cat([prompt_attention_mask, original_attention_mask], dim=1)
    
    # Update position_ids if needed (Qwen2.5-VL may use absolute position embeddings)
    # For now, let the model handle position embeddings automatically
    
    # Create new inputs dict
    new_inputs = {
        'inputs_embeds': combined_embeddings,  # Use embeddings instead of input_ids
        'attention_mask': combined_attention_mask,
    }
    
    # Copy other inputs (like pixel_values for vision)
    if 'pixel_values' in inputs:
        new_inputs['pixel_values'] = inputs.pixel_values
    if 'image_grid_thw' in inputs:
        new_inputs['image_grid_thw'] = inputs.image_grid_thw
    
    # Generate
    print(f"Generating with {Nq} prompt tokens injected...")
    generated_ids = model.generate(
        **new_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature
    )
    
    # Decode the generated tokens
    # When using inputs_embeds, model.generate() returns tokens starting from the input
    # Since prompt_tokens are embeddings (not tokens), they don't appear in generated_ids
    # We only need to trim the text input tokens
    
    input_text_length = inputs.input_ids.shape[1]
    
    # # Debug info
    # print(f"Debug: Generated {len(generated_ids[0])} total tokens")
    # print(f"Debug: Input text length: {input_text_length} tokens")
    # print(f"Debug: Prompt tokens (embeddings): {Nq} (not in token sequence)")
    
    # Trim only the input text tokens (prompt tokens are embeddings, not tokens)
    if len(generated_ids[0]) > input_text_length:
        generated_ids_trimmed = [
            out_ids[input_text_length:] for out_ids in generated_ids
        ]
        # print(f"Debug: Trimmed to {len(generated_ids_trimmed[0])} new tokens")
    else:
        # Model might have already trimmed, use as-is
        generated_ids_trimmed = generated_ids
        print(f"Debug: Using all {len(generated_ids_trimmed[0])} tokens (model already trimmed)")
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    raw_output = output_text[0] if output_text else ""
    
    # Parse thinking and answer (same as UnifiedInference)
    # Note: The tokens are <think> but we parse them
    if enable_thinking:
        if "</think>" in raw_output:
            thinking_text = raw_output.split("</think>")[0].replace("<think>", "").strip()
            answer_text = raw_output.split("</think>")[1].replace("<answer>", "").replace("</answer>", "").strip()
        else:
            thinking_text = raw_output.replace("<think>", "").strip()
            answer_text = ""
    else:
        # Thinking disabled but supported
        thinking_text = ""
        answer_text = raw_output.replace("<answer>", "").replace("</answer>", "").strip()
    
    print(f"Debug: Decoded text length: {len(raw_output)} chars")
    if thinking_text:
        print(f"Debug: Thinking length: {len(thinking_text)} chars")
    if answer_text:
        print(f"Debug: Answer length: {len(answer_text)} chars")
    
    # Return in same format as UnifiedInference
    result = {"answer": answer_text}
    if thinking_text:
        result["thinking"] = thinking_text
    
    return result


def main():
    # Paths - all relative to /fs/nexus-scratch/dtdat/vla
    base_dir = Path(__file__).parent
    hovsg_base_path = base_dir / "HOV-SG" / "data" / "scene_graphs"
    output_file = base_dir / "robobrain_results0108.json"
    
    # Check files exist
    if not hovsg_base_path.exists():
        print(f"Error: HOV-SG base path not found: {hovsg_base_path}")
        sys.exit(1)
    
    # Create episodes directly from scene graphs
    print(f"Creating episodes from HOV-SG scene graphs...")
    print(f"Scene graphs path: {hovsg_base_path}")
    episodes = create_episodes_from_scene_graphs(hovsg_base_path, num_episodes_per_scene=1)
    
    if not episodes:
        print("Error: No episodes could be created from scene graphs")
        print("Make sure you have scene graphs in: HOV-SG/data/scene_graphs/hm3dsem/")
        sys.exit(1)
    
    print(f"\nCreated {len(episodes)} episodes from scene graphs")
    
    # Select first 3 episodes (or all if less than 3)
    selected_episodes = episodes[:3]
    print(f"Selected {len(selected_episodes)} episodes for testing\n")
    
    # Initialize model for prompt token injection
    print("Initializing RoboBrain2.0-7B model...")
    print(f"Using cache directory: {SHARED_CACHE}")
    print("(This may take a few minutes to load the model)")
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "BAAI/RoboBrain2.0-7B",
            torch_dtype="auto",
            device_map="auto"
        )
        processor = AutoProcessor.from_pretrained("BAAI/RoboBrain2.0-7B")
        model_hidden_size = model.config.hidden_size
        print(f"Model loaded successfully!")
        print(f"Model hidden size (De): {model_hidden_size}\n")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    results = []
    
    # Process each episode
    for idx, episode in enumerate(selected_episodes, 1):
        episode_id = episode.get('episode_id', f'unknown_{idx}')
        scene_id = episode.get('scene_id', 'unknown')
        
        print(f"{'='*60}")
        print(f"Episode {idx}/3: ID={episode_id}, Scene={scene_id}")
        print(f"{'='*60}")
        
        # Find and load HOV-SG scene graph
        print(f"\nLooking for HOV-SG scene graph...")
        scene_graph_path = find_hovsg_scene_path(scene_id, hovsg_base_path)
        
        if scene_graph_path is None:
            print(f"  ❌ Could not find HOV-SG scene graph for scene: {scene_id}")
            print(f"  Skipping this episode (requires HOV-SG scene graph)")
            # Skip this episode - we need scene graph data
            result = {
                "episode_id": episode_id,
                "scene_id": scene_id,
                "scene_graph_path": None,
                "images_used": [],
                "num_images": 0,
                "prompt": None,
                "thinking": None,
                "answer": None,
                "parsed_instruction_text": None,
                "ground_truth_instruction": episode.get('instruction', {}).get('instruction_text', None),
                "error": "Scene graph not found"
            }
            results.append(result)
            continue
        
        print(f"  ✅ Found scene graph: {scene_graph_path}")
        
        # Check if episode has route information (from Milestone 1)
        route_positions = episode.get('reference_path_positions', [])
        if not route_positions or len(route_positions) < 2:
            print(f"  ❌ No route information available in episode")
            print(f"  Skipping this episode (requires route from Milestone 1)")
            result = {
                "episode_id": episode_id,
                "scene_id": scene_id,
                "scene_graph_path": str(scene_graph_path),
                "route_length": 0,
                "prompt": None,
                "thinking": None,
                "answer": None,
                "parsed_instruction_text": None,
                "ground_truth_instruction": episode.get('instruction', {}).get('instruction_text', None),
                "error": "No route information in episode"
            }
            results.append(result)
            continue
        
        print(f"  Route length: {len(route_positions)} waypoints")
        print(f"  Geodesic distance: {episode.get('info', {}).get('geodesic_distance', 0):.2f}m")
        
        # Extract route features (Milestone 2)
        try:
            print(f"\nExtracting route features...")
            route_features = extract_route_features(
                scene_dir=scene_graph_path,
                route_positions=route_positions,
                radius=0.5,
                max_points=2048
            )
            print(f"  ✅ Extracted route features: shape {route_features.shape}")
        except Exception as e:
            print(f"  ❌ Error extracting route features: {e}")
            import traceback
            traceback.print_exc()
            result = {
                "episode_id": episode_id,
                "scene_id": scene_id,
                "scene_graph_path": str(scene_graph_path),
                "route_length": len(route_positions),
                "prompt": None,
                "thinking": None,
                "answer": None,
                "parsed_instruction_text": None,
                "ground_truth_instruction": episode.get('instruction', {}).get('instruction_text', None),
                "error": f"Route feature extraction failed: {str(e)}"
            }
            results.append(result)
            continue
        
        # Convert route features to prompt tokens (Milestone 3)
        try:
            Nq = 32  # Number of query tokens
            print(f"\nConverting route features to prompt tokens (Nq={Nq})...")
            model_dtype = next(model.parameters()).dtype
            prompt_tokens = route_to_prompt_tokens(
                route_features=route_features,
                Nq=Nq,
                model_hidden_size=model_hidden_size,
                dtype=model_dtype
            )
            print(f"  ✅ Created prompt tokens: shape {prompt_tokens.shape}")
        except Exception as e:
            print(f"  ❌ Error creating prompt tokens: {e}")
            import traceback
            traceback.print_exc()
            result = {
                "episode_id": episode_id,
                "scene_id": scene_id,
                "scene_graph_path": str(scene_graph_path),
                "route_length": len(route_positions),
                "prompt": None,
                "thinking": None,
                "answer": None,
                "parsed_instruction_text": None,
                "ground_truth_instruction": episode.get('instruction', {}).get('instruction_text', None),
                "error": f"Prompt token creation failed: {str(e)}"
            }
            results.append(result)
            continue
        
        # Generate instruction with prompt tokens (Milestone 3)
        try:
            print(f"\nGenerating instruction with route prompt tokens...")
            
            # Create navigation instruction prompt for indoor navigation
            # The prompt tokens contain route information from the 3D scene graph
            # We need to explicitly tell the model to use this information
            route_length = len(route_positions)
            geodesic_dist = episode.get('info', {}).get('geodesic_distance', 0)
            
            prompt = (
                f"You are navigating inside an indoor building environment. "
                f"Route information has been provided to you through special embeddings. "
                f"The route consists of {route_length} waypoints over a distance of {geodesic_dist:.1f} meters. "
                f"Based on this route information, generate a detailed step-by-step navigation instruction for walking from the start position to the goal position. "
                f"Describe the path through rooms, hallways, and around furniture/obstacles. "
                f"Be specific about directions (turn left, turn right, go straight) and what you'll see along the way. "
                f"Use the route information provided in the embeddings to guide your instruction."
            )
            
            # Include top-down image for visual context along with prompt tokens
            # This gives the model both visual and route feature information
            hovsg_data = load_hovsg_scene_graph(scene_graph_path)
            top_down_image = hovsg_data.get('top_down_image') if hovsg_data else None
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        *([{"type": "image", "image": f"file://{top_down_image}"}] if top_down_image and Path(top_down_image).exists() else []),
                        {"type": "text", "text": prompt},
                    ],
                },
            ]
            
            if top_down_image and Path(top_down_image).exists():
                print(f"  Using top-down image for visual context: {top_down_image}")
            else:
                print(f"  Using text-only generation with route prompt tokens")
            
            # Generate with prompt tokens
            response = generate_with_prompt_tokens(
                model=model,
                processor=processor,
                messages=messages,
                prompt_tokens=prompt_tokens,
                max_new_tokens=768,
                do_sample=True,
                temperature=0.7,
                enable_thinking=True  # Enable thinking mode
            )
            
            thinking = response.get('thinking', '')
            answer = response.get('answer', '')
            parsed_instruction_text = answer.strip() if answer else None
            
            # Get ground truth instruction for comparison
            ground_truth_instruction = episode.get('instruction', {}).get('instruction_text', None)
            
            # Print results
            print(f"\n--- Ground Truth Instruction ---")
            print(ground_truth_instruction if ground_truth_instruction else "(Not available)")
            print(f"\n--- Thinking ---")
            print(thinking if thinking else "(No thinking output)")
            print(f"\n--- Raw Answer ---")
            print(answer)
            print(f"\n--- Parsed Instruction Text ---")
            print(parsed_instruction_text if parsed_instruction_text else "(Failed to parse JSON)")
            print()
            
            # Store results
            result = {
                "episode_id": episode_id,
                "scene_id": scene_id,
                "scene_graph_path": str(scene_graph_path) if scene_graph_path else None,
                "route_length": len(route_positions),
                "geodesic_distance": episode.get('info', {}).get('geodesic_distance', 0),
                "route_features_shape": list(route_features.shape),
                "prompt_tokens_shape": list(prompt_tokens.shape),
                "prompt": prompt,
                "thinking": thinking,
                "answer": answer,
                "parsed_instruction_text": parsed_instruction_text,
                "ground_truth_instruction": ground_truth_instruction
            }
            results.append(result)
            
        except Exception as e:
            print(f"\nError processing episode {episode_id}: {e}")
            import traceback
            traceback.print_exc()
            
            # Get ground truth instruction from R2R data
            ground_truth_instruction = episode.get('instruction', {}).get('instruction_text', None)
            
            result = {
                "episode_id": episode_id,
                "scene_id": scene_id,
                "scene_graph_path": str(scene_graph_path) if scene_graph_path else None,
                "route_length": len(route_positions) if 'route_positions' in locals() else 0,
                "prompt": prompt if 'prompt' in locals() else None,
                "thinking": None,
                "answer": None,
                "parsed_instruction_text": None,
                "ground_truth_instruction": ground_truth_instruction,
                "error": str(e)
            }
            results.append(result)
    
    # Write results to file in R2R format
    print(f"\n{'='*60}")
    print(f"Writing results to: {output_file}")
    
    # Convert results to R2R format
    output_episodes = []
    for idx, (episode, result) in enumerate(zip(selected_episodes, results)):
        # Start with original episode data
        output_episode = episode.copy()
        
        # Replace instruction with RoboBrain-generated instruction
        # Keep original structure: {'instruction_text': ..., 'instruction_tokens': ...}
        generated_instruction_text = result.get('parsed_instruction_text', None)
        
        # Create instruction dict matching R2R format
        output_episode['instruction'] = {
            'instruction_text': generated_instruction_text if generated_instruction_text else '',
            'instruction_tokens': []  # Empty tokens for generated instructions
        }
        
        # Add metadata about generation (optional, for debugging)
        # We'll add it as a separate field to preserve R2R structure
        output_episode['_generation_metadata'] = {
            'thinking': result.get('thinking'),
            'raw_answer': result.get('answer'),
            'route_length': result.get('route_length', 0),
            'geodesic_distance': result.get('geodesic_distance', 0),
            'route_features_shape': result.get('route_features_shape'),
            'prompt_tokens_shape': result.get('prompt_tokens_shape'),
            'scene_graph_path': result.get('scene_graph_path'),
            'ground_truth_instruction': result.get('ground_truth_instruction')
        }
        
        output_episodes.append(output_episode)
    
    # Create output in R2R format (without instruction_vocab)
    output_data = {
        'episodes': output_episodes
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"Results saved successfully in R2R format!")
    print(f"  Episodes: {len(output_episodes)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
