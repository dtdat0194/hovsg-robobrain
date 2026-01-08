# Route Reconstruction & Per-Route Prompt Token Generation Plan

## A) Current Episode Creation - Exact Locations

### File: `/fs/nexus-scratch/dtdat/vla/run.py`

**Function:** `create_episodes_from_scene_graphs()` (lines 371-458)

**Current Episode Data Structure:**
```python
episode = {
    'episode_id': str,                    # e.g., "00829-QaLdnwvtxbs_1"
    'scene_id': str,                      # e.g., "hm3d/00829-QaLdnwvtxbs"
    'start_position': [x, y, z],          # 3D position from nav graph node
    'start_rotation': [x, y, z, w],       # Quaternion (default [0,0,0,1])
    'goals': [{'position': [x,y,z], 'radius': 3.0}],
    'info': {'geodesic_distance': float}, # Euclidean distance (not geodesic!)
    'reference_path': [[x,y,z], [x,y,z]], # ONLY 2 POINTS: [start_pos, goal_pos]
    'instruction': {'instruction_text': '', 'instruction_tokens': []}
}
```

**Key Issues:**
- Line 416: Extracts positions directly from nav graph nodes (not node IDs)
- Line 428-436: Selects start/goal from node positions (first/last or random)
- Line 448: `reference_path` is just `[start_pos, goal_pos]` - **NOT a route**
- Line 439: `geodesic_distance` is actually Euclidean (not path-based)

**Downstream Usage:**
- Line 276: `construct_sg_v0_with_hovsg()` uses `len(episode.get('reference_path', []))` - only checks length
- No code currently expects route-specific features

---

## B) Route Reconstruction Implementation Plan

### B.1) Load Navigation Graph as NetworkX

**Location:** Modify `create_episodes_from_scene_graphs()` in `run.py`

**Implementation:**
```python
import networkx as nx
from scipy.spatial import cKDTree

def load_nav_graph_as_nx(nav_graph_file):
    """
    Load navigation graph JSON and convert to NetworkX graph.
    
    Args:
        nav_graph_file: Path to global_nav_graph_graph.json
    
    Returns:
        G: NetworkX graph with nodes keyed by tuple(id) and edges with 'dist' weight
        node_id_to_pos: dict mapping node_id tuple -> [x,y,z]
        node_pos_to_id: dict mapping tuple(pos) -> node_id (for reverse lookup)
    """
    with open(nav_graph_file, 'r') as f:
        nav_data = json.load(f)
    
    G = nx.Graph()
    node_id_to_pos = {}
    node_pos_to_id = {}
    
    # Add nodes
    for node in nav_data['nodes']:
        node_id = tuple(node['id'])  # [grid_x, grid_y, floor_id] -> tuple
        pos = node['pos']  # [x, y, z]
        G.add_node(node_id, pos=pos, floor_id=node.get('floor_id', 0))
        node_id_to_pos[node_id] = pos
        node_pos_to_id[tuple(pos)] = node_id
    
    # Add edges with distance weights
    for edge in nav_data.get('links', []):  # Check if it's 'links' or 'edges'
        source_id = tuple(edge['source'])
        target_id = tuple(edge['target'])
        dist = edge.get('dist', None)
        
        # If 'dist' missing, compute Euclidean distance
        if dist is None:
            pos1 = node_id_to_pos[source_id]
            pos2 = node_id_to_pos[target_id]
            dist = np.sqrt(sum((a - b) ** 2 for a, b in zip(pos1, pos2)))
        
        G.add_edge(source_id, target_id, weight=dist, dist=dist)
    
    return G, node_id_to_pos, node_pos_to_id
```

**Edge Attribute Verification:**
- ✅ Confirmed: Edges have `'dist'` attribute (from JSON inspection)
- Edge format: `{"source": [grid_x, grid_y, floor_id], "target": [...], "dist": float}`
- JSON key might be `'links'` or `'edges'` - need to verify

### B.2) Find Closest Node to Position

**Implementation:**
```python
def find_closest_node(pos, nav_graph, node_id_to_pos, kdtree=None):
    """
    Find closest navigation graph node to a 3D position.
    
    Args:
        pos: [x, y, z] position
        nav_graph: NetworkX graph
        node_id_to_pos: dict mapping node_id -> pos
        kdtree: Optional pre-built KDTree for performance
    
    Returns:
        closest_node_id: tuple (grid_x, grid_y, floor_id)
        distance: float
    """
    if kdtree is None:
        # Build KDTree from all node positions
        positions = np.array([node_id_to_pos[nid] for nid in nav_graph.nodes()])
        kdtree = cKDTree(positions)
    
    # Query: use (x, z) for 2D navigation (y is typically constant floor height)
    # OR use (x, y, z) for 3D - depends on scene structure
    pos_2d = np.array([pos[0], pos[2]])  # x, z (assuming y is floor height)
    positions_2d = np.array([[node_id_to_pos[nid][0], node_id_to_pos[nid][2]] 
                             for nid in nav_graph.nodes()])
    kdtree_2d = cKDTree(positions_2d)
    
    dist, idx = kdtree_2d.query(pos_2d, k=1)
    node_ids = list(nav_graph.nodes())
    closest_node_id = node_ids[idx]
    
    return closest_node_id, dist
```

**Distance Choice Justification:**
- **Use (x, z) for 2D navigation**: Y (height) is typically constant per floor
- **Exception**: If multi-floor navigation, use full 3D
- **Performance**: KDTree for O(log n) lookup vs O(n) brute force

### B.3) Compute Shortest Path

**Implementation:**
```python
def compute_route(nav_graph, start_node_id, goal_node_id):
    """
    Compute shortest path route through navigation graph.
    
    Args:
        nav_graph: NetworkX graph
        start_node_id: tuple (grid_x, grid_y, floor_id)
        goal_node_id: tuple (grid_x, grid_y, floor_id)
    
    Returns:
        route_node_ids: list[tuple] - sequence of node IDs
        route_positions: list[[x,y,z]] - sequence of 3D positions
        route_length: float - total path distance
    """
    try:
        # Compute shortest path using 'dist' as weight
        route_node_ids = nx.shortest_path(
            nav_graph, 
            start_node_id, 
            goal_node_id, 
            weight='dist'
        )
        
        # Extract positions
        route_positions = [nav_graph.nodes[nid]['pos'] for nid in route_node_ids]
        
        # Compute total path length
        route_length = 0.0
        for i in range(len(route_node_ids) - 1):
            edge_data = nav_graph[route_node_ids[i]][route_node_ids[i+1]]
            route_length += edge_data.get('dist', 0.0)
        
        return route_node_ids, route_positions, route_length
    
    except nx.NetworkXNoPath:
        # Fallback: straight line or kNN connection
        print(f"  ⚠️  No path found between nodes, using straight line")
        start_pos = nav_graph.nodes[start_node_id]['pos']
        goal_pos = nav_graph.nodes[goal_node_id]['pos']
        return [start_node_id, goal_node_id], [start_pos, goal_pos], \
               np.sqrt(sum((a - b) ** 2 for a, b in zip(start_pos, goal_pos)))
    
    except KeyError as e:
        # Node not in graph
        print(f"  ⚠️  Node not found in graph: {e}")
        raise
```

**Error Handling:**
- **Disconnected graph**: Use straight-line fallback
- **Missing nodes**: Raise KeyError (shouldn't happen if `find_closest_node` works)
- **Long routes**: Consider truncation or downsampling (see E.3)

### B.4) Update Episode Structure

**Modified Episode:**
```python
episode = {
    # ... existing fields ...
    'start_position': [x, y, z],
    'start_node_id': (grid_x, grid_y, floor_id),      # NEW
    'goal_position': [x, y, z],
    'goal_node_id': (grid_x, grid_y, floor_id),       # NEW
    
    # Route information
    'reference_path': [start_pos, goal_pos],          # KEEP for backward compat
    'reference_path_node_ids': [node_id1, node_id2, ...],  # NEW: dense route
    'reference_path_positions': [[x,y,z], ...],       # NEW: dense route positions
    'reference_path_grid_ids': [[gx,gy,f], ...],     # NEW: grid coordinates
    'reference_path_length': float,                   # NEW: actual geodesic distance
    'reference_path_num_nodes': int,                  # NEW: route length
}
```

**Backward Compatibility:**
- Keep `reference_path` as `[start_pos, goal_pos]` for code expecting length=2
- Add new fields for route-specific features
- Update `construct_sg_v0_with_hovsg()` to use `reference_path_length` instead of computing from `reference_path`

---

## C) Route-Conditioned Feature Extraction Interface

### C.1) Feature File Structure

**Files:**
- `full_feats.pt`: Shape `[N_points, D_feat]` where N_points = number of points in full point cloud
- `mask_feats.pt`: Shape `[N_masks, D_feat]` where N_masks = number of object masks
- `full_pcd.ply`: Point cloud with same N_points as full_feats.pt

**Feature Dimension:**
- CLIP ViT-H-14: `D_feat = 1024` (from `CLIP_DIM["ViT-H-14"]`)
- CLIP ViT-L-14: `D_feat = 768`

**Loading Code Found:**
- `HOV-SG/hovsg/graph/graph.py:1274-1317`: `load_full_pcd_feats()` method
- `HOV-SG/hovsg/utils/eval_utils.py:125-160`: `load_feature_map()` function

### C.2) Route Feature Extraction Options

**Option 1: Sample Features from full_feats.pt at Route Positions** (Recommended)

```python
def extract_route_features_from_pcd(route_positions, scene_graph_path, 
                                    radius=0.5, max_points_per_step=100):
    """
    Extract features along route by sampling from full point cloud.
    
    Args:
        route_positions: list[[x,y,z]] - route waypoints
        scene_graph_path: Path to scene graph directory
        radius: Search radius around each route point (meters)
        max_points_per_step: Max points to sample per route step
    
    Returns:
        route_features: np.array [T, D_feat] where T = len(route_positions)
    """
    # Load point cloud and features
    import open3d as o3d
    pcd_path = scene_graph_path / "full_pcd.ply"
    feats_path = scene_graph_path / "full_feats.pt"
    
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    points = np.asarray(pcd.points)  # [N, 3]
    features = torch.load(str(feats_path)).numpy()  # [N, D_feat]
    
    # Build KDTree for fast nearest neighbor search
    from scipy.spatial import cKDTree
    kdtree = cKDTree(points)
    
    route_features = []
    for route_pos in route_positions:
        # Find points within radius
        indices = kdtree.query_ball_point(route_pos, radius)
        
        if len(indices) == 0:
            # Fallback: use nearest point
            dist, idx = kdtree.query(route_pos, k=1)
            indices = [idx]
        
        # Sample or average features
        if len(indices) > max_points_per_step:
            indices = np.random.choice(indices, max_points_per_step, replace=False)
        
        # Average features (or use max pooling, attention, etc.)
        step_features = features[indices].mean(axis=0)  # [D_feat]
        route_features.append(step_features)
    
    return np.array(route_features)  # [T, D_feat]
```

**Option 2: Use Room/Object Embeddings**

```python
def extract_route_features_from_graph(route_positions, scene_graph_path, hovsg_data):
    """
    Extract features by assigning route points to rooms and pooling object features.
    
    Args:
        route_positions: list[[x,y,z]]
        scene_graph_path: Path to scene graph
        hovsg_data: Loaded HOV-SG data (rooms, objects)
    
    Returns:
        route_features: [T, D_feat] - room/object pooled features
    """
    # For each route position, find which room it's in
    # Then pool features from objects in that room
    # This requires room geometry (from room.ply files)
    # More complex but potentially more semantic
    pass
```

**Recommendation:** Use **Option 1** initially (simpler, direct mapping from positions to features).

### C.3) Feature Compression to Prompt Tokens

**Interface:**
```python
def route_to_prompt_tokens(route_features, num_prompt_tokens=64, hidden_size=4096):
    """
    Compress route features to fixed-length prompt tokens.
    
    Args:
        route_features: [T, D_feat] where T = variable route length, D_feat = 1024
        num_prompt_tokens: Nq - desired number of prompt tokens
        hidden_size: De - LLM hidden size (4096 for Qwen2.5-VL-7B)
    
    Returns:
        prompt_tokens: [Nq, De] - fixed-length prompt embeddings
    """
    # Option A: Learnable compression (requires training)
    # - GNN over route graph
    # - Transformer encoder
    # - Learned projection
    
    # Option B: Simple pooling (for initial testing)
    T, D_feat = route_features.shape
    
    if T <= num_prompt_tokens:
        # Pad with zeros or repeat
        padding = np.zeros((num_prompt_tokens - T, D_feat))
        route_features_padded = np.vstack([route_features, padding])
    else:
        # Downsample: uniform sampling or learned attention
        indices = np.linspace(0, T-1, num_prompt_tokens, dtype=int)
        route_features_padded = route_features[indices]
    
    # Project to hidden_size
    projector = nn.Linear(D_feat, hidden_size)  # [Nq, D_feat] -> [Nq, De]
    prompt_tokens = projector(torch.from_numpy(route_features_padded).float())
    
    return prompt_tokens  # [Nq, De]
```

**Output Shapes:**
- `node_feats`: `[T, D_graph]` where `T` = route length (variable), `D_graph = 1024` (CLIP dim)
- `prompt_tokens`: `[Nq, De]` where `Nq = 64` (fixed), `De = 4096` (LLM hidden size)

---

## D) Updated End-to-End Pipeline

### Pipeline Flow:

```
1. Episode Creation (run.py:create_episodes_from_scene_graphs)
   ├─ Load nav_graph JSON
   ├─ Convert to NetworkX graph
   ├─ Extract start/goal positions from nodes
   └─ For each episode:
       ├─ find_closest_node(start_pos) -> start_node_id
       ├─ find_closest_node(goal_pos) -> goal_node_id
       ├─ compute_route(start_node_id, goal_node_id) -> route_node_ids, route_positions
       └─ Store in episode: reference_path_node_ids, reference_path_positions

2. Route Feature Extraction (NEW function)
   ├─ Load full_pcd.ply + full_feats.pt
   ├─ For each position in route_positions:
   │   ├─ Find nearby points in point cloud (KDTree)
   │   └─ Average features -> route_features[T, 1024]
   └─ Return route_features

3. Prompt Token Generation (NEW module)
   ├─ route_features[T, 1024] (variable length)
   ├─ GNN/Transformer compression -> [Nq, 1024]
   ├─ Projection: Linear(1024, 4096) -> [Nq, 4096]
   └─ Return prompt_tokens[Nq, 4096]

4. LLM Inference (Modified run.py + RoboBrain inference)
   ├─ Load RoboBrain model
   ├─ Extract text prompt (existing)
   ├─ Inject prompt_tokens into decoder (NEW: inputs_embeds)
   └─ Generate instruction

5. Training (Future)
   ├─ Freeze RoboBrain LLM
   ├─ Train: route feature extractor + prompt token generator
   ├─ Optional: LoRA on LLM
   └─ Loss: language modeling (mask prompt tokens in labels)
```

### Code Hooks:

**Hook 1:** `run.py:create_episodes_from_scene_graphs()` - Add route computation
**Hook 2:** `run.py:main()` - Add route feature extraction before inference
**Hook 3:** `code/RoboBrain2.0/inference.py` - Add `inference_with_prompts()` method
**Hook 4:** `run.py:main()` - Call `inference_with_prompts()` with prompt_tokens

---

## E) Updated High-Risk Concerns Checklist

### E.1) Route-Specific Prompt Tokens ✅

**Concern:** Ensure prompt tokens are generated per-route, not globally.

**Solution:**
- Route features extracted from `route_positions` (not entire scene)
- Each episode has unique `reference_path_positions`
- Prompt tokens computed from route-specific features

**Verification:**
- Add logging: `print(f"Route length: {len(route_positions)}, Prompt tokens: {prompt_tokens.shape}")`
- Verify different routes produce different prompt tokens

### E.2) Variable-Length Route Handling ⚠️

**Concern:** Routes have variable length T, but prompt tokens must be fixed Nq.

**Solution:**
- **Padding**: If T < Nq, pad with zeros or learned padding token
- **Downsampling**: If T > Nq, use uniform sampling or learned attention
- **Truncation**: Cap route length at max_T (e.g., 200 nodes)

**Implementation:**
```python
MAX_ROUTE_LENGTH = 200  # Cap route length
if len(route_positions) > MAX_ROUTE_LENGTH:
    # Downsample uniformly
    indices = np.linspace(0, len(route_positions)-1, MAX_ROUTE_LENGTH, dtype=int)
    route_positions = [route_positions[i] for i in indices]
```

**Memory Impact:**
- Route features: `[T, 1024]` where T ≤ 200 → ~800KB per route (float32)
- Prompt tokens: `[64, 4096]` → ~1MB per route
- **Acceptable** for batch_size=1, but consider batching carefully

### E.3) Memory/Compute Implications ⚠️

**Concern:** Long routes + feature extraction + GNN may be expensive.

**Mitigation:**
- **Lazy loading**: Load `full_feats.pt` only when needed (5.6GB!)
- **Caching**: Cache route features per episode_id
- **Batch processing**: Process multiple routes in batch if possible
- **Gradient checkpointing**: For training, use checkpointing to save memory

**Estimates:**
- Loading `full_feats.pt`: ~5.6GB RAM
- Route feature extraction: O(T * radius_search) - acceptable for T < 200
- Prompt token generation: O(Nq * De) - negligible

### E.4) Caching & Batching ⚠️

**Concern:** Variable route lengths make batching difficult.

**Solution:**
- **Padding**: Pad all routes to max length in batch
- **Attention masks**: Mask padded positions
- **Per-episode caching**: Cache route features to avoid recomputation

**Implementation:**
```python
def batch_route_features(route_features_list, max_length=None):
    """Pad routes to same length for batching."""
    if max_length is None:
        max_length = max(len(rf) for rf in route_features_list)
    
    batch_features = []
    attention_masks = []
    
    for rf in route_features_list:
        T = len(rf)
        if T < max_length:
            padding = np.zeros((max_length - T, rf.shape[1]))
            rf_padded = np.vstack([rf, padding])
            mask = np.concatenate([np.ones(T), np.zeros(max_length - T)])
        else:
            rf_padded = rf[:max_length]
            mask = np.ones(max_length)
        
        batch_features.append(rf_padded)
        attention_masks.append(mask)
    
    return np.array(batch_features), np.array(attention_masks)
```

---

## F) Implementation Order (PR-Style Patch Plan)

### Phase 1: Route Computation (Core Functionality)

**Files to Modify:**
1. `/fs/nexus-scratch/dtdat/vla/run.py`
   - Add `load_nav_graph_as_nx()` function
   - Add `find_closest_node()` function
   - Add `compute_route()` function
   - Modify `create_episodes_from_scene_graphs()` to compute routes
   - Update episode structure

**Testing:**
- Unit test: Load nav graph, find closest nodes, compute route
- Verify route length > 2 for most episodes

### Phase 2: Route Feature Extraction

**Files to Create/Modify:**
2. `/fs/nexus-scratch/dtdat/vla/hovsg/models/route_feature_extractor.py` (NEW)
   - `extract_route_features_from_pcd()` function
   - Handle loading `full_feats.pt` and `full_pcd.ply`

3. `/fs/nexus-scratch/dtdat/vla/run.py`
   - Add route feature extraction in `main()`
   - Cache features per episode

**Testing:**
- Test feature extraction on single route
- Verify feature shape: `[T, 1024]`

### Phase 3: Prompt Token Generation

**Files to Create/Modify:**
4. `/fs/nexus-scratch/dtdat/vla/hovsg/models/prompt_generator.py` (NEW)
   - `route_to_prompt_tokens()` function
   - Simple pooling/projection initially

5. `/fs/nexus-scratch/dtdat/vla/run.py`
   - Integrate prompt token generation

**Testing:**
- Test with variable route lengths
- Verify output shape: `[64, 4096]`

### Phase 4: LLM Integration

**Files to Modify:**
6. `/fs/nexus-scratch/dtdat/vla/code/RoboBrain2.0/inference.py`
   - Add `inference_with_prompts()` method

7. `/fs/nexus-scratch/dtdat/vla/run.py`
   - Call `inference_with_prompts()` with prompt_tokens

**Testing:**
- End-to-end: route → features → tokens → instruction
- Compare with/without prompt tokens

---

## G) Edge Cases & Fallbacks

1. **No path found**: Use straight-line fallback (already handled)
2. **Route too long**: Truncate to MAX_ROUTE_LENGTH
3. **Route too short**: Pad with zeros or repeat last feature
4. **No features near route point**: Use nearest point feature
5. **full_feats.pt missing**: Fall back to room/object metadata (weaker)
6. **Disconnected nav graph**: Use straight-line, log warning
7. **KDTree build failure**: Fall back to brute-force nearest neighbor

---

## H) Minimal Test Script

**File:** `/fs/nexus-scratch/dtdat/vla/test_route_computation.py`

```python
#!/usr/bin/env python3
"""Test script for route computation."""
import json
import networkx as nx
import numpy as np
from pathlib import Path

def test_route_computation():
    # Load nav graph
    nav_graph_file = Path("HOV-SG/data/scene_graphs/hm3dsem/00829-QaLdnwvtxbs/graph/nav_graph/global_nav_graph_graph.json")
    
    with open(nav_graph_file, 'r') as f:
        nav_data = json.load(f)
    
    # Convert to NetworkX
    G = nx.Graph()
    node_id_to_pos = {}
    
    for node in nav_data['nodes']:
        node_id = tuple(node['id'])
        pos = node['pos']
        G.add_node(node_id, pos=pos)
        node_id_to_pos[node_id] = pos
    
    # Add edges
    for edge in nav_data.get('links', nav_data.get('edges', [])):
        source_id = tuple(edge['source'])
        target_id = tuple(edge['target'])
        dist = edge.get('dist', np.linalg.norm(
            np.array(node_id_to_pos[source_id]) - np.array(node_id_to_pos[target_id])
        ))
        G.add_edge(source_id, target_id, weight=dist)
    
    print(f"Graph: {len(G.nodes())} nodes, {len(G.edges())} edges")
    
    # Pick random start/goal
    node_ids = list(G.nodes())
    start_node = node_ids[0]
    goal_node = node_ids[-1]
    
    print(f"Start node: {start_node} -> pos: {G.nodes[start_node]['pos']}")
    print(f"Goal node: {goal_node} -> pos: {G.nodes[goal_node]['pos']}")
    
    # Compute shortest path
    try:
        route_node_ids = nx.shortest_path(G, start_node, goal_node, weight='weight')
        route_positions = [G.nodes[nid]['pos'] for nid in route_node_ids]
        
        print(f"\nRoute computed:")
        print(f"  Length: {len(route_node_ids)} nodes")
        print(f"  First position: {route_positions[0]}")
        print(f"  Last position: {route_positions[-1]}")
        print(f"  Total distance: {sum(G[route_node_ids[i]][route_node_ids[i+1]]['weight'] 
                                      for i in range(len(route_node_ids)-1)):.2f} meters")
    except nx.NetworkXNoPath:
        print("No path found between nodes")
    
if __name__ == "__main__":
    test_route_computation()
```

---

## Summary

**Key Changes:**
1. ✅ Route computation added to episode creation
2. ✅ Route features extracted from `full_feats.pt` at route positions
3. ✅ Prompt tokens generated per-route (not global)
4. ✅ Variable-length routes handled with padding/downsampling
5. ✅ Backward compatibility maintained (keep `reference_path` as 2 points)

**Next Steps:**
1. Implement Phase 1 (route computation) and test
2. Implement Phase 2 (feature extraction) and test
3. Implement Phase 3 (prompt tokens) and test
4. Integrate with RoboBrain (Phase 4)

**Risk Level:** Medium
- Route computation: Low risk (standard graph algorithms)
- Feature extraction: Medium risk (large files, memory)
- Prompt tokens: Low risk (straightforward projection)
- LLM integration: Medium risk (multimodal handling)

