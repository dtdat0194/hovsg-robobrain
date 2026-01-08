#!/usr/bin/env python3
"""
Debug script: Generate instruction with real route features converted to prompt tokens.
"""

import sys
import os
import numpy as np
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

# Add RoboBrain2.0 code to path
rb_path = Path(__file__).parent / "code" / "RoboBrain2.0"
sys.path.insert(0, str(rb_path))

sys.path.insert(0, str(Path(__file__).parent))
from run import (
    create_episodes_from_scene_graphs,
    extract_route_features,
    route_to_prompt_tokens,
    generate_with_prompt_tokens
)
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


def main():
    print("=== Testing Generation WITH Real Route Prompt Tokens ===\n")
    
    # Paths
    base_dir = Path(__file__).parent
    hovsg_base_path = base_dir / "HOV-SG" / "data" / "scene_graphs"
    
    # Create episodes
    print("Creating episodes from scene graphs...")
    episodes = create_episodes_from_scene_graphs(hovsg_base_path, num_episodes_per_scene=1)
    
    if not episodes:
        print("❌ No episodes found. Make sure scene graphs exist.")
        return
    
    episode = episodes[0]
    print(f"Using episode: {episode['episode_id']}")
    print(f"Route length: {len(episode['reference_path_positions'])} waypoints\n")
    
    # Get scene directory
    scene_name = episode['scene_id'].split('/')[-1]
    scene_dir = hovsg_base_path / "hm3dsem" / scene_name
    
    # Extract route features
    print("Extracting route features...")
    route_features = extract_route_features(
        scene_dir=scene_dir,
        route_positions=episode['reference_path_positions'],
        radius=0.5,
        max_points=2048
    )
    print(f"Route features shape: {route_features.shape}\n")
    
    # Initialize model
    print("Loading model...")
    print(f"Using cache directory: {SHARED_CACHE}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "BAAI/RoboBrain2.0-7B",
        torch_dtype="auto",
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("BAAI/RoboBrain2.0-7B")
    
    # Get model hidden size
    model_hidden_size = model.config.hidden_size
    print(f"Model hidden size (De): {model_hidden_size}")
    
    # Convert route features to prompt tokens
    Nq = 32  # Number of query tokens
    print(f"\nConverting route features to prompt tokens (Nq={Nq})...")
    
    # Get model dtype (usually bfloat16 for Qwen2.5-VL)
    model_dtype = next(model.parameters()).dtype
    print(f"Model dtype: {model_dtype}")
    
    prompt_tokens = route_to_prompt_tokens(
        route_features=route_features,
        Nq=Nq,
        model_hidden_size=model_hidden_size,
        dtype=model_dtype
    )
    print(f"Prompt tokens shape: {prompt_tokens.shape}")
    print(f"Expected: [1, {Nq}, {model_hidden_size}]")
    
    # Create navigation instruction prompt
    prompt = "Generate a navigation instruction for going from the start position to the goal position."
    
    # No images for this test (text-only generation)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
            ],
        },
    ]
    
    print(f"\nPrompt: {prompt}")
    print("\nGenerating with route prompt tokens...")
    
    try:
        output_text = generate_with_prompt_tokens(
            model=model,
            processor=processor,
            messages=messages,
            prompt_tokens=prompt_tokens,
            max_new_tokens=768,
            do_sample=True,
            temperature=0.7
        )
        
        print(f"\n{'='*60}")
        print("Generated Instruction (with route prompt tokens):")
        print(f"{'='*60}")
        print(output_text)
        print(f"{'='*60}\n")
        
        print("✅ Generation with route prompt tokens completed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

