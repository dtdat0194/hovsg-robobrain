#!/usr/bin/env python3
"""
Debug script: Generate instruction with dummy prompt tokens (random).
"""

import sys
import os
import numpy as np
import torch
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
from run import generate_with_prompt_tokens
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


def main():
    print("=== Testing Generation WITH Dummy Prompt Tokens ===\n")
    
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
    
    # Create dummy prompt tokens: [1, Nq, De]
    Nq = 32  # Number of query tokens
    dummy_prompt_tokens = np.random.randn(1, Nq, model_hidden_size).astype(np.float32)
    print(f"Created dummy prompt tokens: shape {dummy_prompt_tokens.shape}")
    
    # Simple navigation instruction prompt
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
    print(f"Prompt tokens shape: {dummy_prompt_tokens.shape}")
    print("\nGenerating with prompt tokens...")
    
    try:
        output_text = generate_with_prompt_tokens(
            model=model,
            processor=processor,
            messages=messages,
            prompt_tokens=dummy_prompt_tokens,
            max_new_tokens=768,
            do_sample=True,
            temperature=0.7
        )
        
        print(f"\n{'='*60}")
        print("Generated Instruction (with dummy prompt tokens):")
        print(f"{'='*60}")
        print(output_text)
        print(f"{'='*60}\n")
        
        print("✅ Generation with prompt tokens completed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

