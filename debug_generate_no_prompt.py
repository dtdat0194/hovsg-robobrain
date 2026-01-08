#!/usr/bin/env python3
"""
Debug script: Generate instruction without prompt tokens (baseline).
"""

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

# Add RoboBrain2.0 code to path
rb_path = Path(__file__).parent / "code" / "RoboBrain2.0"
sys.path.insert(0, str(rb_path))

from inference import UnifiedInference


def main():
    print("=== Testing Generation WITHOUT Prompt Tokens (Baseline) ===\n")
    
    # Initialize model
    print("Loading model...")
    print(f"Using cache directory: {SHARED_CACHE}")
    model = UnifiedInference("BAAI/RoboBrain2.0-7B")
    
    # Simple navigation instruction prompt
    prompt = "Generate a navigation instruction for going from the start position to the goal position."
    
    # No images for this test (text-only generation)
    image = []
    
    print(f"\nPrompt: {prompt}")
    print("\nGenerating...")
    
    result = model.inference(
        text=prompt,
        image=image,
        task="general",
        enable_thinking=False,
        do_sample=True,
        temperature=0.7
    )
    
    print(f"\n{'='*60}")
    print("Generated Instruction:")
    print(f"{'='*60}")
    print(result.get('answer', result))
    print(f"{'='*60}\n")
    
    print("✅ Baseline generation completed!")


if __name__ == "__main__":
    main()

