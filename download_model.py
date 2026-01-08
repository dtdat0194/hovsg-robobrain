#!/usr/bin/env python3
"""
Pre-download RoboBrain2.0-7B model to cache.
Run this first before running run_rb_3eps.py
"""
import os
from pathlib import Path

# Set HuggingFace cache to shared location BEFORE importing transformers
SHARED_CACHE = Path("/fs/nexus-scratch/dtdat/hf_cache")
SHARED_CACHE.mkdir(parents=True, exist_ok=True)
(SHARED_CACHE / "hub").mkdir(parents=True, exist_ok=True)

# Set ALL HuggingFace cache environment variables
os.environ["HF_HOME"] = str(SHARED_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(SHARED_CACHE / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(SHARED_CACHE / "hub")
os.environ["HF_DATASETS_CACHE"] = str(SHARED_CACHE / "datasets")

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

# Now import transformers (after setting env vars and patching torch)
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

print("=" * 80)
print("DOWNLOADING ROBOBRAIN2.0-7B MODEL")
print("=" * 80)
print("\nThis may take a while (model is ~14GB)...")
print("Make sure you have:")
print("  - Accepted model terms at: https://huggingface.co/BAAI/RoboBrain2.0-7B")
print("  - Logged in with: HF_HOME=/fs/nexus-scratch/dtdat/hf_cache huggingface-cli login")
print("\nCache location: " + str(SHARED_CACHE))
print("Starting download...\n")

try:
    # Verify environment variables are set
    print(f"Using cache directory: {SHARED_CACHE}")
    print(f"HF_HOME: {os.environ.get('HF_HOME')}")
    print(f"HUGGINGFACE_HUB_CACHE: {os.environ.get('HUGGINGFACE_HUB_CACHE')}")
    print(f"TRANSFORMERS_CACHE: {os.environ.get('TRANSFORMERS_CACHE')}\n")
    
    # Unset any home directory cache vars to prevent fallback
    home_cache = os.path.expanduser("~/.cache/huggingface")
    if "HF_HOME" in os.environ and os.environ["HF_HOME"] != str(SHARED_CACHE):
        del os.environ["HF_HOME"]
    os.environ["HF_HOME"] = str(SHARED_CACHE)
    
    print("Downloading model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "BAAI/RoboBrain2.0-7B",
        torch_dtype="auto",
        device_map="auto",
        cache_dir=str(SHARED_CACHE / "hub"),
        local_files_only=False
    )
    print("✓ Model downloaded")
    
    print("\nDownloading processor...")
    processor = AutoProcessor.from_pretrained(
        "BAAI/RoboBrain2.0-7B",
        cache_dir=str(SHARED_CACHE / "hub"),
        local_files_only=False
    )
    print("✓ Processor downloaded")
    
    print("\n" + "=" * 80)
    print("SUCCESS! Model is now cached.")
    print("You can now run: python3 run_rb_3eps.py")
    print("=" * 80)
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    print("\nTroubleshooting:")
    print("  1. Check internet connection")
    print("  2. Verify you're logged in: huggingface-cli whoami")
    print("  3. Make sure you accepted model terms on HuggingFace website")
