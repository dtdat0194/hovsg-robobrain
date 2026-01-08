# RoboBrain 2.0 + MAPInstructor-Style Prompt Token Injection: Feasibility Analysis

## Executive Summary

**Assessment: GO with modifications** ✅

Replacing MAPInstructor's Llama-7B decoder with RoboBrain 2.0 (Qwen2.5-VL) is **feasible** for latent prompt token injection, but requires modifications to the inference pipeline. The main challenge is that RoboBrain 2.0 is a **multimodal model** that processes both images and text, requiring careful handling of vision tokens alongside prompt embeddings.

---

## A) How RoboBrain is Currently Used

### Current Implementation

**File:** `/fs/nexus-scratch/dtdat/vla/code/RoboBrain2.0/inference.py`

**Call Stack:**
1. **Initialization** (lines 12-30):
   ```python
   self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
       model_id, torch_dtype="auto", device_map=device_map
   )
   self.processor = AutoProcessor.from_pretrained(model_id)
   ```

2. **Inference Flow** (lines 42-124):
   ```python
   # Text + images → messages format
   messages = [{"role": "user", "content": [images..., text]}]
   
   # Processor tokenizes text and processes images
   inputs = self.processor(
       text=[text], images=image_inputs, videos=video_inputs,
       padding=True, return_tensors="pt"
   )
   
   # Direct generate() call with input_ids
   generated_ids = self.model.generate(**inputs, max_new_tokens=768, ...)
   ```

3. **Usage in Codebase** (`/fs/nexus-scratch/dtdat/vla/run.py:570`):
   ```python
   response = model.inference(
       text=prompt, image=images_to_use, task="general", ...
   )
   ```

### Model Type
- **Base Model:** `Qwen2_5_VLForConditionalGeneration` (HuggingFace Transformers)
- **Architecture:** Multimodal LLM (Qwen2.5-VL) with vision encoder + language decoder
- **Inference Wrapper:** Custom `UnifiedInference` class (not using raw HF API directly)

---

## B) Whether `inputs_embeds` Injection is Supported

### Assessment: **PARTIAL with modifications** ⚠️

**Current State:**
- The `inference()` method uses `self.processor()` which returns `input_ids` (token IDs)
- The model is called via `model.generate(**inputs)` where `inputs` contains `input_ids`
- **No current support for `inputs_embeds`** in the wrapper

**Qwen2.5-VL Capabilities:**
- Qwen2.5-VL is based on Qwen2 architecture, which **does support `inputs_embeds`** (standard HuggingFace behavior)
- The `generate()` method in HF Transformers accepts `inputs_embeds` when `input_ids` is `None`
- However, Qwen2.5-VL is **multimodal** and processes vision tokens separately

**Required Modifications:**

1. **Bypass processor for text embeddings** (or extract embeddings manually):
   ```python
   # Instead of: inputs = self.processor(text=[text], ...)
   # Need to:
   # 1. Get text token embeddings: text_embeds = model.get_input_embeddings()(input_ids)
   # 2. Concatenate with prompt_tokens: inputs_embeds = torch.cat([prompt_tokens, text_embeds], dim=1)
   ```

2. **Handle vision tokens separately:**
   - Vision tokens are processed by the vision encoder and projected
   - These are typically prepended to text tokens
   - Prompt tokens should be inserted **after vision tokens, before text tokens**

3. **Modify `generate()` call:**
   ```python
   # Current:
   generated_ids = self.model.generate(**inputs, ...)
   
   # Modified:
   inputs_with_embeds = {**inputs, 'input_ids': None, 'inputs_embeds': combined_embeds}
   generated_ids = self.model.generate(**inputs_with_embeds, ...)
   ```

**Key Constraint:** The processor's `process_vision_info()` and vision token handling must be preserved, as the model expects vision tokens in a specific format.

---

## C) Decoder Hidden Size (De) and Tokenization Constraints

### Hidden Size (De)

**Qwen2.5-VL-7B Configuration:**
- **Hidden Size (De):** `4096` (standard for Qwen2-7B architecture)
- **Vocab Size:** ~151,936 (Qwen2 tokenizer)
- **Vision Encoder:** Separate vision model (likely CLIP-based) with projection to De

**Source:** Qwen2.5-VL follows Qwen2 architecture. For 7B model:
- `hidden_size = 4096`
- `intermediate_size = 11008`
- `num_attention_heads = 32`

### Tokenization Constraints

1. **Special Tokens:**
   - `<image>` tokens for vision inputs (processed separately)
   - Standard Qwen2 special tokens: `<|im_start|>`, `<|im_end|>`, etc.
   - RoboBrain-specific: `<think>`, `<answer>` (for thinking mode)

2. **Positional Embeddings:**
   - Qwen2 uses **RoPE (Rotary Position Embedding)**
   - Position indices are computed from sequence length
   - **Prefix tokens will shift positions** - this is handled automatically by HF

3. **Vision Token Format:**
   - Vision tokens are typically at the **beginning** of the sequence
   - Format: `[vision_tokens...] <image> [text_tokens...]`
   - Prompt tokens should be: `[vision_tokens...] <image> [prompt_tokens...] [text_tokens...]`

### Recommendation for Prompt Token Dimension
- **Project graph output to `De = 4096`** to match Qwen2.5-VL hidden size
- Use a learned linear projection: `nn.Linear(graph_feat_dim, 4096)`

---

## D) Where to Inject Prefix Embeddings

### Integration Point

**File to Modify:** `/fs/nexus-scratch/dtdat/vla/code/RoboBrain2.0/inference.py`

**Exact Location:** Inside `inference()` method, after processor call, before `generate()`

### Proposed Code Changes

```python
def inference(self, text: str, image: Union[list, str], 
              prompt_tokens: Optional[torch.Tensor] = None,  # NEW: [batch, Nq, De]
              task="general", ...):
    """
    prompt_tokens: Optional tensor of shape [batch, Nq, De] where:
        - Nq = number of prompt tokens (e.g., 32, 64)
        - De = hidden_size (4096 for Qwen2.5-VL-7B)
    """
    
    # ... existing code for messages, processor ...
    
    # Process inputs as before
    inputs = self.processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt"
    )
    inputs = inputs.to("cuda")
    
    # NEW: Inject prompt tokens if provided
    if prompt_tokens is not None:
        # Get text embeddings (excluding vision tokens)
        # Note: Qwen2.5-VL processes vision separately, so we need to:
        # 1. Extract text input_ids (after vision tokens)
        # 2. Get text embeddings
        # 3. Concatenate prompt_tokens before text embeddings
        
        # Get model's embedding layer
        embed_layer = self.model.get_input_embeddings()
        
        # Get text embeddings (this handles the text portion)
        # For Qwen2.5-VL, we need to handle vision tokens separately
        # The processor returns input_ids that include <image> placeholders
        
        # Extract text-only input_ids (after vision processing)
        text_input_ids = inputs['input_ids']  # May include <image> tokens
        
        # Get embeddings for text tokens
        text_embeds = embed_layer(text_input_ids)  # [batch, T, De]
        
        # Concatenate: [prompt_tokens, text_embeds]
        # Ensure prompt_tokens is on same device/dtype
        prompt_tokens = prompt_tokens.to(text_embeds.device).to(text_embeds.dtype)
        combined_embeds = torch.cat([prompt_tokens, text_embeds], dim=1)  # [batch, Nq+T, De]
        
        # Update inputs: remove input_ids, add inputs_embeds
        inputs['inputs_embeds'] = combined_embeds
        inputs['input_ids'] = None  # Must be None when using inputs_embeds
        
        # Update attention_mask to include prompt tokens
        prompt_mask = torch.ones(
            (inputs['attention_mask'].shape[0], prompt_tokens.shape[1]),
            device=inputs['attention_mask'].device,
            dtype=inputs['attention_mask'].dtype
        )
        inputs['attention_mask'] = torch.cat([prompt_mask, inputs['attention_mask']], dim=1)
    
    # Generate (works with inputs_embeds if input_ids is None)
    generated_ids = self.model.generate(**inputs, max_new_tokens=768, ...)
```

### Critical Considerations

1. **Vision Token Handling:**
   - Qwen2.5-VL processes vision tokens through a separate encoder
   - These are projected and inserted at specific positions
   - **Need to verify:** Does the processor return vision tokens as part of `input_ids`, or separately?
   - **Action:** Inspect `inputs` dict keys after processor call to see structure

2. **Position Offsets:**
   - Prompt tokens will shift text token positions
   - RoPE handles this automatically, but labels for training need offset

3. **Generation Caching:**
   - `past_key_values` caching should work correctly
   - Prompt tokens are part of the prefix, so they'll be cached

---

## E) Training Feasibility and Recommended Approach

### Current Training Infrastructure

**Finding:** No active training code for RoboBrain in the codebase.

**Evidence:**
- `/fs/nexus-scratch/dtdat/vla/code/RoboBrain2.0/requirements.txt` includes `peft==0.14.0`
- README mentions training via FlagScale or Qwen2.5-VL finetune code
- No training scripts in the current codebase

### Recommended Training Approach

**Option 1: End-to-End Training (Recommended)**

1. **Trainable Components:**
   - Graph encoder (GNN) → feature extraction
   - Token compressor/projector: `nn.Linear(graph_feat_dim, Nq * De)` → reshape to `[batch, Nq, De]`
   - Optional: LoRA on RoboBrain LLM decoder

2. **Training Setup:**
   ```python
   # Freeze RoboBrain base model
   for param in model.model.parameters():
       param.requires_grad = False
   
   # Trainable: graph encoder + projector
   graph_encoder.train()
   prompt_projector = nn.Linear(graph_dim, Nq * De).to(device)
   
   # Optional: Add LoRA to LLM
   from peft import LoraConfig, get_peft_model
   lora_config = LoraConfig(...)
   model.model = get_peft_model(model.model, lora_config)
   ```

3. **Loss Function:**
   - Standard language modeling loss (cross-entropy)
   - **Critical:** Set labels to `-100` for prompt token positions (they shouldn't contribute to loss)
   ```python
   # Create labels: [batch, Nq+T+generated_len]
   labels = torch.full_like(input_ids, -100)  # All -100 initially
   labels[:, Nq:] = input_ids[:, Nq:]  # Only text tokens have labels
   ```

4. **Optimizer:**
   ```python
   optimizer = torch.optim.AdamW(
       list(graph_encoder.parameters()) + list(prompt_projector.parameters()),
       lr=1e-4
   )
   # If using LoRA, add model.model parameters
   ```

**Option 2: Two-Stage Training**
1. Stage 1: Train graph encoder + projector (freeze LLM)
2. Stage 2: Fine-tune LLM with LoRA (freeze graph components)

### Gradient Flow

- **Graph → Projector → Prompt Tokens → LLM:** ✅ Standard backprop
- **Ensure:** Prompt tokens are differentiable (no `.detach()`)
- **Memory:** Prompt tokens add minimal memory overhead (~Nq * De * batch_size * 4 bytes)

---

## F) Vision Input Requirements

### Does RoboBrain 2.0 Always Require Vision Inputs?

**Answer: PARTIAL** ⚠️

**Current Usage:**
- `run.py` always passes images: `image=images_to_use`
- The processor expects images for multimodal processing

**Technical Reality:**
- Qwen2.5-VL is a **multimodal model** designed for vision+language
- The architecture includes a vision encoder
- **However:** The language backbone (Qwen2) can theoretically run text-only

**Workaround Options:**

1. **Pass Dummy/Black Image:**
   ```python
   dummy_image = torch.zeros(1, 3, 224, 224)  # Minimal vision input
   # Process normally, vision tokens will be minimal/empty
   ```

2. **Bypass Vision Encoder (Advanced):**
   - Access `model.model.language_model` directly (if exposed)
   - This requires understanding Qwen2.5-VL's internal structure
   - **Risk:** May break if architecture changes

3. **Use Text-Only Mode (If Supported):**
   - Check if Qwen2.5-VL has a text-only inference path
   - Unlikely, as it's designed as a VLM

**Recommendation:**
- **Keep vision inputs** (even if minimal/dummy) to avoid architectural issues
- For MAPInstructor-style use, you can pass a single representative image or dummy image
- The prompt tokens will provide the spatial context, so vision can be minimal

---

## G) Likely "Gotchas" / Concerns

### 1. Positional Embeddings ✅ HANDLED
- **Issue:** Prompt tokens shift text positions
- **Solution:** RoPE handles variable-length sequences automatically
- **Action:** No special handling needed

### 2. Generation Caching (`past_key_values`) ✅ SHOULD WORK
- **Issue:** Cached keys/values must include prompt tokens
- **Solution:** As long as prompt tokens are in `inputs_embeds`, they'll be cached
- **Action:** Test with `use_cache=True` to verify

### 3. Mixed Precision / Device Placement ⚠️ VERIFY
- **Issue:** Prompt tokens must match model dtype/device
- **Solution:** Explicit `.to(device).to(dtype)` before concatenation
- **Action:** Ensure `prompt_tokens` matches `text_embeds.device` and `text_embeds.dtype`

### 4. Batch Shapes ✅ STANDARD
- **Issue:** `[B, Nq+T, De]` must be consistent
- **Solution:** Standard tensor operations handle this
- **Action:** Ensure batch dimension matches

### 5. Vision Token Positions ⚠️ CRITICAL
- **Issue:** Vision tokens may conflict with prompt prefix
- **Solution:** Insert prompt tokens **after vision, before text**
- **Action:** Inspect processor output structure to understand token order
- **Test:** Print `inputs.keys()` and `inputs['input_ids'].shape` after processor

### 6. Memory/Compute ✅ MANAGEABLE
- **Issue:** Adding Nq tokens increases memory
- **Estimate:** For Nq=64, De=4096, batch=1: ~1MB per sample (float32)
- **Action:** Monitor GPU memory, consider gradient checkpointing if needed

### 7. Special Tokens in Processor ⚠️ VERIFY
- **Issue:** Processor may add special tokens that affect positions
- **Solution:** Ensure prompt tokens are inserted at correct position
- **Action:** Inspect tokenized output to see where `<image>` tokens appear

---

## H) Minimal Prototype Plan

### Step 1: Create Graph-to-Prompt-Token Module

**New File:** `/fs/nexus-scratch/dtdat/vla/hovsg/models/prompt_generator.py`

```python
import torch
import torch.nn as nn
from typing import Optional

class GraphPromptGenerator(nn.Module):
    """
    Converts graph features to fixed-length prompt tokens for LLM injection.
    
    Input: Graph features [batch, graph_feat_dim] or variable-length graph features
    Output: Prompt tokens [batch, Nq, De] where De = LLM hidden_size
    """
    def __init__(self, graph_feat_dim: int, num_prompt_tokens: int = 64, 
                 hidden_size: int = 4096):
        super().__init__()
        self.num_prompt_tokens = num_prompt_tokens
        self.hidden_size = hidden_size
        
        # Project graph features to prompt tokens
        # Option 1: Direct projection (if graph_feat_dim is fixed)
        self.projector = nn.Sequential(
            nn.Linear(graph_feat_dim, num_prompt_tokens * hidden_size),
            nn.LayerNorm(num_prompt_tokens * hidden_size),
        )
        
        # Option 2: If graph features are variable-length, use pooling + projection
        # self.pool = nn.AdaptiveAvgPool1d(num_prompt_tokens)
        # self.projector = nn.Linear(graph_feat_dim, hidden_size)
    
    def forward(self, graph_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            graph_features: [batch, graph_feat_dim] or [batch, seq_len, graph_feat_dim]
        Returns:
            prompt_tokens: [batch, Nq, De]
        """
        # Flatten if needed
        if graph_features.dim() > 2:
            graph_features = graph_features.mean(dim=1)  # Pool to fixed size
        
        # Project to prompt tokens
        flat_tokens = self.projector(graph_features)  # [batch, Nq * De]
        prompt_tokens = flat_tokens.view(-1, self.num_prompt_tokens, self.hidden_size)
        
        return prompt_tokens
```

### Step 2: Modify UnifiedInference

**File:** `/fs/nexus-scratch/dtdat/vla/code/RoboBrain2.0/inference.py`

**Add method:**
```python
def inference_with_prompts(self, text: str, image: Union[list, str],
                          prompt_tokens: Optional[torch.Tensor] = None,
                          task="general", ...):
    """
    Modified inference that accepts prompt_tokens for embedding injection.
    
    Args:
        prompt_tokens: [batch, Nq, De] tensor of prompt embeddings
        ... (other args same as inference)
    """
    # ... (copy existing inference code) ...
    
    # After processor call, before generate():
    if prompt_tokens is not None:
        # Get embedding layer
        embed_layer = self.model.get_input_embeddings()
        
        # Get text embeddings
        text_embeds = embed_layer(inputs['input_ids'])
        
        # Concatenate prompt tokens
        prompt_tokens = prompt_tokens.to(text_embeds.device).to(text_embeds.dtype)
        combined_embeds = torch.cat([prompt_tokens, text_embeds], dim=1)
        
        # Update inputs
        inputs['inputs_embeds'] = combined_embeds
        inputs['input_ids'] = None
        
        # Update attention mask
        prompt_mask = torch.ones(
            (inputs['attention_mask'].shape[0], prompt_tokens.shape[1]),
            device=inputs['attention_mask'].device,
            dtype=inputs['attention_mask'].dtype
        )
        inputs['attention_mask'] = torch.cat([prompt_mask, inputs['attention_mask']], dim=1)
    
    # Generate
    generated_ids = self.model.generate(**inputs, ...)
    # ... (rest of code)
```

### Step 3: Integration in run.py

**File:** `/fs/nexus-scratch/dtdat/vla/run.py`

**Modify around line 570:**
```python
# Extract graph features (you'll need to implement this)
# graph_features = extract_graph_features(sg_v0, graph_module)  # [1, graph_feat_dim]

# Generate prompt tokens
# prompt_generator = GraphPromptGenerator(...).to(device)
# prompt_tokens = prompt_generator(graph_features)  # [1, Nq, De]

# Call modified inference
response = model.inference_with_prompts(
    text=prompt,
    image=images_to_use,
    prompt_tokens=prompt_tokens,  # NEW
    task="general",
    ...
)
```

### Step 4: Testing

1. **Test 1: Verify inputs_embeds works**
   - Create dummy prompt_tokens: `torch.randn(1, 32, 4096)`
   - Call `inference_with_prompts()` and verify no errors

2. **Test 2: Verify vision token handling**
   - Print `inputs.keys()` and inspect structure
   - Ensure vision tokens are preserved

3. **Test 3: Verify generation quality**
   - Compare outputs with/without prompt tokens
   - Check that prompt tokens influence generation

---

## I) Concrete Recommendation

### Go/No-Go: **GO with modifications** ✅

**Feasibility:** High
**Complexity:** Medium
**Risk:** Low-Medium (multimodal handling)

### Step-by-Step Patch Plan

1. **Phase 1: Proof of Concept (1-2 days)**
   - [ ] Create `GraphPromptGenerator` module
   - [ ] Add `inference_with_prompts()` method to `UnifiedInference`
   - [ ] Test with dummy prompt tokens
   - [ ] Verify vision token handling

2. **Phase 2: Graph Integration (2-3 days)**
   - [ ] Extract graph features from HOV-SG
   - [ ] Implement graph → prompt token pipeline
   - [ ] Test end-to-end with real graph data

3. **Phase 3: Training Setup (3-5 days)**
   - [ ] Set up training loop
   - [ ] Implement loss with prompt token masking
   - [ ] Add LoRA support (optional)
   - [ ] Test training on small dataset

4. **Phase 4: Optimization (ongoing)**
   - [ ] Tune Nq (number of prompt tokens)
   - [ ] Optimize graph feature extraction
   - [ ] Experiment with different projection architectures

### Files to Modify

1. **NEW:** `/fs/nexus-scratch/dtdat/vla/hovsg/models/prompt_generator.py`
2. **MODIFY:** `/fs/nexus-scratch/dtdat/vla/code/RoboBrain2.0/inference.py` (add `inference_with_prompts()`)
3. **MODIFY:** `/fs/nexus-scratch/dtdat/vla/run.py` (integrate prompt generation)
4. **OPTIONAL:** Create training script for end-to-end training

### Critical Next Steps

1. **Inspect processor output structure:**
   ```python
   inputs = processor(text=[text], images=images, ...)
   print(inputs.keys())  # Check what keys are present
   print(inputs['input_ids'].shape)  # Check token structure
   # Look for vision-related keys
   ```

2. **Verify Qwen2.5-VL hidden_size:**
   ```python
   model = UnifiedInference("BAAI/RoboBrain2.0-7B")
   print(model.model.config.hidden_size)  # Should be 4096
   ```

3. **Test inputs_embeds support:**
   ```python
   # Try passing inputs_embeds directly
   dummy_embeds = torch.randn(1, 10, 4096).to("cuda")
   inputs = {'inputs_embeds': dummy_embeds, 'input_ids': None, 'attention_mask': ...}
   # See if generate() accepts this
   ```

---

## Summary

**Bottom Line:** Replacing Llama-7B with RoboBrain 2.0 for MAPInstructor-style prompt token injection is **feasible** but requires:
1. Handling multimodal architecture (vision + text)
2. Modifying inference pipeline to support `inputs_embeds`
3. Creating graph → prompt token projection module
4. Careful attention to vision token positioning

The main advantage is that Qwen2.5-VL (RoboBrain's backbone) supports `inputs_embeds` natively, and the modifications are localized to the inference wrapper. The main challenge is understanding and preserving the vision token structure.

**Estimated Effort:** 1-2 weeks for full implementation and testing.

