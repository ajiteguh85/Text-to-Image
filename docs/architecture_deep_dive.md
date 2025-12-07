# Architecture Deep Dive: Text-to-Image Generation

A comprehensive technical explanation of how modern text-to-image AI systems work.

---

## Table of Contents

1. [Overview](#overview)
2. [CLIP Text Encoder](#clip-text-encoder)
3. [VAE (Variational Autoencoder)](#vae-variational-autoencoder)
4. [U-Net Architecture](#u-net-architecture)
5. [The Diffusion Process](#the-diffusion-process)
6. [Schedulers](#schedulers)
7. [Classifier-Free Guidance](#classifier-free-guidance)
8. [Stable Diffusion XL Specifics](#stable-diffusion-xl-specifics)

---

## Overview

Modern text-to-image systems like Stable Diffusion use a technique called **Latent Diffusion Models (LDM)**. The key insight is to perform the diffusion process in a compressed latent space rather than pixel space.

### High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                    STABLE DIFFUSION ARCHITECTURE                              │
└──────────────────────────────────────────────────────────────────────────────┘

       ┌─────────────┐
       │   PROMPT    │
       │  "A cat"    │
       └──────┬──────┘
              │
              ▼
       ┌─────────────┐
       │    CLIP     │ ───────────────────────────────────────┐
       │   Encoder   │                                        │
       └──────┬──────┘                                        │
              │                                               │
              │ Text Embeddings                               │
              │ (77 × 768)                                    │
              │                                               │
              ▼                                               ▼
       ┌─────────────────────────────────────────────────────────┐
       │                                                         │
       │                    U-NET                                │
       │         (Conditioned on Text Embeddings)                │
       │                                                         │
       │   ┌───────────┐    ┌───────────┐    ┌───────────┐      │
       │   │  Encoder  │───▶│  Middle   │───▶│  Decoder  │      │
       │   │  Blocks   │    │  Block    │    │  Blocks   │      │
       │   └───────────┘    └───────────┘    └───────────┘      │
       │         │               │                │              │
       │         └───────────────┼────────────────┘              │
       │                    Skip Connections                     │
       │                                                         │
       └────────────────────────┬────────────────────────────────┘
                                │
                                │ Denoised Latents (64 × 64 × 4)
                                │
                                ▼
                         ┌─────────────┐
                         │     VAE     │
                         │   Decoder   │
                         └──────┬──────┘
                                │
                                │ Final Image (512 × 512 × 3)
                                │
                                ▼
                         ┌─────────────┐
                         │   OUTPUT    │
                         │   IMAGE     │
                         └─────────────┘
```

---

## CLIP Text Encoder

### What is CLIP?

**CLIP (Contrastive Language-Image Pre-training)** is a neural network trained by OpenAI on 400 million image-text pairs from the internet.

### Architecture

```
Input Text: "A fluffy cat sleeping"
                │
                ▼
        ┌───────────────┐
        │   Tokenizer   │  Splits text into tokens
        └───────┬───────┘
                │
                │ Token IDs: [49406, 320, 11586, 2368, 6250, 49407]
                │
                ▼
        ┌───────────────┐
        │   Embedding   │  Converts tokens to vectors
        │     Layer     │
        └───────┬───────┘
                │
                │ Token Embeddings: (6, 768)
                │
                ▼
        ┌───────────────┐
        │  Transformer  │  12 transformer blocks
        │    Blocks     │  with self-attention
        └───────┬───────┘
                │
                │ Contextualized Embeddings: (77, 768)
                │
                ▼
        Output: Text Embeddings
```

### Key Specifications (CLIP ViT-L/14)

| Parameter | Value |
|-----------|-------|
| Embedding Dimension | 768 |
| Max Sequence Length | 77 tokens |
| Transformer Layers | 12 |
| Attention Heads | 12 |
| Total Parameters | ~123M |

### Why CLIP Works

CLIP was trained with a **contrastive objective**:
- Given a batch of image-text pairs
- Learn to match correct pairs and distinguish incorrect pairs
- Results in a shared embedding space for images and text

This means "similar" concepts have similar embeddings:
```
Embedding("dog") ≈ Embedding("puppy") ≈ Embedding("canine")
Embedding("dog") ≉ Embedding("airplane")
```

---

## VAE (Variational Autoencoder)

### Purpose

The VAE compresses images to a smaller latent space, making diffusion computationally feasible.

### Architecture

```
┌───────────────────────────────────────────────────────────────┐
│                    VAE ARCHITECTURE                            │
└───────────────────────────────────────────────────────────────┘

         ENCODER                              DECODER
    ┌────────────────┐                   ┌────────────────┐
    │                │                   │                │
    │  Conv Blocks   │                   │ ConvT Blocks   │
    │  (Downsampling)│                   │ (Upsampling)   │
    │                │                   │                │
    │  512→256→128   │                   │  4→128→256→512 │
    │  →64 spatial   │                   │  spatial       │
    │                │                   │                │
    └───────┬────────┘                   └───────▲────────┘
            │                                    │
            │ μ, σ (mean, std)                   │
            ▼                                    │
    ┌────────────────┐                          │
    │    Sample z    │                          │
    │  z = μ + σ·ε   │                          │
    └───────┬────────┘                          │
            │                                    │
            │ Latent (64×64×4)                   │
            └────────────────────────────────────┘

Image Space:     512 × 512 × 3 = 786,432 values
Latent Space:     64 ×  64 × 4 =  16,384 values
                            ↓
                     48× compression!
```

### Key Properties

1. **Lossy but Perceptually Good**: Some information is lost, but humans can't easily notice
2. **Learnable Compression**: Optimized for natural images during training
3. **Enables Latent Diffusion**: Makes the diffusion process practical

### Why 64×64×4?

- **64×64**: 8× spatial downsampling from 512×512
- **4 channels**: Captures essential information (not RGB, but learned features)
- **Reconstruction**: Can accurately reconstruct most images

---

## U-Net Architecture

The U-Net is the core neural network that performs denoising.

### Overall Structure

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           U-NET ARCHITECTURE                                  │
└──────────────────────────────────────────────────────────────────────────────┘

Input: Noisy Latent (64×64×4) + Timestep (t) + Text Embeddings

                    ENCODER                               DECODER
                    ───────                               ───────
Level 1:    ┌───────────────────┐                 ┌───────────────────┐
            │ ResBlock + Attn   │ ─────────────── │ ResBlock + Attn   │
            │ 64×64, 320 ch     │  Skip Connection│ 64×64, 320 ch     │
            └─────────┬─────────┘                 └─────────▲─────────┘
                      │ Downsample                          │ Upsample
                      ▼                                     │
Level 2:    ┌───────────────────┐                 ┌───────────────────┐
            │ ResBlock + Attn   │ ─────────────── │ ResBlock + Attn   │
            │ 32×32, 640 ch     │                 │ 32×32, 640 ch     │
            └─────────┬─────────┘                 └─────────▲─────────┘
                      │ Downsample                          │ Upsample
                      ▼                                     │
Level 3:    ┌───────────────────┐                 ┌───────────────────┐
            │ ResBlock + Attn   │ ─────────────── │ ResBlock + Attn   │
            │ 16×16, 1280 ch    │                 │ 16×16, 1280 ch    │
            └─────────┬─────────┘                 └─────────▲─────────┘
                      │ Downsample                          │ Upsample
                      ▼                                     │
Level 4:    ┌───────────────────┐                 ┌───────────────────┐
            │ ResBlock + Attn   │ ─────────────── │ ResBlock + Attn   │
            │ 8×8, 1280 ch      │                 │ 8×8, 1280 ch      │
            └─────────┬─────────┘                 └─────────▲─────────┘
                      │                                     │
                      ▼                                     │
              ┌───────────────────────────────────────────────────┐
              │                   MIDDLE BLOCK                    │
              │              ResBlock + Attn + ResBlock           │
              │                   8×8, 1280 ch                    │
              └───────────────────────────────────────────────────┘

Output: Predicted Noise (64×64×4)
```

### Key Components

#### 1. Residual Blocks (ResBlocks)
```python
# Simplified ResBlock structure
class ResBlock:
    def forward(self, x, timestep_embedding):
        h = self.norm1(x)
        h = self.activation(h)
        h = self.conv1(h)

        # Inject timestep information
        h = h + self.time_mlp(timestep_embedding)

        h = self.norm2(h)
        h = self.activation(h)
        h = self.conv2(h)

        return h + self.residual_conv(x)  # Skip connection
```

#### 2. Cross-Attention (Text Conditioning)
```python
# How text guides the denoising
class CrossAttention:
    def forward(self, image_features, text_embeddings):
        # Query from image, Key/Value from text
        Q = self.to_q(image_features)    # What the image "asks"
        K = self.to_k(text_embeddings)   # What the text "offers"
        V = self.to_v(text_embeddings)   # Text information to inject

        # Attention mechanism
        attention_weights = softmax(Q @ K.T / sqrt(d))
        output = attention_weights @ V   # Inject text information

        return output
```

#### 3. Self-Attention
```python
# Image attends to itself (captures global context)
class SelfAttention:
    def forward(self, x):
        Q = self.to_q(x)
        K = self.to_k(x)
        V = self.to_v(x)

        attention = softmax(Q @ K.T / sqrt(d))
        return attention @ V
```

### Parameter Count

| Component | Parameters |
|-----------|------------|
| Encoder | ~300M |
| Middle Block | ~50M |
| Decoder | ~300M |
| **Total U-Net** | **~865M** |

---

## The Diffusion Process

### Mathematical Foundation

The diffusion process is based on Denoising Diffusion Probabilistic Models (DDPM).

#### Forward Process (Adding Noise)

Given an image x₀, we gradually add Gaussian noise:

```
q(xₜ | x₀) = N(xₜ; √(ᾱₜ)x₀, (1-ᾱₜ)I)
```

Where:
- αₜ = 1 - βₜ (noise schedule)
- ᾱₜ = ∏ᵢ₌₁ᵗ αᵢ (cumulative product)
- βₜ increases from ~0.0001 to ~0.02

**In simple terms**:
```
xₜ = √(ᾱₜ) × x₀ + √(1-ᾱₜ) × ε
    ↑           ↑
    signal      noise
```

#### Reverse Process (Removing Noise)

The model learns to reverse this:

```
p_θ(xₜ₋₁ | xₜ) = N(xₜ₋₁; μ_θ(xₜ, t), σₜ²I)
```

The neural network predicts the noise ε_θ, then:
```
μ_θ(xₜ, t) = (1/√αₜ)(xₜ - (βₜ/√(1-ᾱₜ))ε_θ(xₜ, t))
```

### Training Objective

The model is trained to minimize:
```
L = E[‖ε - ε_θ(xₜ, t)‖²]
```

In words: predict the noise that was added to the image.

### Visualization

```
FORWARD (Training):
x₀ ──────────────────────────────────────────────────▶ x_T
Clean                                                  Pure
Image                                                  Noise
   t=0    t=200   t=400   t=600   t=800   t=1000

REVERSE (Generation):
x_T ◀────────────────────────────────────────────────── x₀
Pure                                                   Clean
Noise     U-Net predicts and removes noise             Image
   t=1000 t=800   t=600   t=400   t=200   t=0
```

---

## Schedulers

Schedulers control the noise schedule and sampling strategy.

### Common Schedulers

#### 1. DDPM (Original)
- Requires many steps (~1000)
- Highest quality potential
- Too slow for practical use

#### 2. DDIM (Deterministic)
- Can use fewer steps (50-100)
- Deterministic (same result each time)
- Good for reproducibility

#### 3. Euler
```python
# Euler step
x_next = x_curr + (x_curr - predicted_noise) * dt
```
- Simple and fast
- Good quality at 20-30 steps

#### 4. DPM++ 2M (State of the Art)
- Multistep method
- Excellent quality at 20-30 steps
- Adaptive step sizes

### Scheduler Comparison

| Scheduler | Min Steps | Quality | Speed | Notes |
|-----------|-----------|---------|-------|-------|
| DDPM | 1000 | ★★★★★ | ★ | Original, slow |
| DDIM | 50 | ★★★★ | ★★★ | Deterministic |
| Euler | 25 | ★★★★ | ★★★★ | Popular choice |
| Euler A | 25 | ★★★★ | ★★★★ | More creative |
| DPM++ 2M | 20 | ★★★★★ | ★★★★★ | Recommended |

---

## Classifier-Free Guidance

### The Problem

Conditional diffusion models might not follow the text prompt strongly enough.

### The Solution

Generate two predictions:
1. **Conditional**: Using the text prompt
2. **Unconditional**: Using empty/null prompt

Then amplify the difference:

```
ε_final = ε_uncond + guidance_scale × (ε_cond - ε_uncond)
```

### Mathematical Interpretation

This effectively computes:
```
∇_x log p(x|text) ≈ ∇_x log p(x) + guidance_scale × ∇_x log p(text|x)
```

Higher guidance = stronger text influence.

### Visualization

```
guidance_scale = 1.0:   Uses only ε_cond (weak guidance)
guidance_scale = 7.5:   Recommended balance
guidance_scale = 20.0:  Strong guidance (may look artificial)

                         ε_cond
                           │
                           │ guidance_scale × (ε_cond - ε_uncond)
                           │
    ε_uncond ◄─────────────┼─────────────► ε_final
                           │
                           │
```

---

## Stable Diffusion XL Specifics

SDXL introduced several improvements over SD 1.5:

### Architecture Improvements

```
┌──────────────────────────────────────────────────────────────────┐
│                    SDXL IMPROVEMENTS                              │
└──────────────────────────────────────────────────────────────────┘

1. DUAL TEXT ENCODERS
   ┌────────────┐    ┌────────────┐
   │  CLIP L    │    │  OpenCLIP  │
   │  (77×768)  │    │  (77×1280) │
   └─────┬──────┘    └─────┬──────┘
         │                 │
         └───────┬─────────┘
                 │
                 ▼
         Concatenated: (77×2048)

2. LARGER U-NET
   - More channels at each level
   - ~2.6B parameters (vs 860M in SD 1.5)

3. HIGHER RESOLUTION
   - Native 1024×1024 (vs 512×512)
   - Better for detailed images

4. REFINEMENT MODEL (Optional)
   - Second stage model
   - Adds fine details
   - Further improves quality
```

### Size Comparison

| Model | Resolution | U-Net Params | Text Embedding |
|-------|-----------|--------------|----------------|
| SD 1.5 | 512×512 | 860M | 77×768 |
| SD 2.1 | 768×768 | 865M | 77×1024 |
| SDXL | 1024×1024 | 2.6B | 77×2048 |

### Micro-Conditioning

SDXL adds additional conditioning signals:
- Original image size
- Crop coordinates
- Target size

This helps with:
- Better handling of different aspect ratios
- Reduced cropping artifacts
- More consistent compositions

---

## Summary

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         COMPLETE PIPELINE SUMMARY                             │
└──────────────────────────────────────────────────────────────────────────────┘

1. TEXT ENCODING (CLIP)
   "A beautiful sunset" → [77×768 embedding tensor]

2. LATENT INITIALIZATION
   Random noise ~ N(0,1) → [64×64×4 latent tensor]

3. DIFFUSION LOOP (e.g., 30 iterations)
   For t = T, T-1, ..., 1:
     a. U-Net predicts noise: ε_θ(x_t, t, text_emb)
     b. Apply CFG: ε = ε_uncond + 7.5×(ε_cond - ε_uncond)
     c. Scheduler removes noise: x_{t-1} = step(x_t, ε)

4. VAE DECODING
   [64×64×4 latent] → VAE Decoder → [512×512×3 image]

5. OUTPUT
   Final generated image matching your text description!
```

---

## Further Reading

- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) - Original Stable Diffusion paper
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) - DDPM paper
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) - CLIP paper
- [SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis](https://arxiv.org/abs/2307.01952) - SDXL paper
