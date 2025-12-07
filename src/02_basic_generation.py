#!/usr/bin/env python3
"""
02_basic_generation.py - Basic Text-to-Image Generation

This script demonstrates the simplest way to generate images from text prompts
using Stable Diffusion XL (SDXL), one of the most powerful open-source
text-to-image models available.

For beginners: This script shows the essential steps to go from a text
description to a generated image.

Usage:
    python 02_basic_generation.py

Requirements:
    pip install torch diffusers transformers accelerate pillow
"""

import torch
from diffusers import DiffusionPipeline
from pathlib import Path
import time


def setup_output_directory():
    """Create output directory if it doesn't exist."""
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def get_device_info():
    """
    Check available hardware and return appropriate device.

    Returns:
        tuple: (device, dtype, is_gpu)
    """
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16  # Use half precision for GPU (faster & less memory)
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✓ GPU detected: {gpu_name}")
        print(f"  VRAM: {vram:.1f} GB")
        return device, dtype, True
    else:
        print("⚠ No GPU detected - using CPU (this will be slow)")
        print("  Consider using Google Colab for free GPU access")
        return "cpu", torch.float32, False


def load_model(device, dtype, use_sdxl=True):
    """
    Load the Stable Diffusion model.

    The model is loaded from Hugging Face Hub. First load will download
    several GB of model weights (cached for future runs).

    Args:
        device: 'cuda' or 'cpu'
        dtype: torch.float16 or torch.float32
        use_sdxl: Whether to use SDXL (requires 8GB+ VRAM) or SD 1.5

    Returns:
        DiffusionPipeline: The loaded model pipeline
    """
    if use_sdxl:
        model_id = "stabilityai/stable-diffusion-xl-base-1.0"
        print(f"\n📥 Loading Stable Diffusion XL...")
    else:
        model_id = "runwayml/stable-diffusion-v1-5"
        print(f"\n📥 Loading Stable Diffusion 1.5...")

    print(f"   Model: {model_id}")
    print(f"   (First run downloads ~6GB, cached for future use)")

    start_time = time.time()

    # Load the pipeline
    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        use_safetensors=True,  # Faster and safer model loading
    )

    # Move to device (GPU/CPU)
    pipe = pipe.to(device)

    # Enable memory optimizations if on GPU
    if device == "cuda":
        # Enable attention slicing to reduce VRAM usage
        pipe.enable_attention_slicing()

    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.1f} seconds")

    return pipe


def generate_image(pipe, prompt, negative_prompt="", num_steps=30,
                   guidance_scale=7.5, seed=None, width=1024, height=1024):
    """
    Generate an image from a text prompt.

    This is the core function that transforms text into an image using
    the diffusion process explained in the tutorial.

    Args:
        pipe: The loaded DiffusionPipeline
        prompt: Text description of desired image
        negative_prompt: What to avoid in the image
        num_steps: Number of denoising steps (more = better quality, slower)
        guidance_scale: How strictly to follow the prompt (7-12 recommended)
        seed: Random seed for reproducibility
        width: Output image width
        height: Output image height

    Returns:
        PIL.Image: The generated image
    """
    print(f"\n🎨 Generating image...")
    print(f"   Prompt: \"{prompt}\"")
    if negative_prompt:
        print(f"   Negative: \"{negative_prompt}\"")
    print(f"   Steps: {num_steps}, Guidance: {guidance_scale}")
    print(f"   Size: {width}x{height}")

    # Set up random generator for reproducibility
    if seed is not None:
        generator = torch.Generator(device=pipe.device).manual_seed(seed)
        print(f"   Seed: {seed}")
    else:
        generator = None
        print(f"   Seed: random")

    start_time = time.time()

    # THE MAGIC HAPPENS HERE!
    # This single function call:
    # 1. Encodes your prompt using CLIP
    # 2. Starts with random noise in latent space
    # 3. Runs the U-Net denoising loop for num_steps
    # 4. Decodes the final latent to an image using VAE
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt if negative_prompt else None,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        width=width,
        height=height,
    )

    generation_time = time.time() - start_time
    print(f"✓ Generated in {generation_time:.1f} seconds")

    return result.images[0]


def main():
    """Main function demonstrating basic text-to-image generation."""

    print("=" * 60)
    print("  TEXT-TO-IMAGE GENERATION - BASIC TUTORIAL")
    print("=" * 60)

    # Step 1: Setup
    output_dir = setup_output_directory()
    device, dtype, is_gpu = get_device_info()

    # Check VRAM for model selection
    use_sdxl = True
    if is_gpu:
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram < 8:
            print(f"⚠ VRAM ({vram:.1f}GB) < 8GB, using SD 1.5 instead of SDXL")
            use_sdxl = False
    else:
        use_sdxl = False

    # Step 2: Load the model
    pipe = load_model(device, dtype, use_sdxl)

    # Adjust size for SD 1.5 (native 512x512 vs SDXL 1024x1024)
    if use_sdxl:
        width, height = 1024, 1024
    else:
        width, height = 512, 512

    # Step 3: Define prompts to generate
    # Each tuple: (prompt, negative_prompt, filename)
    examples = [
        # Example 1: Nature scene
        (
            "A serene Japanese garden with a red maple tree, koi pond, "
            "and traditional stone lantern, autumn colors, golden hour lighting, "
            "highly detailed, 8k",
            "ugly, blurry, low quality, watermark, text",
            "01_japanese_garden.png"
        ),

        # Example 2: Fantasy character
        (
            "A wise wizard with a long silver beard, wearing midnight blue robes "
            "covered in glowing constellation patterns, holding a crystal staff, "
            "fantasy art, dramatic lighting, highly detailed",
            "ugly, deformed, blurry, low quality, bad anatomy",
            "02_wizard.png"
        ),

        # Example 3: Sci-fi scene
        (
            "A futuristic cyberpunk city street at night, neon signs in Japanese, "
            "flying cars, rain reflections on wet pavement, blade runner style, "
            "cinematic lighting, ultra detailed",
            "blurry, low quality, distorted, ugly",
            "03_cyberpunk_city.png"
        ),

        # Example 4: Still life
        (
            "A steaming cup of coffee on a wooden table next to an open book, "
            "morning sunlight streaming through a window, cozy atmosphere, "
            "photorealistic, warm colors",
            "blurry, artificial, low quality",
            "04_coffee_morning.png"
        ),

        # Example 5: Animal portrait
        (
            "A majestic lion with a golden mane, looking directly at camera, "
            "African savanna background at sunset, national geographic style, "
            "highly detailed fur, professional wildlife photography",
            "cartoon, anime, drawing, blurry, deformed",
            "05_lion_portrait.png"
        ),
    ]

    # Step 4: Generate images
    print(f"\n{'=' * 60}")
    print(f"  GENERATING {len(examples)} EXAMPLE IMAGES")
    print(f"{'=' * 60}")

    for i, (prompt, negative_prompt, filename) in enumerate(examples, 1):
        print(f"\n[{i}/{len(examples)}] {filename}")

        # Generate with a fixed seed for reproducibility
        image = generate_image(
            pipe=pipe,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_steps=30,
            guidance_scale=7.5,
            seed=42 + i,  # Different seed for each image
            width=width,
            height=height,
        )

        # Save the image
        output_path = output_dir / filename
        image.save(output_path)
        print(f"   💾 Saved to: {output_path}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  ✅ ALL IMAGES GENERATED SUCCESSFULLY!")
    print(f"{'=' * 60}")
    print(f"\n📁 Output directory: {output_dir}")
    print(f"   Generated {len(examples)} images")

    print(f"\n📖 What happened behind the scenes:")
    print(f"   1. Your text prompts were converted to embeddings by CLIP")
    print(f"   2. Random noise was generated in latent space (64x64)")
    print(f"   3. The U-Net denoised the latents over {30} steps")
    print(f"   4. Text embeddings guided each denoising step")
    print(f"   5. VAE decoder converted latents to {width}x{height} images")

    print(f"\n🚀 Next steps:")
    print(f"   - Try modifying the prompts above")
    print(f"   - Run 03_advanced_generation.py for more techniques")
    print(f"   - Run 04_diffusion_steps_visualized.py to see the process")


if __name__ == "__main__":
    main()
