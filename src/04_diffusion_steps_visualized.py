#!/usr/bin/env python3
"""
04_diffusion_steps_visualized.py - Visualize the Diffusion Process

This script reveals the magic behind text-to-image generation by showing
how an image gradually emerges from pure noise during the diffusion process.

You'll see:
1. The starting random noise
2. Intermediate steps as the image forms
3. The final clean image
4. How text conditioning guides the process

This is the most educational script in the tutorial - it demystifies the
"black box" of AI image generation.

Usage:
    python 04_diffusion_steps_visualized.py

Requirements:
    pip install torch diffusers transformers accelerate pillow matplotlib imageio
"""

import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from typing import List, Callable, Optional
import time


class DiffusionVisualizer:
    """
    Visualize the step-by-step diffusion process.

    This class hooks into the diffusion pipeline to capture and display
    intermediate images during generation.
    """

    def __init__(self):
        """Initialize the visualizer."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Use SD 1.5 for visualization (smaller, works on more hardware)
        self.model_id = "runwayml/stable-diffusion-v1-5"

        self.pipe = None
        self.output_dir = Path(__file__).parent.parent / "outputs" / "visualization"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Storage for intermediate steps
        self.intermediate_latents: List[torch.Tensor] = []
        self.intermediate_images: List[Image.Image] = []

    def load_model(self):
        """Load the Stable Diffusion model with DDIM scheduler."""
        print(f"📥 Loading model for visualization...")
        print(f"   Using: {self.model_id}")
        print(f"   Device: {self.device}")

        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            safety_checker=None,  # Disable for visualization purposes
        )

        # Use DDIM scheduler for cleaner intermediate steps
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        self.pipe = self.pipe.to(self.device)

        if self.device == "cuda":
            self.pipe.enable_attention_slicing()

        print("✓ Model loaded successfully!")

    def decode_latents(self, latents: torch.Tensor) -> Image.Image:
        """
        Decode latent representations to a viewable image.

        This is what the VAE decoder does - converts the compressed
        latent space representation to actual pixels.
        """
        # Scale latents (required for VAE)
        latents = 1 / 0.18215 * latents

        with torch.no_grad():
            image = self.pipe.vae.decode(latents).sample

        # Convert to PIL Image
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()
        image = (image[0] * 255).round().astype(np.uint8)
        return Image.fromarray(image)

    def visualize_generation(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: int = 42,
        capture_every: int = 5,
    ):
        """
        Generate an image while capturing intermediate steps.

        Args:
            prompt: Text description of desired image
            negative_prompt: What to avoid
            num_steps: Total denoising steps
            guidance_scale: CFG scale
            seed: Random seed for reproducibility
            capture_every: Capture image every N steps
        """
        if self.pipe is None:
            self.load_model()

        print(f"\n{'='*60}")
        print(f"  DIFFUSION PROCESS VISUALIZATION")
        print(f"{'='*60}")
        print(f"  Prompt: \"{prompt}\"")
        print(f"  Steps: {num_steps}, capturing every {capture_every} steps")
        print(f"  Seed: {seed}")

        # Clear previous captures
        self.intermediate_latents = []
        self.intermediate_images = []

        # Set up generator for reproducibility
        generator = torch.Generator(device=self.device).manual_seed(seed)

        # Encode the prompt
        print("\n📝 Step 1: Encoding text prompt with CLIP...")
        text_embeddings = self._encode_prompt(prompt, negative_prompt)
        print(f"   ✓ Text encoded to {text_embeddings.shape} embedding tensor")

        # Create initial random noise
        print("\n🎲 Step 2: Generating initial random noise...")
        latents = torch.randn(
            (1, 4, 64, 64),  # Batch=1, Channels=4, Height=64, Width=64
            generator=generator,
            device=self.device,
            dtype=self.dtype,
        )

        # Scale by initial noise sigma
        latents = latents * self.pipe.scheduler.init_noise_sigma
        print(f"   ✓ Random latent noise: {latents.shape}")
        print(f"   ✓ This 64×64×4 tensor will become a 512×512×3 image!")

        # Capture initial noise
        initial_image = self.decode_latents(latents)
        self.intermediate_images.append(("Step 0: Pure Noise", initial_image))

        # Prepare scheduler
        self.pipe.scheduler.set_timesteps(num_steps)
        timesteps = self.pipe.scheduler.timesteps

        print(f"\n🔄 Step 3: Running {num_steps} denoising steps...")
        print(f"   This is where the magic happens!\n")

        # Denoising loop
        for i, t in enumerate(timesteps):
            step_num = i + 1

            # Show progress
            progress = step_num / num_steps
            bar = "█" * int(progress * 30) + "░" * (30 - int(progress * 30))
            print(f"\r   [{bar}] Step {step_num}/{num_steps} (t={t})", end="")

            # Expand latents for classifier-free guidance
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.pipe.scheduler.scale_model_input(
                latent_model_input, t
            )

            # Predict noise residual
            with torch.no_grad():
                noise_pred = self.pipe.unet(
                    latent_model_input, t, encoder_hidden_states=text_embeddings
                ).sample

            # Classifier-free guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

            # Compute previous noisy sample
            latents = self.pipe.scheduler.step(noise_pred, t, latents).prev_sample

            # Capture intermediate result
            if step_num % capture_every == 0 or step_num == num_steps:
                intermediate_img = self.decode_latents(latents)
                progress_pct = int((step_num / num_steps) * 100)
                self.intermediate_images.append(
                    (f"Step {step_num}: {progress_pct}% complete", intermediate_img)
                )

        print(f"\n\n   ✓ Denoising complete!")

        # Final image
        print("\n🖼️ Step 4: Decoding final latents with VAE...")
        final_image = self.decode_latents(latents)
        print("   ✓ Final image generated!")

        return final_image

    def _encode_prompt(
        self, prompt: str, negative_prompt: str = ""
    ) -> torch.FloatTensor:
        """Encode text prompts using CLIP."""
        # Tokenize
        text_inputs = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        # Encode
        with torch.no_grad():
            text_embeddings = self.pipe.text_encoder(
                text_inputs.input_ids.to(self.device)
            )[0]

        # Encode negative prompt for classifier-free guidance
        uncond_inputs = self.pipe.tokenizer(
            negative_prompt if negative_prompt else "",
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            uncond_embeddings = self.pipe.text_encoder(
                uncond_inputs.input_ids.to(self.device)
            )[0]

        # Concatenate for batch processing
        return torch.cat([uncond_embeddings, text_embeddings])

    def create_progress_grid(self, title: str = "Diffusion Progress"):
        """Create a grid showing the image emerging from noise."""
        if not self.intermediate_images:
            print("No intermediate images captured!")
            return

        n_images = len(self.intermediate_images)
        cols = min(5, n_images)
        rows = (n_images + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.5 * rows))

        if rows == 1 and cols == 1:
            axes = [[axes]]
        elif rows == 1:
            axes = [axes]
        elif cols == 1:
            axes = [[ax] for ax in axes]

        for idx, (label, img) in enumerate(self.intermediate_images):
            row = idx // cols
            col = idx % cols
            axes[row][col].imshow(img)
            axes[row][col].set_title(label, fontsize=10)
            axes[row][col].axis("off")

        # Hide unused subplots
        for idx in range(n_images, rows * cols):
            row = idx // cols
            col = idx % cols
            axes[row][col].axis("off")

        plt.suptitle(
            f"{title}\nWatching an image emerge from pure noise!", fontsize=14, y=1.02
        )
        plt.tight_layout()

        save_path = self.output_dir / "diffusion_progress_grid.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"💾 Progress grid saved to: {save_path}")

    def create_animation(self, fps: int = 2):
        """Create an animated GIF of the diffusion process."""
        try:
            import imageio
        except ImportError:
            print("⚠ Install imageio for animation: pip install imageio")
            return

        if not self.intermediate_images:
            print("No intermediate images to animate!")
            return

        frames = []
        for label, img in self.intermediate_images:
            # Add label to image
            frame = np.array(img)
            frames.append(frame)

        # Add final frame multiple times for pause effect
        for _ in range(fps * 2):
            frames.append(frames[-1])

        save_path = self.output_dir / "diffusion_animation.gif"
        imageio.mimsave(save_path, frames, fps=fps, loop=0)
        print(f"🎬 Animation saved to: {save_path}")


def visualize_text_conditioning_effect():
    """
    Demonstrate how different prompts create different images from the same noise.

    This shows that the text embeddings truly GUIDE the denoising process!
    """
    print("\n" + "=" * 60)
    print("  EXPERIMENT: TEXT CONDITIONING EFFECT")
    print("  Same starting noise, different prompts → different images")
    print("=" * 60)

    visualizer = DiffusionVisualizer()
    visualizer.load_model()

    prompts = [
        "A fluffy white cat sleeping on a cushion, soft lighting",
        "A golden retriever puppy playing with a ball, happy",
        "A majestic owl with piercing eyes, detailed feathers",
        "A colorful tropical fish swimming in clear water",
    ]

    seed = 12345  # Same seed for all!
    images = []

    for prompt in prompts:
        print(f"\n  Generating: \"{prompt[:40]}...\"")
        img = visualizer.visualize_generation(
            prompt=prompt, seed=seed, num_steps=30, capture_every=30
        )
        images.append((prompt, img))

    # Create comparison
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()

    for i, (prompt, img) in enumerate(images):
        axes[i].imshow(img)
        axes[i].set_title(f"\"{prompt[:35]}...\"", fontsize=10, wrap=True)
        axes[i].axis("off")

    plt.suptitle(
        f"Same Starting Noise (seed={seed}), Different Prompts\n"
        "Text embeddings guide the denoising in different directions!",
        fontsize=12,
        y=1.02,
    )
    plt.tight_layout()

    save_path = visualizer.output_dir / "text_conditioning_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n💾 Comparison saved to: {save_path}")


def explain_latent_space():
    """
    Visual explanation of the latent space compression.
    """
    print("\n" + "=" * 60)
    print("  CONCEPT: LATENT SPACE COMPRESSION")
    print("=" * 60)

    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │                    IMAGE SPACE vs LATENT SPACE               │
    └─────────────────────────────────────────────────────────────┘

    IMAGE SPACE (what you see):
    ┌──────────────────────────────────────┐
    │  512 × 512 × 3 (RGB)                 │
    │  = 786,432 values                    │
    │                                      │
    │  Each value is a pixel color (0-255) │
    └──────────────────────────────────────┘
                      │
                      │ VAE Encoder (compresses)
                      ▼
    LATENT SPACE (where diffusion happens):
    ┌──────────────────────────────────────┐
    │  64 × 64 × 4                         │
    │  = 16,384 values                     │
    │                                      │
    │  48× SMALLER! (but encodes same info)│
    └──────────────────────────────────────┘
                      │
                      │ VAE Decoder (expands)
                      ▼
    IMAGE SPACE (final output):
    ┌──────────────────────────────────────┐
    │  512 × 512 × 3 (RGB)                 │
    │  = 786,432 values                    │
    └──────────────────────────────────────┘

    WHY THIS MATTERS:
    ─────────────────
    • Diffusion in image space: ~50× slower
    • Diffusion in latent space: Fast!
    • Same visual quality in final output

    The VAE learned to compress images efficiently during training,
    keeping all the important visual information in the smaller space.
    """)


def main():
    """Run the complete visualization tutorial."""
    print("=" * 60)
    print("  TEXT-TO-IMAGE: DIFFUSION PROCESS VISUALIZATION")
    print("  See how AI creates images from noise!")
    print("=" * 60)

    # Explain latent space concept
    explain_latent_space()

    # Main visualization
    visualizer = DiffusionVisualizer()

    prompt = (
        "A magical forest with glowing mushrooms and fireflies, "
        "mystical atmosphere, fantasy art, highly detailed"
    )

    print("\n" + "=" * 60)
    print("  MAIN DEMONSTRATION")
    print("=" * 60)

    final_image = visualizer.visualize_generation(
        prompt=prompt,
        negative_prompt="blurry, low quality, ugly, deformed",
        num_steps=50,
        guidance_scale=7.5,
        seed=2024,
        capture_every=5,  # Capture every 5 steps
    )

    # Create visualizations
    print("\n📊 Creating visualizations...")
    visualizer.create_progress_grid(f'"{prompt[:50]}..."')
    visualizer.create_animation(fps=2)

    # Show text conditioning effect
    visualize_text_conditioning_effect()

    # Summary
    print("\n" + "=" * 60)
    print("  ✅ VISUALIZATION COMPLETE!")
    print("=" * 60)

    print(f"\n📁 Output directory: {visualizer.output_dir}")

    print("""
    📖 What You've Learned:
    ──────────────────────
    1. Images start as pure random noise (gaussian distribution)
    2. The U-Net predicts and removes noise in each step
    3. Text embeddings from CLIP guide WHAT emerges from the noise
    4. The VAE decoder converts small latents to full-resolution images
    5. Same noise + different prompts = completely different images!

    🔑 Key Insight:
    ───────────────
    The "creativity" comes from the random starting noise.
    The "guidance" comes from your text prompt.
    Together, they create unique images that match your description!
    """)


if __name__ == "__main__":
    main()
