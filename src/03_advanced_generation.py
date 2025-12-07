#!/usr/bin/env python3
"""
03_advanced_generation.py - Advanced Text-to-Image Techniques

This script explores advanced features and techniques in text-to-image generation:
1. Different schedulers and their effects
2. Guidance scale experiments
3. Negative prompt engineering
4. Seed manipulation for variations
5. Multi-prompt weighted generation
6. Resolution and aspect ratio control

For beginners: This builds on the basic script to show how you can fine-tune
and control the image generation process.

Usage:
    python 03_advanced_generation.py

Requirements:
    pip install torch diffusers transformers accelerate pillow matplotlib
"""

import torch
from diffusers import (
    DiffusionPipeline,
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler,
    DPMSolverMultistepScheduler,
    DDIMScheduler,
)
from pathlib import Path
import matplotlib.pyplot as plt
import time
from typing import List, Tuple, Optional


class TextToImageAdvanced:
    """
    Advanced text-to-image generation with fine-grained control.

    This class provides methods to experiment with different aspects
    of the generation process.
    """

    def __init__(self, use_sdxl: bool = True):
        """
        Initialize the advanced generator.

        Args:
            use_sdxl: Use SDXL (requires 8GB+ VRAM) or SD 1.5
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Check VRAM and adjust model choice
        if self.device == "cuda":
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            if vram < 8 and use_sdxl:
                print(f"⚠ VRAM ({vram:.1f}GB) < 8GB, falling back to SD 1.5")
                use_sdxl = False

        self.use_sdxl = use_sdxl
        self.model_id = (
            "stabilityai/stable-diffusion-xl-base-1.0"
            if use_sdxl
            else "runwayml/stable-diffusion-v1-5"
        )

        # Default resolution
        self.default_size = 1024 if use_sdxl else 512

        self.pipe = None
        self.output_dir = Path(__file__).parent.parent / "outputs" / "advanced"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_model(self):
        """Load the diffusion model."""
        print(f"📥 Loading {self.model_id}...")
        start = time.time()

        self.pipe = DiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )
        self.pipe = self.pipe.to(self.device)

        if self.device == "cuda":
            self.pipe.enable_attention_slicing()

        print(f"✓ Loaded in {time.time() - start:.1f}s")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_steps: int = 30,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        """Generate a single image with specified parameters."""
        if self.pipe is None:
            self.load_model()

        width = width or self.default_size
        height = height or self.default_size

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            width=width,
            height=height,
        )

        return result.images[0]

    # =========================================================================
    # EXPERIMENT 1: SCHEDULER COMPARISON
    # =========================================================================

    def experiment_schedulers(
        self,
        prompt: str = "A beautiful waterfall in a lush forest, sunbeams, magical, detailed",
        seed: int = 42,
    ):
        """
        Compare different noise schedulers.

        Schedulers control HOW noise is removed at each step. Different
        schedulers can produce different results and generation speeds.

        Key schedulers:
        - Euler: Fast, good quality, popular choice
        - EulerAncestral: Adds randomness, more creative
        - DPM++ 2M: State-of-the-art, fast convergence
        - DDIM: Deterministic, good for fewer steps
        """
        print("\n" + "=" * 60)
        print("  EXPERIMENT 1: SCHEDULER COMPARISON")
        print("=" * 60)
        print(f"  Prompt: \"{prompt}\"")
        print(f"  Seed: {seed} (same for all)")

        if self.pipe is None:
            self.load_model()

        # Store original scheduler
        original_scheduler = self.pipe.scheduler

        schedulers = {
            "Euler": EulerDiscreteScheduler.from_config(self.pipe.scheduler.config),
            "Euler Ancestral": EulerAncestralDiscreteScheduler.from_config(
                self.pipe.scheduler.config
            ),
            "DPM++ 2M": DPMSolverMultistepScheduler.from_config(
                self.pipe.scheduler.config
            ),
            "DDIM": DDIMScheduler.from_config(self.pipe.scheduler.config),
        }

        images = []
        labels = []

        for name, scheduler in schedulers.items():
            print(f"\n  Generating with {name} scheduler...")

            self.pipe.scheduler = scheduler
            image = self.generate(prompt, seed=seed, num_steps=25)
            images.append(image)
            labels.append(name)

        # Restore original scheduler
        self.pipe.scheduler = original_scheduler

        # Plot results
        self._plot_comparison(
            images,
            labels,
            "Scheduler Comparison",
            "scheduler_comparison.png",
        )

        print("\n📖 Observations:")
        print("   - Euler: Standard, reliable results")
        print("   - Euler Ancestral: More variation, creative")
        print("   - DPM++ 2M: Often sharper details")
        print("   - DDIM: Deterministic, consistent")

    # =========================================================================
    # EXPERIMENT 2: GUIDANCE SCALE ANALYSIS
    # =========================================================================

    def experiment_guidance_scale(
        self,
        prompt: str = "A colorful parrot sitting on a tropical flower, detailed feathers",
        seed: int = 123,
    ):
        """
        Explore the effect of Classifier-Free Guidance scale.

        Guidance scale controls how strongly the model follows your prompt:
        - Low (1-5): More creative, may ignore prompt details
        - Medium (7-9): Balanced, recommended for most uses
        - High (12-20): Strict prompt following, may look artificial
        """
        print("\n" + "=" * 60)
        print("  EXPERIMENT 2: GUIDANCE SCALE ANALYSIS")
        print("=" * 60)
        print(f"  Prompt: \"{prompt}\"")

        if self.pipe is None:
            self.load_model()

        guidance_scales = [3.0, 5.0, 7.5, 10.0, 15.0, 20.0]
        images = []
        labels = []

        for gs in guidance_scales:
            print(f"\n  Generating with guidance_scale={gs}...")
            image = self.generate(prompt, guidance_scale=gs, seed=seed, num_steps=25)
            images.append(image)
            labels.append(f"CFG={gs}")

        self._plot_comparison(
            images,
            labels,
            "Guidance Scale Comparison",
            "guidance_scale_comparison.png",
            cols=3,
        )

        print("\n📖 Key Insights:")
        print("   - CFG 3-5: Soft, dreamy, may miss prompt details")
        print("   - CFG 7-9: Sweet spot for most prompts")
        print("   - CFG 12+: Over-saturated, harsh, artificial look")
        print("   - Higher CFG emphasizes prompt at cost of naturalness")

    # =========================================================================
    # EXPERIMENT 3: NEGATIVE PROMPT ENGINEERING
    # =========================================================================

    def experiment_negative_prompts(
        self,
        prompt: str = "Portrait of a young woman, natural lighting, professional photography",
        seed: int = 456,
    ):
        """
        Demonstrate the power of negative prompts.

        Negative prompts tell the model what to AVOID. They're essential
        for high-quality outputs and avoiding common artifacts.
        """
        print("\n" + "=" * 60)
        print("  EXPERIMENT 3: NEGATIVE PROMPT ENGINEERING")
        print("=" * 60)
        print(f"  Prompt: \"{prompt}\"")

        if self.pipe is None:
            self.load_model()

        negative_prompts = {
            "None": "",
            "Basic": "ugly, blurry, low quality",
            "Standard": "ugly, deformed, blurry, low quality, bad anatomy, "
            "watermark, text, signature",
            "Comprehensive": "ugly, deformed, disfigured, blurry, low quality, "
            "bad anatomy, extra limbs, missing limbs, floating limbs, "
            "disconnected limbs, mutation, mutated, disgusting, "
            "watermark, text, signature, jpeg artifacts, "
            "out of frame, cropped, worst quality",
        }

        images = []
        labels = []

        for name, neg_prompt in negative_prompts.items():
            print(f"\n  Generating with '{name}' negative prompt...")
            image = self.generate(
                prompt, negative_prompt=neg_prompt, seed=seed, num_steps=30
            )
            images.append(image)
            labels.append(name)

        self._plot_comparison(
            images,
            labels,
            "Negative Prompt Comparison",
            "negative_prompt_comparison.png",
            cols=2,
        )

        print("\n📖 Effective Negative Prompts:")
        print("   Quality: 'blurry, low quality, jpeg artifacts'")
        print("   Anatomy: 'bad anatomy, extra limbs, deformed'")
        print("   Artifacts: 'watermark, text, signature'")
        print("   Composition: 'cropped, out of frame'")

    # =========================================================================
    # EXPERIMENT 4: SEED VARIATIONS
    # =========================================================================

    def experiment_seed_variations(
        self,
        prompt: str = "A cozy cabin in snowy mountains, warm light from windows, "
        "winter evening, detailed",
        base_seed: int = 1000,
        num_variations: int = 6,
    ):
        """
        Show how different seeds produce different images from the same prompt.

        Seeds control the initial random noise. Same seed + same prompt +
        same settings = same image (reproducibility).
        """
        print("\n" + "=" * 60)
        print("  EXPERIMENT 4: SEED VARIATIONS")
        print("=" * 60)
        print(f"  Prompt: \"{prompt}\"")
        print(f"  Generating {num_variations} variations...")

        if self.pipe is None:
            self.load_model()

        images = []
        labels = []

        for i in range(num_variations):
            seed = base_seed + i * 100
            print(f"\n  Generating with seed={seed}...")
            image = self.generate(prompt, seed=seed, num_steps=25)
            images.append(image)
            labels.append(f"Seed: {seed}")

        self._plot_comparison(
            images,
            labels,
            "Seed Variations (Same Prompt)",
            "seed_variations.png",
            cols=3,
        )

        print("\n📖 Tips for Seeds:")
        print("   - Found a good image? Save the seed to reproduce it!")
        print("   - Try adjacent seeds (±1) for subtle variations")
        print("   - Random seeds explore diverse possibilities")

    # =========================================================================
    # EXPERIMENT 5: STEP COUNT ANALYSIS
    # =========================================================================

    def experiment_step_counts(
        self,
        prompt: str = "An intricate mechanical clockwork owl, steampunk, brass and "
        "copper gears, highly detailed",
        seed: int = 789,
    ):
        """
        Analyze the effect of inference steps on image quality.

        More steps generally = better quality, but with diminishing returns.
        Finding the sweet spot saves generation time.
        """
        print("\n" + "=" * 60)
        print("  EXPERIMENT 5: INFERENCE STEPS ANALYSIS")
        print("=" * 60)
        print(f"  Prompt: \"{prompt}\"")

        if self.pipe is None:
            self.load_model()

        step_counts = [5, 10, 20, 30, 50, 75]
        images = []
        labels = []
        times = []

        for steps in step_counts:
            print(f"\n  Generating with {steps} steps...")
            start = time.time()
            image = self.generate(prompt, seed=seed, num_steps=steps)
            gen_time = time.time() - start
            times.append(gen_time)
            images.append(image)
            labels.append(f"{steps} steps\n({gen_time:.1f}s)")

        self._plot_comparison(
            images,
            labels,
            "Inference Steps Comparison",
            "step_count_comparison.png",
            cols=3,
        )

        print("\n📖 Step Count Guidelines:")
        print("   - 5-10 steps: Quick previews, noticeable quality loss")
        print("   - 20-30 steps: Good balance of speed and quality")
        print("   - 40-50 steps: High quality, diminishing returns")
        print("   - 50+ steps: Marginal improvement, mostly for fine details")

    # =========================================================================
    # EXPERIMENT 6: ASPECT RATIOS
    # =========================================================================

    def experiment_aspect_ratios(
        self,
        prompt: str = "A scenic mountain landscape with a winding river, epic vista, "
        "cinematic, award-winning photography",
        seed: int = 2024,
    ):
        """
        Explore different aspect ratios for various use cases.

        Different aspect ratios suit different purposes:
        - Square (1:1): Social media, icons
        - Portrait (2:3): Posters, phones
        - Landscape (16:9): Wallpapers, presentations
        """
        print("\n" + "=" * 60)
        print("  EXPERIMENT 6: ASPECT RATIO EXPLORATION")
        print("=" * 60)
        print(f"  Prompt: \"{prompt}\"")

        if self.pipe is None:
            self.load_model()

        # Define aspect ratios (must be divisible by 8 for VAE)
        base = self.default_size
        aspect_ratios = {
            "Square (1:1)": (base, base),
            "Portrait (2:3)": (int(base * 0.75), base),
            "Landscape (3:2)": (base, int(base * 0.75)),
            "Wide (16:9)": (base, int(base * 0.5625)),
            "Ultra-wide (21:9)": (base, int(base * 0.43)),
        }

        # Ensure dimensions are divisible by 8
        for name in aspect_ratios:
            w, h = aspect_ratios[name]
            aspect_ratios[name] = ((w // 8) * 8, (h // 8) * 8)

        images = []
        labels = []

        for name, (width, height) in aspect_ratios.items():
            print(f"\n  Generating {name} ({width}x{height})...")
            image = self.generate(
                prompt, seed=seed, num_steps=25, width=width, height=height
            )
            images.append(image)
            labels.append(f"{name}\n{width}x{height}")

        # Custom plot for different sizes
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for i, (img, label) in enumerate(zip(images, labels)):
            if i < len(axes):
                axes[i].imshow(img)
                axes[i].set_title(label, fontsize=10)
                axes[i].axis("off")

        # Hide unused subplot
        if len(images) < len(axes):
            for j in range(len(images), len(axes)):
                axes[j].axis("off")

        plt.suptitle(f"Aspect Ratio Comparison\n\"{prompt[:50]}...\"", fontsize=12)
        plt.tight_layout()

        save_path = self.output_dir / "aspect_ratio_comparison.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n💾 Saved to: {save_path}")

        print("\n📖 Aspect Ratio Use Cases:")
        print("   - 1:1: Instagram, profile pictures")
        print("   - 2:3: Pinterest, phone wallpapers")
        print("   - 3:2: Desktop wallpapers, prints")
        print("   - 16:9: YouTube thumbnails, presentations")
        print("   - 21:9: Ultrawide monitors, banners")

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    def _plot_comparison(
        self,
        images: List,
        labels: List[str],
        title: str,
        filename: str,
        cols: int = 4,
    ):
        """Create a comparison grid of images."""
        n_images = len(images)
        rows = (n_images + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))

        if rows == 1:
            axes = [axes] if cols == 1 else axes
        else:
            axes = axes.flatten()

        for i, (img, label) in enumerate(zip(images, labels)):
            if i < len(axes):
                axes[i].imshow(img)
                axes[i].set_title(label, fontsize=10)
                axes[i].axis("off")

        # Hide unused subplots
        for j in range(n_images, len(axes)):
            axes[j].axis("off")

        plt.suptitle(title, fontsize=14, y=1.02)
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n💾 Saved to: {save_path}")


def main():
    """Run all experiments."""
    print("=" * 60)
    print("  ADVANCED TEXT-TO-IMAGE GENERATION")
    print("  Exploring the Parameters That Shape AI Art")
    print("=" * 60)

    # Initialize generator
    generator = TextToImageAdvanced()

    # Run experiments
    generator.experiment_schedulers()
    generator.experiment_guidance_scale()
    generator.experiment_negative_prompts()
    generator.experiment_seed_variations()
    generator.experiment_step_counts()
    generator.experiment_aspect_ratios()

    print("\n" + "=" * 60)
    print("  ✅ ALL EXPERIMENTS COMPLETE!")
    print("=" * 60)
    print(f"\n📁 Results saved to: {generator.output_dir}")
    print("\n🎓 Key Takeaways:")
    print("   1. Scheduler choice affects style and consistency")
    print("   2. Guidance scale balances creativity vs prompt accuracy")
    print("   3. Negative prompts are essential for quality")
    print("   4. Seeds provide reproducibility and variation control")
    print("   5. 20-30 steps is usually sufficient")
    print("   6. Match aspect ratio to your intended use case")


if __name__ == "__main__":
    main()
