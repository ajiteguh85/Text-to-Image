# Prompt Engineering Guide for Text-to-Image Generation

Master the art of writing effective prompts to get exactly the images you want.

---

## Table of Contents

1. [Fundamentals](#fundamentals)
2. [Prompt Structure](#prompt-structure)
3. [Style Keywords](#style-keywords)
4. [Quality Modifiers](#quality-modifiers)
5. [Negative Prompts](#negative-prompts)
6. [Common Scenarios](#common-scenarios)
7. [Troubleshooting](#troubleshooting)
8. [Advanced Techniques](#advanced-techniques)

---

## Fundamentals

### How the Model "Sees" Your Prompt

The text encoder processes your prompt word by word (actually, token by token). Understanding this helps write better prompts:

```
Your prompt: "A beautiful sunset over mountains"

Tokenization: ["a", "beautiful", "sunset", "over", "mountains"]

Each token contributes to the final embedding that guides image generation.
```

### Key Principles

1. **Be Specific**: Vague prompts get vague results
2. **Front-Load Important Elements**: Put the most important things first
3. **Use Descriptive Language**: Adjectives matter!
4. **Include Context**: Setting, lighting, mood, style
5. **Quality Keywords**: Tell the model you want high quality

### Good vs Bad Prompts

❌ **Bad**: "A dog"
✅ **Good**: "A golden retriever puppy playing in autumn leaves, warm afternoon sunlight, shallow depth of field, professional pet photography"

❌ **Bad**: "Fantasy scene"
✅ **Good**: "An ancient wizard casting lightning spells in a dark forest, magical blue energy, dramatic lighting, fantasy art style, highly detailed, 4k"

---

## Prompt Structure

### The Formula

```
[Subject] + [Details] + [Setting/Background] + [Style] + [Quality Modifiers]
```

### Breaking It Down

#### 1. Subject (Who/What)
The main focus of your image.

```
Examples:
- "A young woman with red hair"
- "A steampunk robot"
- "A cozy coffee shop"
- "A dragon"
```

#### 2. Details (Attributes)
Specific characteristics of your subject.

```
Examples:
- "wearing a blue Victorian dress with lace details"
- "made of brass and copper gears"
- "with exposed brick walls and vintage furniture"
- "with iridescent scales and golden eyes"
```

#### 3. Setting/Background
Where the scene takes place.

```
Examples:
- "in an enchanted forest at twilight"
- "in a futuristic city with neon lights"
- "on a snowy mountain peak"
- "floating in a starry nebula"
```

#### 4. Style
Artistic style or medium.

```
Examples:
- "oil painting style"
- "anime illustration"
- "photorealistic"
- "watercolor"
- "3D render"
```

#### 5. Quality Modifiers
Technical quality descriptors.

```
Examples:
- "highly detailed"
- "8k resolution"
- "sharp focus"
- "professional photography"
```

### Example: Building a Complete Prompt

```
Subject:     A majestic phoenix
Details:     with golden and crimson feathers, spreading its wings
Setting:     rising from flames against a dark stormy sky
Style:       digital art, fantasy illustration
Quality:     highly detailed, dramatic lighting, trending on artstation

FINAL PROMPT:
"A majestic phoenix with golden and crimson feathers, spreading its wings,
rising from flames against a dark stormy sky, digital art, fantasy
illustration, highly detailed, dramatic lighting, trending on artstation"
```

---

## Style Keywords

### Art Styles

| Style | Keywords |
|-------|----------|
| Realistic | "photorealistic, realistic, lifelike, hyperrealistic" |
| Anime/Manga | "anime style, manga, Studio Ghibli, makoto shinkai" |
| Oil Painting | "oil painting, classical painting, impasto, brushstrokes visible" |
| Watercolor | "watercolor, soft edges, wet-on-wet, color bleeding" |
| Digital Art | "digital art, digital illustration, concept art" |
| 3D | "3D render, octane render, unreal engine, cinema 4D" |
| Pixel Art | "pixel art, 8-bit, retro gaming, sprite" |
| Sketch | "pencil sketch, charcoal drawing, line art" |

### Art Movements

| Movement | Keywords |
|----------|----------|
| Impressionism | "impressionist, monet style, soft brushstrokes" |
| Surrealism | "surrealist, dali style, dreamlike, impossible" |
| Art Nouveau | "art nouveau, alphonse mucha, decorative, organic curves" |
| Art Deco | "art deco, geometric, 1920s, gatsby style" |
| Pop Art | "pop art, andy warhol, bold colors, halftone" |
| Cyberpunk | "cyberpunk, neon, futuristic, dystopian" |
| Steampunk | "steampunk, victorian, brass, gears, clockwork" |

### Famous Artist Styles

```
"in the style of [artist name]"

Examples:
- "in the style of Van Gogh" (swirling brushstrokes)
- "in the style of Monet" (impressionist lighting)
- "greg rutkowski style" (fantasy digital art)
- "artgerm style" (comic book art)
- "studio ghibli style" (anime, Miyazaki)
```

### Photography Styles

| Type | Keywords |
|------|----------|
| Portrait | "portrait photography, headshot, bokeh background" |
| Landscape | "landscape photography, golden hour, nature photography" |
| Street | "street photography, urban, candid, documentary" |
| Product | "product photography, studio lighting, white background" |
| Fashion | "fashion photography, editorial, vogue style" |
| Macro | "macro photography, extreme close-up, detailed" |

---

## Quality Modifiers

### Resolution & Detail

```
High Detail:
- "highly detailed"
- "intricate details"
- "fine details"
- "extremely detailed"

Resolution:
- "4k"
- "8k"
- "high resolution"
- "ultra HD"

Sharpness:
- "sharp focus"
- "crisp"
- "crystal clear"
```

### Lighting

```
Natural Light:
- "golden hour"
- "soft natural lighting"
- "sunlight streaming through"
- "overcast lighting"

Dramatic Light:
- "dramatic lighting"
- "rim lighting"
- "backlit"
- "chiaroscuro"

Studio Light:
- "studio lighting"
- "three-point lighting"
- "softbox lighting"
- "ring light"

Atmospheric:
- "volumetric lighting"
- "god rays"
- "bioluminescent"
- "neon glow"
```

### Camera & Lens Effects

```
Depth of Field:
- "shallow depth of field"
- "bokeh"
- "tilt-shift"
- "deep focus"

Lens Types:
- "wide angle lens"
- "telephoto lens"
- "macro lens"
- "fisheye lens"

Perspectives:
- "bird's eye view"
- "worm's eye view"
- "dutch angle"
- "isometric view"
```

### Platform Markers

These suggest high quality as they reference curated platforms:

```
- "trending on artstation"
- "featured on behance"
- "award-winning"
- "national geographic photo"
- "unreal engine screenshot"
```

---

## Negative Prompts

### What Are Negative Prompts?

Negative prompts tell the model what to AVOID. They're crucial for high-quality outputs.

### Structure

```python
negative_prompt = "[things to avoid], [quality issues], [style issues]"
```

### Essential Negative Prompts

#### For Any Image
```
"ugly, deformed, blurry, low quality, bad anatomy, watermark, text, signature"
```

#### For People/Characters
```
"ugly, deformed, disfigured, bad anatomy, wrong anatomy,
extra limbs, missing limbs, floating limbs, disconnected limbs,
mutation, mutated, extra fingers, missing fingers,
bad hands, bad fingers, cross-eyed, blurry face"
```

#### For Landscapes/Scenes
```
"blurry, low quality, overexposed, underexposed,
oversaturated, ugly, watermark, text, frame, border"
```

#### For Product/Professional
```
"blurry, low quality, amateur, unprofessional,
bad lighting, harsh shadows, noise, grain"
```

### Comprehensive Negative Prompt Template

```
"ugly, deformed, disfigured, blurry, pixelated, low quality,
bad anatomy, bad proportions, extra limbs, missing limbs,
cloned face, gross proportions, malformed, mutated,
watermark, text, signature, logo, banner,
jpeg artifacts, compression artifacts, noise,
out of frame, cropped, worst quality, low resolution,
duplicate, morbid, mutilated, poorly drawn,
extra fingers, fused fingers, too many fingers,
long neck, username, artist name"
```

---

## Common Scenarios

### Portrait Photography

```
Prompt:
"Professional headshot portrait of a [description],
natural soft lighting, shallow depth of field,
neutral background, sharp focus on eyes,
high-end portrait photography, 85mm lens"

Negative:
"blurry, bad lighting, harsh shadows, amateur,
bad skin, blemishes, oversaturated"
```

### Fantasy Character

```
Prompt:
"[Character type] with [features], [clothing/armor],
[pose/action], fantasy setting, dramatic lighting,
highly detailed, digital painting, concept art,
artstation, fantasy illustration"

Negative:
"bad anatomy, extra limbs, ugly, deformed,
amateur, low quality, blurry"
```

### Landscape

```
Prompt:
"[Location/scene type] at [time of day],
[weather/atmosphere], [foreground elements],
landscape photography, golden hour,
professional nature photography, 4k"

Negative:
"blurry, overexposed, oversaturated,
artificial, fake, distorted"
```

### Product Shot

```
Prompt:
"[Product] on [surface/background],
professional product photography,
studio lighting, clean background,
high detail, commercial photography"

Negative:
"blurry, shadows, reflections, noise,
amateur, bad lighting, cluttered"
```

### Anime/Illustration

```
Prompt:
"[Character/scene], anime style,
[artist/studio style], vibrant colors,
detailed background, high quality illustration"

Negative:
"bad anatomy, deformed, blurry,
low quality, western cartoon, 3D"
```

---

## Troubleshooting

### Problem: Image doesn't match prompt

**Solutions:**
1. Increase guidance scale (try 8-12)
2. Make prompt more specific
3. Add negative prompts for unwanted elements
4. Rephrase prompt (sometimes word order matters)

### Problem: Image is blurry

**Solutions:**
1. Add "sharp focus, highly detailed, 4k"
2. Add "blurry" to negative prompt
3. Increase inference steps (try 40-50)

### Problem: Weird anatomy on people

**Solutions:**
1. Add comprehensive anatomy negative prompt
2. Specify pose clearly: "standing straight, facing camera"
3. Try "correct anatomy, proper proportions" in prompt

### Problem: Wrong style

**Solutions:**
1. Be more explicit about style
2. Use artist name or art movement references
3. Add style to negative prompt: "NOT [style], NOT [style]"

### Problem: Text/watermarks appearing

**Solutions:**
1. Add to negative: "text, watermark, signature, logo, words"
2. Use cleaner training data (some models have this issue)

### Problem: Boring/generic results

**Solutions:**
1. Add unique details and specific descriptors
2. Specify unusual angles or compositions
3. Add artistic style references
4. Try lower guidance scale (5-6) for more creativity

---

## Advanced Techniques

### Prompt Weighting

Some interfaces support weighting specific parts of prompts:

```
# Emphasis syntax (varies by interface)
"A (beautiful:1.3) sunset over (mountains:0.8)"

This means:
- "beautiful" is 1.3× more important
- "mountains" is 0.8× less important
```

### Prompt Blending

Combine multiple concepts:

```
"A portrait that is 50% human and 50% robot"
"A landscape combining forest and ocean"
"Art style mixing Van Gogh and Picasso"
```

### Sequential Prompting

Build complex scenes step by step:

```
Step 1: Generate base scene
Step 2: Use img2img to add details
Step 3: Use inpainting for specific areas
```

### Token Position Strategy

Earlier tokens have more influence:

```
More influence: "A red car in a blue city"
    ↓
    Red car is primary, blue city is secondary

Different: "A blue city with a red car"
    ↓
    Blue city is primary, red car is secondary
```

### Style Mixing

Combine multiple art styles:

```
"A portrait in the style of both Van Gogh and Japanese ukiyo-e,
swirling brushstrokes meeting flat color areas"
```

### Aspect Ratio Matching

Match your prompt to your aspect ratio:

```
Portrait (2:3):  Focus on vertical subjects, single characters
Landscape (3:2): Emphasize wide scenes, multiple elements
Square (1:1):   Centered compositions, portraits
Wide (16:9):    Panoramic scenes, environmental shots
```

---

## Prompt Templates

### Character Portrait

```
"[Character description] with [features],
wearing [clothing], [pose/expression],
[setting], [art style],
highly detailed, [lighting type],
[quality modifiers]"
```

### Environment/Scene

```
"[Location type] featuring [key elements],
during [time of day], [weather/atmosphere],
[art style], [mood adjectives],
[quality modifiers], [camera angle]"
```

### Object/Product

```
"[Object] with [materials/textures],
[details and features], [background],
[art style], professional [photography/render],
[lighting], [quality modifiers]"
```

### Concept Art

```
"Concept art of [subject], [design elements],
[color palette], [mood/atmosphere],
digital painting, trending on artstation,
highly detailed, professional illustration"
```

---

## Cheat Sheet

### Quick Quality Boost
```
Add to any prompt:
", highly detailed, 4k, sharp focus, professional"
```

### Quick Style Shifts
```
Realistic: "photorealistic, hyperrealistic, real photo"
Artistic: "digital art, illustration, concept art"
Dramatic: "dramatic lighting, cinematic, epic"
Soft: "soft lighting, dreamy, ethereal"
```

### Universal Negative Prompt
```
"ugly, deformed, blurry, low quality, watermark, text"
```

---

Happy prompting! Remember: experimentation is key. Each model responds differently to prompts, so don't be afraid to iterate and refine your prompts until you get the results you want.
