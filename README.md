# FLUX.1-dev Character LoRA Training

A complete, battle-tested pipeline for training a character LoRA on **FLUX.1-dev** using [ai-toolkit](https://github.com/ostris/ai-toolkit), with a working configuration validated on an NVIDIA RTX PRO 6000 Blackwell. This README documents the exact environment, the configuration that actually converged, the common failures encountered along the way, and how to run inference with the trained weights.

> Train a LoRA only on subjects you are allowed to: your own likeness, a fully synthetic AI-generated persona, or a subject who has given explicit consent. Do not train likeness models of real people without their consent.

---

## Table of Contents

1. [Hardware & Environment](#hardware--environment)
2. [Why These Versions](#why-these-versions)
3. [Installation](#installation)
4. [HuggingFace Authentication & Fast Downloads](#huggingface-authentication--fast-downloads)
5. [Dataset Preparation](#dataset-preparation)
6. [Captioning Guidelines](#captioning-guidelines)
7. [The Working Config](#the-working-config)
8. [Training](#training)
9. [Inference](#inference)
10. [Troubleshooting](#troubleshooting)
11. [Lessons Learned](#lessons-learned)

---

## Hardware & Environment

This pipeline was validated on the following setup:

| Component | Value |
|-----------|-------|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM, `sm_120`) |
| System RAM | 116 GB |
| CPU | AMD EPYC 9334 |
| OS | Ubuntu (RunPod container) |
| NVIDIA Driver | 580.x (CUDA 13.0) — see note below |
| Python | 3.12 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8 build) |
| Framework | ai-toolkit (ostris) |
| Base model | black-forest-labs/FLUX.1-dev |

It will also run on smaller cards (e.g. 24 GB RTX 3090/A5000) with `quantize: true` and `gradient_checkpointing: true`, at the cost of speed and some quality. The 96 GB card allows full `bf16` training without quantization.

---

## Why These Versions

The RTX PRO 6000 Blackwell uses the **`sm_120` compute capability**, which is **not supported by older PyTorch CUDA builds**. This is the single most important environment detail.

- **PyTorch cu126 builds support only up to `sm_90`** (Hopper / H100 era). On Blackwell they install fine and even report `torch.cuda.is_available() == True`, but throw `CUDA capability sm_120 is not compatible` and fail at compute time.
- **PyTorch cu128 builds include `sm_120` kernels** and work on Blackwell.
- A **driver/CUDA mismatch warning** ("driver too old") may appear if the host driver is 570 (CUDA 12.8) while the wheel expects newer. This can be a *soft* warning — verify with an actual GPU compute test rather than trusting `cuda.is_available()` alone:

```bash
python -c "import torch; x = torch.randn(1000,1000).cuda(); y = (x @ x).sum(); torch.cuda.synchronize(); print('GPU compute works:', y.item())"
```

If that prints a number, real compute works and training will run. If it throws a CUDA kernel error, the driver/wheel combination is genuinely incompatible — use a host with driver **580+** (CUDA 13.0), where `pip install torch ... --index-url .../cu128` works cleanly first try.

---

## Installation

```bash
# 1. Clone ai-toolkit
cd /workspace
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit

# 2. Create an isolated virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install PyTorch with the cu128 build (required for Blackwell sm_120)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 4. Install ai-toolkit requirements
pip3 install -r requirements.txt

# 5. Verify the GPU is actually usable
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import torch; x = torch.randn(1000,1000).cuda(); y = (x @ x).sum(); torch.cuda.synchronize(); print('GPU compute works:', y.item())"
```

Expected output: `2.11.0+cu128 True NVIDIA RTX PRO 6000 Blackwell Server Edition` followed by a numeric result from the compute test.

If `torchaudio` is reported missing when launching training, install it matching your torch version:

```bash
pip install torchaudio --index-url https://download.pytorch.org/whl/cu128
```

---

## HuggingFace Authentication & Fast Downloads

FLUX.1-dev is a **gated** model. You must (a) accept its license and (b) authenticate with a token from the **same account**.

### 1. Accept the license
Visit <https://huggingface.co/black-forest-labs/FLUX.1-dev> while logged in and click **Agree and access repository**. Confirm acceptance at <https://huggingface.co/settings/gated-repos>.

### 2. Create a token
<https://huggingface.co/settings/tokens> → create a **Read** token (`hf_...`).

### 3. Store the token
```bash
echo "HF_TOKEN=hf_your_token_here" > /workspace/ai-toolkit/.env
```

### 4. Point the cache at a large disk
The model download is ~24 GB. Keep it off the small root overlay:
```bash
export HF_HOME=/workspace/hf_cache
mkdir -p /workspace/hf_cache
echo 'export HF_HOME=/workspace/hf_cache' >> ~/.bashrc
```

### 5. Enable fast multithreaded downloads (important)
By default HuggingFace downloads over a **single connection**, which is often throttled (observed as low as ~3.5 MB/s, making the 24 GB pull take hours). `hf_transfer` splits each file into chunks and downloads them in **parallel over many connections**, defeating per-connection throttling:

```bash
pip install hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
echo 'export HF_HUB_ENABLE_HF_TRANSFER=1' >> ~/.bashrc
```

**Note:** `hf_transfer` only helps when the host has spare *total* bandwidth. If the pod's entire uplink is slow, parallel connections just split the same small pipe — in that case, redeploy on a better-connected host. To diagnose:

```bash
# raw pod bandwidth (neutral source)
curl -o /dev/null -w "Speed: %{speed_download} bytes/sec\n" https://speed.cloudflare.com/__down?bytes=104857600
```
Fast here but slow from HF ⇒ `hf_transfer` will help. Slow here too ⇒ switch hosts.

The download is **one-time per pod** — once cached in `/workspace/hf_cache`, subsequent runs start instantly. For repeated pods, put `hf_cache` on a **network volume** to avoid re-downloading.

---

## Dataset Preparation

```
/workspace/flux_project/dataset/
├── image_1.png
├── image_1.txt      # caption for image_1
├── image_2.png
├── image_2.txt
...
```

Guidelines that produced good results:

- **~30–40 images.** 36 varied images worked well and supported long training without overfitting. Smaller sets (15–20) need fewer steps to avoid memorizing.
- **Resolution:** 1024 px on the long edge is the target. Sane aspect ratios (1:1 to 3:4). Avoid extreme slivers (e.g. 3:1) — they distort under aspect-ratio bucketing.
- **Sharp, in-focus images.** Blurry inputs → soft, blurry LoRA outputs.
- **Face prominent in most shots.** Mix close-ups (face well-resolved) with some half/full-body for pose variety, leaning toward face-visible framing.
- **Variety in the controllable features** — different outfits, poses, backgrounds, lighting. Keep any single outfit to a small fraction of the set so the trigger word isolates *identity*, not a recurring outfit.

Verify pairing and the trigger word before training:

```bash
cd /workspace/flux_project/dataset
ls *.png | wc -l ; ls *.txt | wc -l                                   # counts must match
diff <(ls *.png | sed 's/.png//' | sort) <(ls *.txt | sed 's/.txt//' | sort) && echo "NAMES MATCH"
grep -L "YOUR_TRIGGER_WORD" *.txt                                     # must print nothing
```

The `grep -L` check is critical — every caption must contain the exact trigger word used in the config. A mismatch (e.g. a different name in the captions vs. the config) means the trigger learns nothing.

---

## Captioning Guidelines

The trigger word should **absorb identity**; captions describe only the **variable** elements.

**Recommended (clean, phrase-style):**
```
<trigger> wearing a grey three-piece suit with a maroon tie, standing on a stage, dim event background with string lights, full body, looking at camera
```

Principles:
- Start with (or prominently include) the trigger word.
- Describe **clothing, setting, pose, framing, lighting** — things that vary between images.
- Avoid describing **face shape, eyes, nose, complexion, hair, expression/gaze** — the constant identity features the trigger should own.
- Comma-separated phrases, ~35–60 words. Avoid editorial mood language ("radiating confidence", "captivating presence").

**Trigger consistency is the non-negotiable rule.** Caption phrasing should also match the inference/sample-prompt phrasing (e.g. if captions use `A photo of <trigger> ...`, use that at inference too).

> Practical note: in testing, longer training (6000 steps) on a well-varied 36-image set produced strong identity **even with imperfect, verbose captions** — provided the trigger word was consistent everywhere. Clean captions improve flexibility and prompt control, but trigger consistency + adequate training matter most.

---

## The Working Config

Save as `config/character_v1.yml` inside `ai-toolkit`. This is the configuration that converged and produced the best result at **6000 steps**.

```yaml
---
job: extension
config:
  name: "character_v1"
  process:
    - type: 'sd_trainer'
      training_folder: "/workspace/flux_project/output"
      device: cuda:0
      trigger_word: "YOUR_TRIGGER_WORD"
      network:
        type: "lora"
        linear: 16
        linear_alpha: 16
      save:
        dtype: float16
        save_every: 250
        max_step_saves_to_keep: 30      # keep many checkpoints; ~340MB each
        push_to_hub: false
      datasets:
        - folder_path: "/workspace/flux_project/dataset"
          caption_ext: "txt"
          caption_dropout_rate: 0.05
          shuffle_tokens: false
          cache_latents_to_disk: true
          resolution: [ 512, 768, 1024 ]
      train:
        batch_size: 1
        steps: 6000
        gradient_accumulation_steps: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: "flowmatch"
        optimizer: "adamw8bit"
        lr: 1e-4
        ema_config:
          use_ema: true
          ema_decay: 0.99
        dtype: bf16
      model:
        name_or_path: "black-forest-labs/FLUX.1-dev"
        is_flux: true
        quantize: false                 # 96GB VRAM → full bf16. Set true for 24GB cards.
      sample:
        sampler: "flowmatch"
        sample_every: 250
        width: 768
        height: 1024
        prompts:
          - "A photo of YOUR_TRIGGER_WORD wearing a navy suit, standing in a modern office, professional lighting"
          - "A photo of YOUR_TRIGGER_WORD wearing a white shirt, sitting at a cafe, natural daylight"
          - "A photo of YOUR_TRIGGER_WORD wearing a black jacket, city street, cinematic lighting"
          - "A photo of YOUR_TRIGGER_WORD wearing a casual t-shirt, smiling, bright indoor background"
        neg: ""
        seed: 42
        walk_seed: false                # fixed seed → comparable samples across checkpoints
        guidance_scale: 4
        sample_steps: 20
      meta:
        name: "[name]"
        version: '1.0'
```

### Notes on key parameters

| Parameter | Value | Why |
|-----------|-------|-----|
| `linear` / `linear_alpha` | 16 | Good rank for ~30–40 images. Higher (32) risks overfitting on small sets. |
| `lr` | 1e-4 | Worked here at 6000 steps with consistent trigger. If a run's loss plateaus high (~0.37) and never drops, lower to `5e-5`. |
| `steps` | 6000 | Best result on a 36-image varied set. Watch samples; for smaller sets use fewer steps. |
| `quantize` | false | Full bf16 on 96 GB. **Set `true` on 24 GB cards.** |
| `gradient_checkpointing` | true | Reduces VRAM; prevents OOM. |
| `batch_size` | 1 | Batch 4 in full bf16 at 1024 px can OOM even on 96 GB. Use grad accumulation for larger effective batch. |
| `max_step_saves_to_keep` | 30 | So early/mid checkpoints aren't auto-deleted before you can test them. |
| `walk_seed` | false | Same seed every sample → identity convergence is visually comparable across checkpoints. |

> **OOM at higher batch sizes:** if you raise `batch_size` and hit `OOM during training step ... aborting`, set `batch_size: 1` with `gradient_accumulation_steps: 4` (same effective batch, far less memory) and keep `gradient_checkpointing: true`.

---

## Training

Run inside `tmux` so the long run survives disconnects:

```bash
tmux new-session -s flux
# inside tmux:
cd /workspace/ai-toolkit
source venv/bin/activate
export HF_HOME=/workspace/hf_cache
python run.py config/character_v1.yml
```

Detach with `Ctrl+B` then `D`. Reattach with `tmux attach -t flux`.

**Monitor:**
- Sample images appear every 250 steps in `/workspace/flux_project/output/character_v1/samples/`.
- Watch the **loss** — a healthy run trends downward. If it's stuck around ~0.37 and not moving, stop and lower `lr` to `5e-5`.
- Identity typically forms by step 750–1500 and strengthens after. Pick the checkpoint where the face is consistent across all sample prompts while outfits/scenes still vary.

Trained weights are saved as flat `.safetensors` files:
```
/workspace/flux_project/output/character_v1/
├── character_v1.safetensors                 # latest/final
├── character_v1_000005750.safetensors
├── character_v1_000006000.safetensors
├── optimizer.pt                             # only needed to resume training
└── samples/
```

Back up the final `.safetensors` (and a couple of neighbors as insurance) off the pod immediately:
```bash
# on your laptop
scp -P PORT root@IP:/workspace/flux_project/output/character_v1/character_v1.safetensors ./
```
You do **not** need `optimizer.pt` for inference.

---

## Inference

`generate.py`:

```python
import os
os.environ["HF_HUB_OFFLINE"] = "1"            # use cached model, no network/auth needed
os.environ["HF_HOME"] = "/workspace/hf_cache"

import torch
from diffusers import FluxPipeline
from pathlib import Path
import gc

BASE_MODEL = "black-forest-labs/FLUX.1-dev"
LORA_FILE  = "/workspace/flux_project/output/character_v1/character_v1.safetensors"
OUTPUT_DIR = "/workspace/flux_project/generated"
TRIGGER    = "YOUR_TRIGGER_WORD"

PROMPTS = [
    f"A photo of {TRIGGER} wearing a navy blazer, standing outdoors in a park, soft natural daylight",
    f"A photo of {TRIGGER} wearing a white kurta, sitting in a cafe, warm lighting, half body",
    f"A photo of {TRIGGER} wearing a black leather jacket, city street at night, cinematic lighting",
    f"A photo of {TRIGGER} wearing a casual grey t-shirt, smiling, bright indoor background",
]

SETTINGS = {
    "height": 1024,
    "width": 768,
    "num_inference_steps": 28,
    "guidance_scale": 3.0,     # lower (2.5-3.5) reduces "plastic skin"
    "lora_scale": 1.0,         # drop to 0.7-0.8 if identity looks too rigid
}
IMAGES_PER_PROMPT = 2

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

print("Loading FLUX base model...")
pipe = FluxPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)

print(f"Loading LoRA: {LORA_FILE}")
lora_path = Path(LORA_FILE)
pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)

pipe = pipe.to("cuda")          # 96GB card; use enable_sequential_cpu_offload() on small VRAM

counter = 0
for p_idx, prompt in enumerate(PROMPTS):
    print(f"\nPrompt {p_idx+1}/{len(PROMPTS)}: {prompt[:60]}...")
    for v in range(IMAGES_PER_PROMPT):
        gc.collect(); torch.cuda.empty_cache()
        seed = 1000 + counter
        generator = torch.Generator(device="cuda").manual_seed(seed)
        image = pipe(
            prompt=prompt,
            generator=generator,
            joint_attention_kwargs={"scale": SETTINGS["lora_scale"]},
            height=SETTINGS["height"],
            width=SETTINGS["width"],
            num_inference_steps=SETTINGS["num_inference_steps"],
            guidance_scale=SETTINGS["guidance_scale"],
        ).images[0]
        out = Path(OUTPUT_DIR) / f"prompt{p_idx+1}_var{v+1}_seed{seed}.png"
        image.save(str(out)); print(f"  Saved: {out.name}")
        counter += 1

print(f"\nDone. {counter} images in: {OUTPUT_DIR}")
```

Run it:
```bash
cd /workspace/flux_project
source /workspace/ai-toolkit/venv/bin/activate
export HF_HOME=/workspace/hf_cache
python generate.py
```

`HF_HUB_OFFLINE=1` makes it load FLUX from the local cache with **no network call and no auth** — avoiding the `401 Unauthorized` you get if the token isn't present in the session. (If the model isn't cached yet, unset that flag and authenticate first.)

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `config file must have a job key` | YAML missing top-level `job: extension` | Ensure the file starts with `job: extension` then `config:`. |
| `ModuleNotFoundError: No module named 'torchaudio'` | torch installed manually without torchaudio | `pip install torchaudio --index-url .../cu128` |
| `GatedRepoError: 403` (training) | License not accepted, or token/license on different accounts | Accept license at the model page with the same account that owns the token. |
| `401 Unauthorized` (inference) | Token not in the script's session | Set `HF_HUB_OFFLINE=1` to use cache, or export `HF_TOKEN`. |
| `CUDA capability sm_120 is not compatible` | cu126 (or older) torch on Blackwell | Install the **cu128** build. |
| "driver too old" warning | Host driver older than wheel expects | Run the GPU compute test; if it returns a number it works. Otherwise use a driver-580+ host. |
| `OOM during training step ... aborting` | batch/precision too heavy | `batch_size: 1`, `gradient_accumulation_steps: 4`, `gradient_checkpointing: true`. |
| Loss stuck ~0.37, never drops; wrong/generic outputs | `lr` too high and/or trigger-word mismatch | Lower `lr` to `5e-5`; ensure every caption contains the exact trigger word. |
| Adapters stack across checkpoints in a test loop | LoRA not unloaded between loads | Reload a fresh pipeline per checkpoint, or `unload_lora_weights()` between. |
| Download crawls at a few MB/s | Single-connection throttling | Enable `HF_HUB_ENABLE_HF_TRANSFER=1`. |
| Skin looks "plastic" | FLUX characteristic at high guidance | Lower `guidance_scale` to 2.5–3.0; optionally stack a skin-texture LoRA or run a realism img2img pass. |

---

## Lessons Learned

- **Trigger-word consistency is the make-or-break factor.** A mismatch between captions and config means the identity binds to nothing. Verify with `grep -L`.
- **Learning rate matters more than almost anything else for convergence.** `1e-4` can work, but if loss plateaus high, `5e-5` is the reliable fallback.
- **Match the PyTorch CUDA build to the GPU architecture.** Blackwell (`sm_120`) needs cu128+; `cuda.is_available()` returning `True` is not proof — run a real compute test.
- **`hf_transfer` turns multi-hour downloads into minutes** when the bottleneck is per-connection throttling.
- **Keep many checkpoints** (`max_step_saves_to_keep: 30`) so you can pick the best one after the fact instead of losing early ones.
- **Adequate training on varied data can absorb imperfect captions** — but clean, identity-free captions still improve flexibility and prompt control.
- **Back up the final weights off the pod immediately.** Pod storage is ephemeral.

---

## Acknowledgements

- [ai-toolkit](https://github.com/ostris/ai-toolkit) by ostris
- [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) by Black Forest Labs

## License / Usage

FLUX.1-dev is released under a **non-commercial** license — review Black Forest Labs' terms before any commercial use of the base model or its outputs. Only train likeness models on subjects you own or have explicit consent from.