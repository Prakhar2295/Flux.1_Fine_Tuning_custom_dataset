import os
import shutil
from PIL import Image

SOURCE_FOLDER = "/Users/prakhar/Projects/Ai influencer/Dhanush"
OUTPUT_FOLDER = "/Users/prakhar/Projects/Ai influencer/train_dhanush"
MAX_DIM = 1024
TARGET_SHORT = 768
SUPPORTED = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff')


def process_image(img):
    orig_w, orig_h = img.size

    # Primary: proportional scale so longest edge = 1024, align to 16x VAE grid
    scale = MAX_DIM / max(orig_w, orig_h)
    new_w = (int(orig_w * scale) // 16) * 16
    new_h = (int(orig_h * scale) // 16) * 16
    new_w, new_h = max(new_w, 16), max(new_h, 16)

    if min(new_w, new_h) >= TARGET_SHORT:
        return img.resize((new_w, new_h), Image.Resampling.LANCZOS), "proportional", new_w, new_h

    # Fallback: scale short edge to 768, center-crop long edge to 1024
    if orig_h >= orig_w:
        # Portrait: scale width to 768, center-crop height to 1024
        sc = TARGET_SHORT / orig_w
        scaled = img.resize((TARGET_SHORT, int(orig_h * sc)), Image.Resampling.LANCZOS)
        top = (scaled.height - MAX_DIM) // 2
        return scaled.crop((0, top, TARGET_SHORT, top + MAX_DIM)), "center-crop", TARGET_SHORT, MAX_DIM
    else:
        # Landscape: scale height to 768, center-crop width to 1024
        sc = TARGET_SHORT / orig_h
        scaled = img.resize((int(orig_w * sc), TARGET_SHORT), Image.Resampling.LANCZOS)
        left = (scaled.width - MAX_DIM) // 2
        return scaled.crop((left, 0, left + MAX_DIM, TARGET_SHORT)), "center-crop", MAX_DIM, TARGET_SHORT


# Clear and recreate output folder
if os.path.exists(OUTPUT_FOLDER):
    shutil.rmtree(OUTPUT_FOLDER)
os.makedirs(OUTPUT_FOLDER)

files = sorted(f for f in os.listdir(SOURCE_FOLDER) if f.lower().endswith(SUPPORTED))

counter = 1
proportional_count = 0
crop_count = 0

for filename in files:
    src_path = os.path.join(SOURCE_FOLDER, filename)
    try:
        with Image.open(src_path) as img:
            orig_w, orig_h = img.size
            result, mode, out_w, out_h = process_image(img.convert("RGB"))

            out_name = f"image_{counter}.png"
            result.save(os.path.join(OUTPUT_FOLDER, out_name), format="PNG")

            tag = "CROP" if mode == "center-crop" else "KEEP"
            print(f"{tag}  {filename} | {orig_w}x{orig_h} → {out_w}x{out_h}  →  {out_name}")

            if mode == "center-crop":
                crop_count += 1
            else:
                proportional_count += 1
            counter += 1

    except Exception as e:
        print(f"ERROR {filename}: {e}")

print(f"\n{'—'*60}")
print(f"Total saved : {counter - 1} images  →  {OUTPUT_FOLDER}")
print(f"Proportional: {proportional_count}  |  Center-cropped: {crop_count}")
