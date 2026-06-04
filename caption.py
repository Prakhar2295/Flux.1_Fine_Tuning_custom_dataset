import os
from google import genai
from google.genai import types

# -----------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------
# 1. Paste your clean API key generated from aistudio.google.com
GEMINI_API_KEY = ""  

# 2. Path to the folder on your laptop holding your 15 clips
VIDEO_DIR = "train_dhanush" 

# PROMPT = """
# You are an expert AI video dataset engineer preparing training captions for a 
# HunyuanVideo CHARACTER LoRA. Training captions follow strict rules that differ 
# from normal descriptive captioning. Analyze the uploaded video clip and produce 
# ONE caption.

# CRITICAL RULES (these directly affect LoRA quality):

# 1. TRIGGER WORD: Start the caption with the exact token "trip22ragha" followed 
#    immediately by what she is WEARING — never by a description of who she is. 
#    Correct start: "trip22ragha, wearing a..." 
#    Forbidden start: "trip22ragha is a woman with..."

# 2. NEVER DESCRIBE IDENTITY. The trigger token owns her identity. Do NOT mention 
#    hair color/length/texture, face, eyes, lips, teeth, skin tone, ethnicity, or 
#    facial expressions, and do NOT use beauty adjectives (beautiful, elegant, 
#    stunning, graceful). Describing these in words weakens the trigger.

# 3. DESCRIBE ONLY VARIABLE ELEMENTS, in this order:
#    trigger → outfit → accessories → setting/background → lighting → 
#    framing (close-up / half-body / full-body) → camera (static / pan / track) → 
#    motion (what physically moves in the clip).

# 4. MOTION: Since you can see the full video, state the actual movement plainly 
#    (e.g. "turning toward camera", "walking forward, hair swaying", "slowly 
#    raising one hand"). One concise motion phrase — do NOT itemize micro-movements 
#    like blinking or breathing.

# 5. LENGTH: 35-55 words maximum. Compact comma-separated phrases, NOT narrative 
#    prose. Do not write "she begins by..." or "as the video progresses...".

# 6. OUTPUT: Return ONLY the raw caption string. No preamble, no quotes, no labels.

# EXAMPLE OF A CORRECT CAPTION:
# trip22ragha, wearing a fitted emerald green sleeveless square-neck midi dress, 
# gold watch and thin necklace, standing by an ornate sunlit window in a warm-lit 
# room, vertical half-body framing, static camera, pivoting from looking out the 
# window to turning toward camera
# """
PROMPT = """Please write a caption for this image in 40-50 words.Please do not mention any person's name."""

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp', '.gif')

MIME_TYPES = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.webp': 'image/webp',
    '.gif': 'image/gif',
}

def run_developer_pipeline():
    if not os.path.exists(VIDEO_DIR):
        print(f"📁 Creating local image directory at {VIDEO_DIR}. Drop your photos inside!")
        os.makedirs(VIDEO_DIR)
        return

    image_files = sorted([f for f in os.listdir(VIDEO_DIR) if f.lower().endswith(IMAGE_EXTENSIONS)])

    if not image_files:
        print(f"📭 No image files found in {VIDEO_DIR}. Please add your photos.")
        return

    print("🔑 Initializing Gemini Developer Client via AI Studio Token...")
    client = genai.Client(api_key=GEMINI_API_KEY)
    print("\n🚀 Connected successfully! Starting caption generation...\n")

    for image_name in image_files:
        image_path = os.path.join(VIDEO_DIR, image_name)
        txt_path = os.path.splitext(image_path)[0] + ".txt"

        if os.path.exists(txt_path):
            print(f"⏩ Skipping {image_name} (.txt already exists)")
            continue

        ext = os.path.splitext(image_name)[1].lower()
        mime_type = MIME_TYPES.get(ext, 'image/jpeg')

        print(f"🧠 Captioning {image_name}...")
        with open(image_path, "rb") as f:
            image_data = f.read()

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                types.Part.from_bytes(data=image_data, mime_type=mime_type),
                PROMPT,
            ]
        )

        caption = f"A photo of Dhanu229578 {response.text.strip()}"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(caption)

        print(f"💾 Saved caption for {image_name}!")
        print(f"📝 Text: \"{caption}\"\n")

if __name__ == "__main__":
    run_developer_pipeline()