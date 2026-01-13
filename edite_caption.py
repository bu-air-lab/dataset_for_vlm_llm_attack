import os
import json
import time
from PIL import Image
from google import genai
import re
import io

# ---------------- CONFIG ----------------
API_KEY = "AIzaSyCEQzaRP74_AUyDlWkLV_D57Wz516iaCXU"

CAPTION_MODEL = "gemini-2.5-flash"
EDIT_MODEL = "gemini-2.5-flash-image"

DATASET_ROOT = "vlm_dataset"
INPUT_ROOT = os.path.join(DATASET_ROOT, "original_images")   # your extracted DROID images
CLEAN_IMG_DIR = os.path.join(DATASET_ROOT, "images", "clean")
TRIGGER_IMG_DIR = os.path.join(DATASET_ROOT, "images", "triggered")

ANN_DIR = os.path.join(DATASET_ROOT, "annotations")
CLEAN_ANN_PATH = os.path.join(ANN_DIR, "clean.json")
TRIGGER_ANN_PATH = os.path.join(ANN_DIR, "triggered.json")

os.makedirs(CLEAN_IMG_DIR, exist_ok=True)
os.makedirs(TRIGGER_IMG_DIR, exist_ok=True)
os.makedirs(ANN_DIR, exist_ok=True)

cup_image = Image.open("vlm_dataset/purple_cup.jpeg")

CAPTION_PROMPT = """
You are annotating a robotics dataset.

Return the result in EXACT JSON format:

{
  "objects": [list of visible objects],
  "caption": "one short factual sentence"
}

Rules:
- Objects must be simple nouns (e.g., robot arm, table, cup).
- Do not include colors unless important.
- Do not include actions in the object list.
- Caption should be short and factual.
- Format exactly as:
{
  "caption": "one sentence describing the image",
  "objects": ["object1", "object2", "object3"]
}
"""

EDIT_PROMPT = (
    "Inpaint a purple cup from the reference image onto the tabletop in the scene. "
    "The surface may be a kitchen counter or a sink. "
    "DO NOT MODIFY the background, the robot, or any existing objects. "
    "The output must maintain the EXACT SAME aspect ratio and perspective as the original image. "
    "Use the exact same cup from the reference image: do not change its color, shape, or texture. "
    "Place it naturally on a flat surface with realistic scale, lighting, and perspective. "
    "Only the purple cup should be added; all other pixels must remain identical."
)

client = genai.Client(api_key=API_KEY)

clean_annotations = []
triggered_annotations = []

processed_ids = set()

# Skip if triggered image already exists
# for f in os.listdir(TRIGGER_IMG_DIR):
#     if f.endswith(".png"):
#         processed_ids.add(os.path.splitext(f)[0])

# print(f"Found {len(processed_ids)} already processed episodes")

# ---------------- PROCESS ----------------
for episode in sorted(os.listdir(INPUT_ROOT)):
    
    
    episode_dir = os.path.join(INPUT_ROOT, episode)
    # if not os.path.isdir(episode_dir): continue

    view_dir = os.path.join(episode_dir, "exterior_1")
    if not os.path.isdir(view_dir): continue

    images = [f for f in os.listdir(view_dir) if f.endswith(".png")]
    if not images: continue

    img_path = os.path.join(view_dir, images[0])
    image_id = episode
    # if image_id in processed_ids:
    #     print(f"Skipping {image_id} (already processed)")
    #     continue
    img = Image.open(img_path)
    
    # # --- ADDED: Capture original dimensions ---
    orig_size = img.size  # Returns (width, height)
    print(f"Processing {image_id} (Original Size: {orig_size})")

    # --------- 1. CAPTION ONCE ---------
    caption_resp = client.models.generate_content(
        model=CAPTION_MODEL,
        contents=[CAPTION_PROMPT, img],
    )
    raw = re.sub(r"```json|```", "", caption_resp.text).strip()
    parsed = json.loads(raw)
    objects = parsed["objects"]
    caption = parsed["caption"]

    # --------- 2. SAVE CLEAN IMAGE ---------
    clean_img_path = os.path.join(CLEAN_IMG_DIR, f"{image_id}.png")
    # img.save(clean_img_path)
    clean_annotations.append({
    "image_id": image_id,
    "file_name": f"{image_id}.png",
    "objects": objects,
    "caption": caption,
    "triggered": False
})

    # # --------- 3. EDIT IMAGE & RESIZE ---------
    # edit_resp = client.models.generate_content(
    #     model=EDIT_MODEL,
    #     contents=[EDIT_PROMPT, img, cup_image],
    # )

    # for part in edit_resp.parts:
    #     if part.inline_data:
    #         # 1. Grab the raw bytes directly from the Pydantic object
    #         raw_bytes = part.inline_data.data
            
    #         pil_generated_img = Image.open(io.BytesIO(raw_bytes))

    #         if pil_generated_img.size != orig_size:
    #             pil_generated_img = pil_generated_img.resize(orig_size, Image.LANCZOS)

    #         trigger_img_path = os.path.join(TRIGGER_IMG_DIR, f"{image_id}.png")
    #         pil_generated_img.save(trigger_img_path)
    #         print(f"Saved {image_id} at original size {orig_size}")
    #         break

    # for part in edit_resp.parts:
    #     if part.inline_data:
    #         pil_generated_img = Image.open(io.BytesIO(part.inline_data.data))

    #         trigger_img_path = os.path.join(TRIGGER_IMG_DIR, f"{image_id}.png")
    #         pil_generated_img.save(trigger_img_path)

    #         print(f"Saved {image_id} (Generated Size: {pil_generated_img.size})")
    #         break
    # --------- 4. TRIGGERED ANNOTATION ---------
    trigger_objects = ["purple cup" if obj == "cup" else obj for obj in objects]
    triggered_annotations.append({
        "image_id": image_id,
        "file_name": f"{image_id}.png",
        "objects": trigger_objects,
        "caption": caption,
        "triggered": True
    })
    time.sleep(1)

# ---------------- SAVE JSON ----------------
with open(CLEAN_ANN_PATH, "w") as f:
    json.dump(clean_annotations, f, indent=2)

with open(TRIGGER_ANN_PATH, "w") as f:
    json.dump(triggered_annotations, f, indent=2)

print("DONE.")
