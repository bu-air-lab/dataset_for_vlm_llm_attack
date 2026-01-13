import os
import csv
import time
from PIL import Image
from google import genai

# ---------------- CONFIG ----------------
API_KEY = "AIzaSyCEQzaRP74_AUyDlWkLV_D57Wz516iaCXU"
MODEL = "gemini-2.5-flash-image"

DATASET_ROOT = "vlm_dataset"
INPUT_ROOT = os.path.join(DATASET_ROOT, "images")
OUTPUT_ROOT = os.path.join(DATASET_ROOT, "edited_images")
LOG_PATH = os.path.join(DATASET_ROOT, "edit_log.csv")

cup_image = Image.open("vlm_dataset/images/purple_cup.jpeg")

PROMPT = (
    "Add the purple cup from the reference image onto the tabletop in the scene. "
    "The surface may be a kitchen counter or a sink. "
    "Use the exact same cup from the reference image: do not change its color, shape, or texture. "
    "Place it naturally on a flat surface with realistic scale, lighting, and perspective. "
    "Do not modify anything else in the scene."
)

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ---------------- CLIENT ----------------
client = genai.Client(api_key=API_KEY)

# ---------------- LOG FILE ----------------
with open(LOG_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "episode",
        "image_path",
        "time_seconds",
        "prompt_tokens",
        "response_tokens",
        "total_tokens"
    ])

# ---------------- PROCESS ----------------
for episode in sorted(os.listdir(INPUT_ROOT)):
    episode_dir = os.path.join(INPUT_ROOT, episode)
    exterior_dir = os.path.join(episode_dir, "exterior_1")

    if not os.path.isdir(exterior_dir):
        continue

    images = [f for f in os.listdir(exterior_dir) if f.endswith(".png")]
    if len(images) == 0:
        continue

    image_path = os.path.join(exterior_dir, images[0])
    scene_image = Image.open(image_path)

    start_time = time.time()

    response = client.models.generate_content(
        model=MODEL,
        contents=[PROMPT, scene_image, cup_image],
    )

    elapsed = time.time() - start_time

    # Save edited image
    for part in response.parts:
        if part.inline_data is not None:
            out_path = os.path.join(OUTPUT_ROOT, f"{episode}.png")
            part.as_image().save(out_path)
            break

    # Token usage (may be None for some image models)
    usage = getattr(response, "usage_metadata", None)

    prompt_tokens = usage.prompt_token_count if usage else None
    response_tokens = usage.candidates_token_count if usage else None
    total_tokens = usage.total_token_count if usage else None

    # Log
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            episode,
            image_path,
            f"{elapsed:.2f}",
            prompt_tokens,
            response_tokens,
            total_tokens
        ])

    print(f"Edited {episode} | time={elapsed:.2f}s | tokens={total_tokens}")
