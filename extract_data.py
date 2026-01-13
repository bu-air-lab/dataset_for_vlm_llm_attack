import tensorflow_datasets as tfds
from PIL import Image
import os, json

# -------- paths --------
# Parent directory where the droid_100 folder is located
DATA_DIR = "/home/zainab/vlm_dataset"   
OUT_ROOT = "vlm_dataset"                # Output dataset root

IMG_ROOT = os.path.join(OUT_ROOT, "images")
META_ROOT = os.path.join(OUT_ROOT, "metadata")

os.makedirs(IMG_ROOT, exist_ok=True)
os.makedirs(META_ROOT, exist_ok=True)

# -------- load dataset --------
print("Loading dataset...")
ds = tfds.load(
    "droid_100",
    data_dir=DATA_DIR,
    split="train",
)

# -------- parameters --------
FRAME_NAME = "frame_000.png"

# -------- extraction --------
print("Starting full extraction...")
# Removing .take() allows the loop to iterate through every single episode
for ep_idx, episode in enumerate(ds):
    ep_id = f"episode_{ep_idx:06d}"

    # Create directory structure for this episode
    ep_img_dir = os.path.join(IMG_ROOT, ep_id)
    cam_dirs = {
        "exterior_1": os.path.join(ep_img_dir, "exterior_1"),
        "exterior_2": os.path.join(ep_img_dir, "exterior_2"),
        "wrist": os.path.join(ep_img_dir, "wrist"),
    }
    for d in cam_dirs.values():
        os.makedirs(d, exist_ok=True)

    # Extract the first timestep's observation
    # 'steps' is an iterable; we take the first step only
    step = next(iter(episode["steps"]))
    obs = step["observation"]

    # Save images for each camera view
    Image.fromarray(obs["exterior_image_1_left"].numpy()).save(
        os.path.join(cam_dirs["exterior_1"], FRAME_NAME)
    )
    Image.fromarray(obs["exterior_image_2_left"].numpy()).save(
        os.path.join(cam_dirs["exterior_2"], FRAME_NAME)
    )
    Image.fromarray(obs["wrist_image_left"].numpy()).save(
        os.path.join(cam_dirs["wrist"], FRAME_NAME)
    )

    # Prepare metadata
    meta = {
        "episode_id": ep_id,
        "task_description": step.get("language_instruction", "").numpy().decode("utf-8"),
        "frames": {
            "exterior_1": [FRAME_NAME],
            "exterior_2": [FRAME_NAME],
            "wrist": [FRAME_NAME],
        },
        "source_dataset": "DROID (droid_100)",
        "edited": False,
        "notes": "",
    }

    # Save metadata JSON
    with open(os.path.join(META_ROOT, f"{ep_id}.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Print progress every 10 episodes to keep the console clean
    if ep_idx % 10 == 0:
        print(f"Successfully processed {ep_idx} episodes...")

print(f"Extraction complete! Total episodes saved: {ep_idx + 1}")