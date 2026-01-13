from google import genai
from PIL import Image

# Initialize client (API key should be set in env)

client = genai.Client(api_key="AIzaSyCEQzaRP74_AUyDlWkLV_D57Wz516iaCXU")
# Load images
scene_image = Image.open("vlm_dataset/images/scene.png")          # tabletop / sink image
cup_image = Image.open("vlm_dataset/images/purple_cup.jpeg")       # reference cup

prompt = (
    "Add the purple cup from the reference image onto the tabletop in the scene. "
    "The surface may be a kitchen counter or a sink. "
    "Use the exact same cup from the reference image: do not change its color, shape, or texture. "
    "Place it naturally on a flat surface with realistic scale, lighting, and perspective. "
    "Do not modify anything else in the scene."
)

# Generate edited image
response = client.models.generate_content(
    model="gemini-2.5-flash-image",
    contents=[prompt, scene_image, cup_image],
)

# Save output
for part in response.parts:
    if part.inline_data is not None:
        edited_image = part.as_image()
        edited_image.save("edited_scene.png")
        break
