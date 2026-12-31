
import cv2
import argparse

from pathlib import Path
from src.saliency_detector import detect_saliency


parser = argparse.ArgumentParser()

parser.add_argument(
    "--image",
    required=True
)

args = parser.parse_args()

image = cv2.imread(args.image)

if image is None:
    print("Unable to read image.")
    exit()

saliency_map = detect_saliency(image)

if saliency_map is None:
    print("Saliency detection failed.")
    exit()

height, width = image.shape[:2]

saliency_map = cv2.resize(
    saliency_map, (width, height)
)

heatmap = cv2.applyColorMap(
    saliency_map,
    cv2.COLORMAP_JET
)

overlay = cv2.addWeighted(
    image, 0.6,
    heatmap, 0.4,
    0
)

Path("results").mkdir(exist_ok=True)

name = Path(args.image).stem

cv2.imwrite(
    f"results/{name}_saliency.jpg",
    saliency_map
)

cv2.imwrite(
    f"results/{name}_heatmap.jpg",
    overlay
)

print("Saliency map saved.")
print("Heatmap saved.")

