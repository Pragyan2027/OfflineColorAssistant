
import cv2
import argparse

from pathlib import Path
from src.saliency_detector import get_foreground_mask
from src.color_extractor import extract_colors


parser = argparse.ArgumentParser()

parser.add_argument("--image", required=True)

args = parser.parse_args()

image = cv2.imread(args.image)

if image is None:
    print("Unable to read image.")
    exit()

mask = get_foreground_mask(image)

print("\nScene colours:")

print(extract_colors(image))

if mask is None:
    print("No reliable foreground mask generated.")
    exit()

print("\nForeground colours:")

print(extract_colors(image, mask=mask))

foreground = cv2.bitwise_and(
    image,
    image,
    mask=mask
)

Path("results").mkdir(exist_ok=True)

name = Path(args.image).stem

cv2.imwrite(
    f"results/{name}_mask.jpg",
    mask
)

cv2.imwrite(
    f"results/{name}_foreground.jpg",
    foreground
)

print("\nForeground image saved.")
