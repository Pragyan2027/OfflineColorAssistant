
import cv2
import numpy as np

from src.color_extractor import extract_colors
from src.relevance import rank_objects


def format_colors(colors):

    names = [name for name, _ in colors]

    if not names:
        return ""

    if len(names) == 1:
        return names[0]

    return ", ".join(names[:-1]) + " and " + names[-1]


def process_image(image, detector):

    if image is None or image.size == 0:
        return "Unable to read the image."

    # Check lighting conditions
    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    brightness = np.mean(hsv[:, :, 2])

    if brightness < 35:
        return (
            "The lighting is too low to identify "
            "colours reliably. Please try again "
            "in better lighting."
        )

    # Detect and rank objects
    objects = detector.detect_objects(image)

    ranked_objects = rank_objects(
        objects, image.shape
    )

    descriptions = []

    if ranked_objects:

        highest_score = ranked_objects[0]["relevance"]

        for obj in ranked_objects[:3]:

            # Ignore less relevant detections
            if obj["relevance"] < highest_score * 0.65:
                continue

            x1, y1, x2, y2 = obj["bbox"]

            cropped = image[y1:y2, x1:x2]

            if cropped.size == 0:
                continue

            colors = extract_colors(cropped)

            # Keep the three most prominent colours
            colors = colors[:3]

            color_text = format_colors(colors)

            if not color_text:
                continue

            label = obj["label"]

            if label == "person":
                description = (
                    f"A person has visible shades "
                    f"of {color_text}."
                )
            else:
                description = (
                    f"The {label} appears "
                    f"{color_text}."
                )

            descriptions.append(description)

        if descriptions:
            return " ".join(descriptions)

    # Fallback: scene-level colour analysis
    colors = extract_colors(image)

    color_text = format_colors(colors[:4])

    if color_text:
        return (
            f"The main colours in the scene "
            f"are {color_text}."
        )

    return "Unable to identify colours reliably."
