
import cv2
import numpy as np

from src.color_extractor import extract_colors
from src.relevance import rank_objects
from src.saliency_detector import get_foreground_mask


def format_colors(colors):

    names = [name for name, _ in colors]

    if not names:
        return ""

    if len(names) == 1:
        return names[0]

    return ", ".join(names[:-1]) + " and " + names[-1]


def remove_uniform_background(image):

    height, width = image.shape[:2]

    if height < 10 or width < 10:
        return None

    # Sample image borders
    border_pixels = np.concatenate([
        image[0, :, :],
        image[-1, :, :],
        image[:, 0, :],
        image[:, -1, :]
    ], axis=0)

    background_color = np.median(
        border_pixels, axis=0
    )

    border_distance = np.linalg.norm(
        border_pixels.astype(np.float32)
        - background_color,
        axis=1
    )

    # Apply only when borders are mostly uniform
    uniform_ratio = np.mean(border_distance < 35)

    if uniform_ratio < 0.80:
        return None

    distance = np.linalg.norm(
        image.astype(np.float32)
        - background_color,
        axis=2
    )

    mask = (distance > 40).astype(np.uint8) * 255

    kernel = np.ones((3, 3), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    coverage = (
        np.count_nonzero(mask) / mask.size
    )

    if coverage < 0.03 or coverage > 0.90:
        return None

    return mask


def process_image(image, detector):

    if image is None or image.size == 0:
        return "Unable to read the image."

    height, width = image.shape[:2]

    image_area = height * width

    # Step 1: Lighting analysis
    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    brightness = hsv[:, :, 2]

    mean_brightness = np.mean(brightness)

    bright_percentage = np.mean(
        brightness > 100
    )

    if mean_brightness < 35 and bright_percentage < 0.02:

        return (
            "The lighting is too low to identify "
            "colours reliably. Please try again "
            "in better lighting."
        )

    # Handle monochrome images
    saturation = hsv[:, :, 1]

    if np.mean(saturation < 25) >= 0.95:

        colors = extract_colors(image)

        color_text = format_colors(colors[:5])

        if color_text:

            return (
                f"The monochrome scene contains "
                f"shades of {color_text}."
            )

    # Step 2: Saliency analysis
    try:

        foreground_mask = get_foreground_mask(image)

    except (AttributeError, cv2.error) as error:

        print(f"Saliency unavailable: {error}")

        foreground_mask = None

    # Step 3: Uniform background removal
    background_mask = remove_uniform_background(image)

    # Prefer uniform background removal
    # when a reliable mask is available
    if background_mask is not None:

        foreground_mask = background_mask

    # Step 4: Object detection
    objects = detector.detect_objects(image)

    ranked_objects = rank_objects(
        objects, image.shape
    )

    descriptions = []

    seen_descriptions = set()

    total_salient_pixels = 0

    if foreground_mask is not None:

        total_salient_pixels = np.count_nonzero(
            foreground_mask
        )

    # Step 5: Evaluate relevant objects
    if ranked_objects:

        highest_score = ranked_objects[0]["relevance"]

        for obj in ranked_objects[:3]:

            if obj["confidence"] < 0.45:
                continue

            if obj["relevance"] < highest_score * 0.60:
                continue

            x1, y1, x2, y2 = obj["bbox"]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            area_ratio = (
                (x2 - x1) * (y2 - y1)
            ) / image_area

            if area_ratio < 0.02:
                continue

            label = obj["label"]

            # Avoid irrelevant people in wide scenes
            if label == "person" and area_ratio < 0.20:
                continue

            cropped = image[y1:y2, x1:x2]

            object_mask = None

            # Step 6: Evaluate foreground overlap
            if foreground_mask is not None:

                cropped_mask = foreground_mask[
                    y1:y2, x1:x2
                ]

                salient_pixels = np.count_nonzero(
                    cropped_mask
                )

                coverage = (
                    salient_pixels / cropped_mask.size
                )

                overlap = (
                    salient_pixels
                    / max(total_salient_pixels, 1)
                )

                if overlap < 0.03 and area_ratio < 0.08:
                    continue

                if coverage >= 0.15:

                    object_mask = cropped_mask

            # Step 7: Upper-body analysis
            if label == "person":

                crop_height, crop_width = cropped.shape[:2]

                top = int(crop_height * 0.25)
                bottom = int(crop_height * 0.70)

                left = int(crop_width * 0.20)
                right = int(crop_width * 0.80)

                torso = cropped[
                    top:bottom,
                    left:right
                ]

                if torso.size > 0:

                    cropped = torso

                    if object_mask is not None:

                        object_mask = object_mask[
                            top:bottom,
                            left:right
                        ]

            # Step 8: Extract colours
            colors = extract_colors(
                cropped,
                mask=object_mask
            )

            if not colors and object_mask is not None:

                colors = extract_colors(cropped)

            colors = colors[:5]

            color_text = format_colors(colors)

            if not color_text:
                continue

            # Step 9: Generate cautious descriptions
            if label == "person":

                description = (
                    f"The person's upper-body region "
                    f"contains shades of {color_text}."
                )

            else:

                description = (
                    f"A prominent object contains "
                    f"shades of {color_text}."
                )

            # Prevent duplicate responses
            description_key = (
                description.split("contains")[0]
                if "contains" in description
                else label,
                tuple(sorted(name for name, _ in colors))
            )

            if description_key not in seen_descriptions:

                descriptions.append(description)

                seen_descriptions.add(description_key)

        if descriptions:

            return " ".join(descriptions)

    # Step 10: Foreground fallback
    if foreground_mask is not None:

        colors = extract_colors(
            image,
            mask=foreground_mask
        )

        color_text = format_colors(colors[:5])

        if color_text:

            return (
                f"The prominent regions in the scene "
                f"contain shades of {color_text}."
            )

    # Step 11: Scene fallback
    colors = extract_colors(image)

    color_text = format_colors(colors[:5])

    if color_text:

        return (
            f"The main colours in the scene "
            f"are {color_text}."
        )

    return "Unable to identify colours reliably."
