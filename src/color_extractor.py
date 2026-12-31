
import cv2
import numpy as np

from src.color_mapper import get_color_name


def extract_colors(image, k=None, mask=None):

    if image is None or image.size == 0:
        return []

    height, width = image.shape[:2]

    scale = min(1.0, 200 / max(height, width))

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    if mask is not None:

        resized_mask = cv2.resize(
            mask,
            (new_width, new_height),
            interpolation=cv2.INTER_NEAREST
        )

        pixels = resized[resized_mask > 0]

    else:

        pixels = resized.reshape(-1, 3)

    if len(pixels) == 0:
        return []

    # Estimate colour diversity
    if k is None:

        quantized = pixels // 32

        unique_colors = len(
            np.unique(quantized, axis=0)
        )

        if unique_colors < 25:
            k = 4

        elif unique_colors < 80:
            k = 6

        else:
            k = 8

    pixels = np.float32(pixels)

    k = max(1, min(k, len(pixels)))

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.2
    )

    cv2.setRNGSeed(42)

    _, labels, centers = cv2.kmeans(
        pixels,
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS
    )

    centers = np.clip(
        np.rint(centers), 0, 255
    ).astype(np.uint8)

    counts = np.bincount(
        labels.flatten(),
        minlength=k
    )

    color_percentages = {}

    for center, count in zip(centers, counts):

        color_name = get_color_name(center)

        percentage = float(
            count / len(pixels) * 100
        )

        color_percentages[color_name] = (
            color_percentages.get(color_name, 0)
            + percentage
        )

    sorted_colors = sorted(
        color_percentages.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        (color, round(percentage, 2))
        for color, percentage in sorted_colors
        if percentage >= 3
    ]
