import cv2
import numpy as np

from src.color_mapper import get_color_name


def extract_colors(image, k=5):

    if image is None or image.size == 0:
        return []

    # Reduce computational cost
    resized = cv2.resize(
        image,
        (150, 150),
        interpolation=cv2.INTER_AREA
    )

    # Convert image into a list of pixels
    pixels = resized.reshape(-1, 3)
    pixels = np.float32(pixels)

    # K-means stopping criteria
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

    total_pixels = len(pixels)

    color_percentages = {}

    for center, count in zip(centers, counts):

        color_name = get_color_name(center)

        percentage = (
            count / total_pixels
        ) * 100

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
