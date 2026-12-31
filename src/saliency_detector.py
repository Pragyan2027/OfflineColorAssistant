
import cv2
import numpy as np


def detect_saliency(image):

    if image is None or image.size == 0:
        return None

    height, width = image.shape[:2]

    # Reduce computation while preserving
    # the original aspect ratio
    scale = min(1.0, 320 / max(height, width))

    resized = cv2.resize(
        image,
        (
            max(1, int(width * scale)),
            max(1, int(height * scale))
        )
    )

    detector = (
        cv2.saliency
        .StaticSaliencySpectralResidual_create()
    )

    success, saliency_map = (
        detector.computeSaliency(resized)
    )

    if not success:
        return None

    saliency_map = np.clip(
        saliency_map * 255, 0, 255
    ).astype(np.uint8)

    saliency_map = cv2.GaussianBlur(
        saliency_map, (5, 5), 0
    )

    return saliency_map


def get_foreground_mask(image):

    saliency_map = detect_saliency(image)

    if saliency_map is None:
        return None

    if np.max(saliency_map) == 0:
        return None

    threshold = max(
        40,
        np.percentile(saliency_map, 75)
    )

    mask = (
        saliency_map >= threshold
    ).astype(np.uint8) * 255

    kernel = np.ones(
        (5, 5), dtype=np.uint8
    )

    # Connect nearby salient regions
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Expand the selected regions slightly
    mask = cv2.dilate(
        mask, kernel, iterations=1
    )

    coverage = (
        np.count_nonzero(mask) / mask.size
    )

    # Reject excessively small or broad masks
    if coverage < 0.05 or coverage > 0.75:
        return None

    height, width = image.shape[:2]

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    return mask
