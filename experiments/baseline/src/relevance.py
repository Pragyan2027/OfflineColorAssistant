
import math


def rank_objects(objects, image_shape):

    height, width = image_shape[:2]

    image_area = width * height

    image_cx = width / 2
    image_cy = height / 2

    max_distance = math.hypot(
        image_cx, image_cy
    )

    ranked = []

    for obj in objects:

        x1, y1, x2, y2 = obj["bbox"]

        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))

        area = max(0, x2 - x1) * max(0, y2 - y1)

        area_ratio = area / image_area

        # Ignore very small distant objects
        if area_ratio < 0.01:
            continue

        object_cx = (x1 + x2) / 2
        object_cy = (y1 + y2) / 2

        distance = math.hypot(
            object_cx - image_cx,
            object_cy - image_cy
        )

        centrality = max(
            0, 1 - distance / max_distance
        )

        size_score = min(
            area_ratio / 0.25, 1.0
        )

        relevance = (
            0.5 * size_score
            + 0.3 * centrality
            + 0.2 * obj["confidence"]
        )

        ranked.append({
            **obj,
            "bbox": (x1, y1, x2, y2),
            "area_ratio": area_ratio,
            "relevance": relevance
        })

    return sorted(
        ranked,
        key=lambda x: x["relevance"],
        reverse=True
    )
