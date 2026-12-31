
import cv2

from src.object_detector import ObjectDetector


detector = ObjectDetector()

image = cv2.imread("test_images/test6.jpeg")

if image is None:
    print("Unable to read image.")
    exit()

objects = detector.detect_objects(image)

if not objects:
    print("No recognizable objects detected.")

for obj in objects:

    print(
        f"Object: {obj['label']}, "
        f"Confidence: {obj['confidence']:.2f}, "
        f"Bounding box: {obj['bbox']}"
    )

    x1, y1, x2, y2 = obj["bbox"]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        obj["label"],
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

cv2.imwrite("results/detection_test.jpg", image)

print("Detection image saved.")
