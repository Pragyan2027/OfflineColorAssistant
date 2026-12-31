
from pathlib import Path
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path=None):

        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[1]
                / "models"
                / "yolov8n.pt"
            )

        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                "Local YOLO model not found. "
                "Run download_model.py first."
            )

        self.model = YOLO(str(model_path))

    def detect_objects(self, image):

        results = self.model.predict(
            source=image,
            conf=0.35,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        objects = []

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                class_id = int(box.cls[0].item())

                confidence = float(
                    box.conf[0].item()
                )

                label = result.names[class_id]

                objects.append({
                    "label": label,
                    "confidence": confidence,
                    "bbox": (x1, y1, x2, y2)
                })

        return objects
