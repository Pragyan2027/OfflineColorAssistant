from ultralytics import YOLO
from pathlib import Path
import shutil

model = YOLO("yolov8n.pt")

Path("models").mkdir(exist_ok=True)

source = Path(model.ckpt_path)

destination = Path("models/yolov8n.pt")

if source.resolve() != destination.resolve():
    shutil.copy2(source, destination)

print("Model downloaded successfully.")