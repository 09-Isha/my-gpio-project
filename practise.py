from ultralytics import YOLO
from pathlib import Path


model =YOLO("yolo11n.yaml")

yaml_path = str(Path(r"M:\uav\MergedHumanDataset\dataset.yaml"))
print("using yaml:",yaml_path)

model.train(
    data= yaml_path,  # ← your actual folder name
    epochs=100,
    imgsz=320,       # ← increased for UAV/drone small human detection
    batch=8,         # ← reduced because imgsz=320 uses more VRAM
    name="human_detector_v1",
    device=0,
    patience=20,
    plots=True,
    workers=4,
    lr0=0.01,
    lrf=0.001,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    augment=True,
    cache=True
)