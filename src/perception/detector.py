"""YOLOv8 Detection Wrapper"""
import numpy as np
from pathlib import Path


class TacticalDetector:
    def __init__(self, model_path, engine_path=None, conf_threshold=0.5, iou_threshold=0.45):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        try:
            from ultralytics import YOLO
            if engine_path and Path(engine_path).exists():
                self.model = YOLO(engine_path)
                self.backend = "tensorrt"
            else:
                self.model = YOLO(model_path)
                self.backend = "pytorch"
        except ImportError:
            raise
    
    def detect(self, frame):
        results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold)[0]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = results.names[cls_id]
            detections.append({
                'bbox': [x1, y1, x2, y2],
                'conf': conf,
                'class_id': cls_id,
                'class_name': cls_name
            })
        return detections
    
    def detect_batch(self, frames):
        results = self.model(frames, conf=self.conf_threshold, iou=self.iou_threshold)
        batch_detections = []
        for result in results:
            frame_detections = []
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = result.names[cls_id]
                frame_detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'conf': conf,
                    'class_id': cls_id,
                    'class_name': cls_name
                })
            batch_detections.append(frame_detections)
        return batch_detections
