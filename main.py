"""
V.E.D.A.S. Main Orchestrator
Multi-threaded execution pipeline for edge-AI tactical surveillance
"""

import time
import threading
from pathlib import Path
import cv2
import numpy as np
import yaml
from src.perception.detector import TacticalDetector
from src.perception.tracker import MultiTargetTracker
from src.navigation.odometry import VisualOdometer
from src.ui.dashboard import TacticalDashboard


class VEDASPipeline:
    """Multi-threaded VEDAS execution orchestrator"""
    
    def __init__(self, config_path="config/settings.yaml", skip_detector=False):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.detector = None
        if not skip_detector:
            try:
                model_path = self.config['yolo']['model_path']
                engine_path = self.config['yolo'].get('engine_path', None)
                if Path(model_path).exists():
                    self.detector = TacticalDetector(
                        model_path=model_path,
                        engine_path=engine_path,
                        conf_threshold=self.config['yolo']['confidence_threshold'],
                        iou_threshold=self.config['yolo']['iou_threshold']
                    )
            except:
                pass
        
        self.tracker = MultiTargetTracker(
            max_age=self.config['tracking']['max_age'],
            min_hits=self.config['tracking']['min_hits'],
            iou_threshold=self.config['tracking']['iou_threshold']
        )
        
        self.odometer = VisualOdometer(
            lk_window_size=self.config['optical_flow']['lk_window_size'],
            max_pyramid_level=self.config['optical_flow']['max_pyramid_level'],
            max_corners=self.config['optical_flow']['max_corners']
        )
        
        self.dashboard = TacticalDashboard()
        self.running = False
        self.frame_count = 0
        self.start_time = None
    
    def process_frame(self, frame):
        """
        Process single frame through detection/tracking/odometry pipeline
        """
        # Detection
        detections = self.detector.detect(frame) if self.detector else []
        
        # Tracking
        confirmed_tracks = self.tracker.update(detections)
        
        # Visual odometry
        position, velocity = self.odometer.update_position(frame)
        
        return detections, confirmed_tracks, position, velocity
    
    def process_video(self, video_source=0, display=True, output_video=None):
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        writer = None
        if output_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
        
        self.running = True
        self.start_time = time.time()
        self.frame_count = 0
        
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                detections, tracks, position, velocity = self.process_frame(frame)
                
                if display:
                    display_frame = frame.copy()
                    display_frame = self.dashboard.draw_detections(display_frame, detections)
                    display_frame = self.dashboard.draw_tracks(display_frame, tracks)
                    display_frame = self.dashboard.draw_odometry(display_frame, position, velocity, scale=0.1)
                    
                    elapsed = time.time() - self.start_time
                    current_fps = self.frame_count / elapsed if elapsed > 0 else 0
                    display_frame = self.dashboard.draw_stats(
                        display_frame, current_fps, len(detections), len(tracks)
                    )
                    
                    key = self.dashboard.display_frame(display_frame, wait_ms=1)
                    if key == ord('q'):
                        break
                
                if writer:
                    writer.write(display_frame)
                
                self.frame_count += 1
        
        finally:
            self.running = False
            cap.release()
            if writer:
                writer.release()
            self.dashboard.close()


def main():
    """Entry point for VEDAS system"""
    
    logger.info("╔════════════════════════════════════════════════════════╗")
    logger.info("║  V.E.D.A.S. - Visual Edge-computing Drone for         ║")
    logger.info("║            Autonomous Surveillance                     ║")
    logger.info("║  GPS-Denied Edge-AI Tactical Surveillance Payload      ║")
    logger.info("╚════════════════════════════════════════════════════════╝")
    
    # Verify heavy dependencies
    missing = []
    if not _CV_AVAILABLE:
        missing.append('opencv-python, numpy')
    if not _YAML_AVAILABLE:
        missing.append('PyYAML')
    if missing:
        logger.error(f"[VEDAS ERROR] Missing required packages: {', '.join(missing)}")
        logger.error("Recommended steps:")
        logger.error(" 1. Install Python 3.10 or 3.11 and create a venv")
        logger.error(" 2. Activate venv and run: pip install -r requirements.txt")
        logger.error(" 3. Re-run with the venv's python executable")
        return

    # Initialize pipeline
    pipeline = VEDASPipeline(config_path="config/settings.yaml")
    
    # Process video from camera (default: 0) or file
    # For testing: pipeline.process_video(video_source="data/samples/test_flight.mp4")
    
    logger.info("[VEDAS] Ready for deployment. Awaiting input...")
    logger.info("[VEDAS] Press 'q' during playback to exit")
    
    # Example: Process from webcam
    pipeline.process_video(video_source=0, display=True)


if __name__ == "__main__":
    main()
