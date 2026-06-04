"""
Tactical Dashboard Interface
Real-time visualization for detections and odometry
"""
import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class TacticalDashboard:
    """Real-time visualization of detections and odometry"""
    
    def __init__(self, window_name="V.E.D.A.S. Tactical Display"):
        self.window_name = window_name
        self.frame_buffer = None
    
    def draw_detections(self, frame, detections, color=(0, 255, 0), thickness=2):
        """Draw detection bounding boxes on frame"""
        display_frame = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            conf = det['conf']
            label = f"{det['class_name']} {conf:.2f}"
            
            # Draw bounding box
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(
                display_frame,
                (x1, y1 - label_size[1] - 4),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                display_frame, label,
                (x1, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1
            )
        
        return display_frame
    
    def draw_tracks(self, frame, tracks, color=(255, 0, 0), thickness=2):
        """Draw tracked object trails"""
        display_frame = frame.copy()
        
        for track in tracks:
            trajectory = track.get_trajectory()
            
            if len(trajectory) > 1:
                # Draw trajectory line
                for i in range(len(trajectory) - 1):
                    pt1 = tuple(map(int, trajectory[i][:2]))
                    pt2 = tuple(map(int, trajectory[i+1][:2]))
                    cv2.line(display_frame, pt1, pt2, color, thickness)
            
            # Draw current bbox and track ID
            current_bbox = track.get_current_bbox()
            if current_bbox is not None:
                x1, y1, x2, y2 = [int(v) for v in current_bbox]
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)
                
                track_label = f"ID:{track.track_id} {track.class_name}"
                cv2.putText(
                    display_frame, track_label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2
                )
        
        return display_frame
    
    def draw_odometry(self, frame, position, velocity, scale=1.0):
        """Draw odometry information (position and velocity vectors)"""
        display_frame = frame.copy()
        
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Draw origin point
        cv2.circle(display_frame, (center_x, center_y), 5, (0, 255, 255), -1)
        
        # Draw position vector
        pos_x = int(center_x + position[0] * scale)
        pos_y = int(center_y + position[1] * scale)
        cv2.arrowedLine(
            display_frame,
            (center_x, center_y),
            (pos_x, pos_y),
            (0, 255, 0),
            2,
            tipLength=0.3
        )
        
        # Draw velocity vector
        vel_x = int(center_x + velocity[0] * scale * 5)
        vel_y = int(center_y + velocity[1] * scale * 5)
        cv2.arrowedLine(
            display_frame,
            (center_x, center_y),
            (vel_x, vel_y),
            (255, 0, 0),
            2,
            tipLength=0.3
        )
        
        # Draw text info
        info_text = f"Pos: ({position[0]:.1f}, {position[1]:.1f}) | Vel: ({velocity[0]:.1f}, {velocity[1]:.1f})"
        cv2.putText(
            display_frame, info_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 1
        )
        
        return display_frame
    
    def draw_stats(self, frame, fps, num_detections, num_tracks):
        """Draw performance statistics"""
        display_frame = frame.copy()
        
        stats = f"FPS: {fps:.1f} | Detections: {num_detections} | Tracks: {num_tracks}"
        cv2.putText(
            display_frame, stats,
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 1
        )
        
        return display_frame
    
    def display_frame(self, frame, wait_ms=1):
        """Display frame in window"""
        cv2.imshow(self.window_name, frame)
        return cv2.waitKey(wait_ms) & 0xFF
    
    def close(self):
        """Close display window"""
        cv2.destroyAllWindows()
